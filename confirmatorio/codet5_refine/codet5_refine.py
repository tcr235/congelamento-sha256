#!/usr/bin/env python3
"""
Entrega 4: inovação sobre a replicação do CodeT5 no refinamento de código.
Estende o script da entrega 3 (mesmos modos train / sweep / test, mesmo BLEU-4 e EM) com:

  --edit_plan 1   SAÍDA EM FORMATO DE EDIÇÃO (ideia do CoditT5, Zhang et al., ASE 2022): em vez de só o método
                  corrigido, o alvo passa a ser  <plano de edição> <code> <método corrigido>, por exemplo
                      <rep> > <by> >= <end> <code> public boolean METHOD_1 ( ) { ... }
                  O plano (<del> x <end>, <ins> y <end>, <rep> x <by> y <end>) vem do alinhamento de tokens
                  entrada->correção. Na avaliação só conta o que vem depois de <code>.
  --mode nbest    gera os K melhores candidatos (beam search) de um checkpoint, na validação e no teste
  --mode score    pontua uma lista de candidatos com um checkpoint, para RERANQUEAMENTO: cada modelo dá nota
                  aos candidatos de todos os modelos. Grava a log-probabilidade TOTAL (Eq. 2), a média por token
                  e o nº de tokens, sem truncar o alvo (--score_max_tgt).

Saídas novas em --out_dir:
  nbest_<run>_<split>.jsonl   {i, src, ref, cands[], scores[]}
  scores_<run>_<split>.jsonl  {i, cands[], logp_total[], logp_mean[], ntok[], truncated[], scores[]}
                              (cands = união dos candidatos de todos os modelos; scores = logp_mean, mantido
                               só por compatibilidade com as análises antigas: a Eq. 2 usa logp_total)

Versão 2026-11-24 (pré-registro, seção 10): --warmup_steps (regime do script oficial do CodeT5), score com
log-probabilidade total, checkpoint de retomada gravado de forma atômica e estado dos geradores aleatórios salvo.
"""
import argparse
import collections
import csv
import difflib
import json
import math
import os
import platform
import random
import re
import shutil
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup

HF_TASKS = {
    "refine-small": dict(ds="google/code_x_glue_cc_code_refinement", config="small", src="buggy", tgt="fixed",
                         max_src=130, max_tgt=120),
    "refine-medium": dict(ds="google/code_x_glue_cc_code_refinement", config="medium", src="buggy", tgt="fixed",
                          max_src=240, max_tgt=240),
}


# ----------------------------------------------------------------------------- utilidades
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bf16_ok():
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.is_bf16_supported()


def edit_kind(src, tgt):
    """Tipo da alteração src->tgt em tokens: Remoção / Substituição / Inserção / Mista / Nenhuma."""
    ops = {op for op, *_ in difflib.SequenceMatcher(a=src.split(), b=tgt.split(), autojunk=False).get_opcodes()
           if op != "equal"}
    if not ops:
        return "Nenhuma"
    if len(ops) > 1:
        return "Mista"
    return {"delete": "Remoção", "replace": "Substituição", "insert": "Inserção"}[ops.pop()]


def has_insert(src, tgt):
    return any(op == "insert" for op, *_ in
               difflib.SequenceMatcher(a=src.split(), b=tgt.split(), autojunk=False).get_opcodes())


def _ngrams(seg, max_order):
    c = collections.Counter()
    for order in range(1, max_order + 1):
        for i in range(len(seg) - order + 1):
            c[tuple(seg[i:i + order])] += 1
    return c


def corpus_bleu4(refs_tok, hyps_tok, max_order=4, smooth=True):
    """Porte do compute_bleu (Google NMT) usado em CodeT5/evaluator/bleu.py (_bleu: max_order=4, smooth=True)."""
    matches, possible = [0] * max_order, [0] * max_order
    ref_len = hyp_len = 0
    for ref, hyp in zip(refs_tok, hyps_tok):
        ref_len += len(ref)
        hyp_len += len(hyp)
        for ng, k in (_ngrams(hyp, max_order) & _ngrams(ref, max_order)).items():
            matches[len(ng) - 1] += k
        for order in range(1, max_order + 1):
            if len(hyp) - order + 1 > 0:
                possible[order - 1] += len(hyp) - order + 1
    if smooth:
        prec = [(matches[i] + 1.0) / (possible[i] + 1.0) for i in range(max_order)]
    else:
        prec = [matches[i] / possible[i] if possible[i] else 0.0 for i in range(max_order)]
    geo = math.exp(sum(math.log(p) / max_order for p in prec)) if min(prec) > 0 else 0.0
    ratio = hyp_len / ref_len if ref_len else 0.0
    bp = 1.0 if ratio > 1.0 else (math.exp(1 - 1.0 / ratio) if ratio > 0 else 0.0)
    return 100.0 * geo * bp


REF_PREFIX = re.compile(r"^\[(Extract Method|Remove Parameter|Rename Method|Rename Variable)\] ")


def strip_prefix(s):
    """Piloto de refatoração: a entrada tem o tipo como prefixo; cópia/inalterada comparam sem ele."""
    return REF_PREFIX.sub("", s.strip())


EDIT = {"on": False}  # ligado por --edit_plan ou por edit_plan.json dentro do checkpoint
CODE_SEP = "<code>"


def edit_plan(src, tgt):
    a, b = src.split(), tgt.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "delete":
            out += ["<del>"] + a[i1:i2] + ["<end>"]
        elif op == "insert":
            out += ["<ins>"] + b[j1:j2] + ["<end>"]
        elif op == "replace":
            out += ["<rep>"] + a[i1:i2] + ["<by>"] + b[j1:j2] + ["<end>"]
    return " ".join(out)


def model_target(src, tgt):
    """Texto que o modelo aprende a gerar: o próprio alvo, ou plano de edição + <code> + alvo."""
    if not EDIT["on"]:
        return tgt
    return f"{edit_plan(src, tgt)} {CODE_SEP} {' '.join(tgt.split())}"


def model_output_to_code(txt):
    """Inverso de model_target na saída gerada: fica só o código (depois do último <code>)."""
    if not EDIT["on"]:
        return txt
    return txt.rsplit(CODE_SEP, 1)[-1].strip()


def compute_metrics(preds, refs, srcs=None):
    p = [x.strip().split() for x in preds]
    r = [x.strip().split() for x in refs]
    m = {"BLEU": corpus_bleu4(r, p), "EM": 100.0 * float(np.mean([a == b for a, b in zip(p, r)])),
         "len_ratio": sum(map(len, p)) / max(1, sum(map(len, r)))}
    if srcs is not None:
        m["unchanged_pct"] = 100.0 * float(np.mean([a == strip_prefix(s).split() for a, s in zip(p, srcs)]))
    return m


def write_csv(path, rows, append=False):
    rows = rows if isinstance(rows, list) else [rows]
    new = not (append and os.path.exists(path))
    with open(path, "a" if append else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def fmt(m):
    return " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items())


# ----------------------------------------------------------------------------- dados
def load_splits(args):
    if args.data_dir:  # conjunto próprio (piloto de refatoração): train/valid/test.jsonl com campos src, tgt
        sp = {}
        for k, fn in (("train", "train.jsonl"), ("validation", "valid.jsonl"), ("test", "test.jsonl")):
            path = os.path.join(args.data_dir, fn)
            sp[k] = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
        sp = {k: [{"src": r["src"], "tgt": r["tgt"]} for r in v] for k, v in sp.items()}
    else:
        from datasets import load_dataset
        cfg = HF_TASKS[args.task]
        raw = load_dataset(cfg["ds"], cfg["config"])
        sp = {k: [{"src": r[cfg["src"]], "tgt": r[cfg["tgt"]]} for r in raw[k]] for k in ("train", "validation", "test")}
    if args.limit:
        sp = {k: v[: args.limit] for k, v in sp.items()}
    print("tamanhos:", {k: len(v) for k, v in sp.items()})
    return sp


def val_subset(val, n):
    """Mesmo subconjunto fixo da validação em todos os experimentos (semente 0, independente de --seed)."""
    if not n or n >= len(val):
        return list(val)
    idx = sorted(random.Random(0).sample(range(len(val)), n))
    return [val[i] for i in idx]


def collate(batch, tok, max_src, max_tgt):
    src = tok([b["src"] for b in batch], max_length=max_src, truncation=True, padding=True, return_tensors="pt")
    tgt = tok([model_target(b["src"], b["tgt"]) for b in batch], max_length=max_tgt, truncation=True, padding=True,
              return_tensors="pt")
    labels = tgt.input_ids.clone()
    labels[labels == tok.pad_token_id] = -100
    w = torch.tensor([b.get("w", 1.0) for b in batch], dtype=torch.float32)
    return src.input_ids, src.attention_mask, labels, w


# ----------------------------------------------------------------------------- avaliação
@torch.no_grad()
def dev_loss(model, loader, device, use_bf16):
    model.eval()
    tot, n = 0.0, 0
    for ids, mask, labels, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
        tot += out.loss.item() * ids.size(0)
        n += ids.size(0)
    return tot / max(n, 1)


@torch.no_grad()
def generate(model, tok, srcs, device, bs, max_src, max_tgt, beams, length_penalty=1.0, sort_by_len=False, quiet=False):
    """Mesma chamada da replicação (early_stopping=True). sort_by_len agrupa entradas de tamanho parecido
    (menos padding, ~2x mais rápido); a ordem original é restaurada no fim."""
    model.eval()
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i])) if sort_by_len else list(range(len(srcs)))
    out_txt = [None] * len(srcs)
    for bi, i in enumerate(range(0, len(order), bs)):
        idx = order[i: i + bs]
        enc = tok([srcs[j] for j in idx], max_length=max_src, truncation=True, padding=True, return_tensors="pt").to(device)
        kw = dict(max_length=max_tgt, num_beams=beams, early_stopping=True)
        if beams > 1:
            kw["length_penalty"] = length_penalty
        out = model.generate(**enc, **kw)
        for j, t in zip(idx, tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)):
            out_txt[j] = model_output_to_code(t)
        if not quiet and bi % 50 == 0:
            print(f"  gerando {min(i + bs, len(srcs))}/{len(srcs)}")
    return out_txt


def run_test(model, tok, sp, args, device, run, beams, lp, extra):
    srcs, refs = [d["src"] for d in sp["test"]], [d["tgt"] for d in sp["test"]]
    t = time.time()
    preds = generate(model, tok, srcs, device, args.eval_batch_size, args.max_src, args.max_tgt, beams, lp,
                     sort_by_len=True)  # ordenar por tamanho só muda a velocidade, não as saídas
    gen_time = time.time() - t
    m = compute_metrics(preds, refs, srcs)
    print(f"[teste {run}] beams={beams} lp={lp} {fmt(m)} ({gen_time:.0f}s)")
    with open(os.path.join(args.out_dir, f"predictions_{run}.jsonl"), "w") as f:
        for s, r, p in zip(srcs, refs, preds):
            f.write(json.dumps({"src": s, "ref": r, "pred": p}, ensure_ascii=False) + "\n")
    copy = compute_metrics([strip_prefix(x) for x in srcs], refs)
    row = {"run": run, "task": args.data_dir or args.task, "n_test": len(refs), "beams": beams, "length_penalty": lp,
           "BLEU": round(m["BLEU"], 2), "EM": round(m["EM"], 2), "len_ratio": round(m["len_ratio"], 4),
           "unchanged_pct": round(m["unchanged_pct"], 2), "copy_BLEU": round(copy["BLEU"], 2),
           "copy_EM": round(copy["EM"], 2), "gen_time_s": round(gen_time, 1), "gpu": gpu_name(), **extra}
    write_csv(os.path.join(args.out_dir, f"results_{run}.csv"), row)
    return m


@torch.no_grad()
def gen_nbest(model, tok, srcs, device, bs, max_src, max_tgt, k):
    """K melhores candidatos por exemplo (já convertidos para código, sem duplicatas) e suas pontuações do beam."""
    model.eval()
    order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
    res = [None] * len(srcs)
    for bi, i in enumerate(range(0, len(order), bs)):
        idx = order[i: i + bs]
        enc = tok([srcs[j] for j in idx], max_length=max_src, truncation=True, padding=True, return_tensors="pt").to(device)
        out = model.generate(**enc, max_length=max_tgt, num_beams=k, num_return_sequences=k, early_stopping=True,
                             length_penalty=1.0, output_scores=True, return_dict_in_generate=True)
        txt = tok.batch_decode(out.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        sc = out.sequences_scores.tolist()
        for b, j in enumerate(idx):
            best, raw = {}, {}
            for r in range(k):
                t = txt[b * k + r]
                c = " ".join(model_output_to_code(t).split())
                if c and (c not in best or sc[b * k + r] > best[c]):
                    best[c], raw[c] = sc[b * k + r], " ".join(t.split())
            cs = sorted(best, key=lambda c: -best[c])
            res[j] = (cs, [round(best[c], 5) for c in cs], [raw[c] for c in cs])
        if bi % 50 == 0:
            print(f"  nbest {min(i + bs, len(srcs))}/{len(srcs)}", flush=True)
    return res


@torch.no_grad()
def score_pairs(model, tok, pairs, device, bs, max_src, max_tgt):
    """Pontua cada candidato dado a entrada: pairs = [(src, candidato), ...].
    Devolve, por par: log-probabilidade TOTAL (soma sobre os tokens do alvo, incluindo o EOS; é a nota da Eq. 2),
    log-probabilidade média por token, nº de tokens e se o alvo foi truncado em max_tgt (deve ser sempre False
    com o --score_max_tgt padrão). A entrada é truncada em max_src, como no treino."""
    model.eval()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    out = [None] * len(pairs)
    for bi, i in enumerate(range(0, len(order), bs)):
        idx = order[i: i + bs]
        enc = tok([pairs[j][0] for j in idx], max_length=max_src, truncation=True, padding=True, return_tensors="pt").to(device)
        texts = [model_target(pairs[j][0], pairs[j][1]) for j in idx]
        full_len = [len(x) for x in tok(texts).input_ids]  # sem truncar, só para detectar truncamento
        tgt = tok(texts, max_length=max_tgt, truncation=True, padding=True, return_tensors="pt").input_ids.to(device)
        labels = tgt.clone()
        labels[labels == tok.pad_token_id] = -100
        logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, labels=labels).logits.float()
        tl = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
                             reduction="none").view(labels.shape)
        n = (labels != -100).sum(1)
        tot = -tl.sum(1)
        for j, t, k, fl in zip(idx, tot.tolist(), n.tolist(), full_len):
            out[j] = (round(t, 5), round(t / max(k, 1), 6), int(k), fl > max_tgt)
        if bi % 200 == 0:
            print(f"  score {min(i + bs, len(pairs))}/{len(pairs)}", flush=True)
    return out


def split_data(sp, split, val_n):
    return val_subset(sp["validation"], val_n) if split == "valid" else sp["test"]


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- treino
def train(args, sp, tok, device, use_bf16):
    run = args.run
    best_dir = os.path.join(args.out_dir, f"best_{run}")
    last_dir = os.path.join(args.out_dir, f"last_{run}")
    log_fn = os.path.join(args.out_dir, f"training_log_{run}.csv")
    state_fn = os.path.join(last_dir, "state.pt")
    old_dir = last_dir + ".old"
    if args.resume and not os.path.exists(state_fn) and os.path.exists(os.path.join(old_dir, "state.pt")):
        # interrompido entre as duas trocas de nome do salvamento atômico: o estado anterior está íntegro em .old
        if os.path.isdir(last_dir):
            shutil.rmtree(last_dir)
        os.replace(old_dir, last_dir)
        print(f"recuperado {last_dir} a partir de {old_dir}")
    resuming = args.resume and os.path.exists(state_fn)

    src_model = last_dir if resuming else (args.init_ckpt or args.model)
    print(f"carregando pesos de: {src_model}" + (" (retomando)" if resuming else ""))
    model = T5ForConditionalGeneration.from_pretrained(src_model).to(device)

    train_data = [dict(d) for d in sp["train"]]
    if args.insert_weight != 1.0:
        k = 0
        for d in train_data:
            if has_insert(d["src"], d["tgt"]):
                d["w"] = args.insert_weight
                k += 1
        print(f"perda ponderada: {k}/{len(train_data)} exemplos ({100 * k / len(train_data):.1f}%) com inserção "
              f"recebem peso {args.insert_weight}")
    col = lambda b: collate(b, tok, args.max_src, args.max_tgt)
    assert args.batch_size % args.grad_accum == 0, "batch_size precisa ser múltiplo de grad_accum"
    micro = args.batch_size // args.grad_accum
    n_micro = math.ceil(len(train_data) / micro)
    per_epoch = math.ceil(n_micro / args.grad_accum)  # atualizações do otimizador por época
    total = per_epoch * args.epochs
    dev_dl = DataLoader(sp["validation"], batch_size=args.eval_batch_size, collate_fn=col)
    vsub = val_subset(sp["validation"], args.val_n)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    if args.lr_start_frac < 1.0:  # continuação: sem aquecimento, começa em frac*lr e cai linearmente até 0
        f0 = args.lr_start_frac
        sched = LambdaLR(opt, lambda s: f0 * max(0.0, 1.0 - s / total))
    else:
        n_warm = args.warmup_steps if args.warmup_steps > 0 else int(args.warmup_frac * total)
        sched = get_linear_schedule_with_warmup(opt, n_warm, total)
    print(f"lote efetivo={args.batch_size} (micro {micro} x {args.grad_accum}); {per_epoch} atualizações/época; "
          f"cronograma para {args.epochs} épocas = {total} atualizações; "
          f"aquecimento={args.warmup_steps if args.warmup_steps > 0 else f'{args.warmup_frac:.0%}'}; "
          f"lr inicial={sched.get_last_lr()[0]:.2e}")
    # Configuração que define o treino: uma retomada só é aceita se for idêntica (evita misturar versões).
    cfg = {k: getattr(args, k) for k in ("task", "model", "init_ckpt", "edit_plan", "epochs", "batch_size", "lr",
                                         "warmup_frac", "warmup_steps", "lr_start_frac", "insert_weight", "select",
                                         "val_n", "val_beams", "patience", "seed", "max_src", "max_tgt", "limit")}

    done_fn = os.path.join(best_dir, "TRAIN_DONE.json")
    if args.resume and os.path.exists(done_fn):  # job reenfileirado depois do fim do treino: vai direto ao teste
        info = json.load(open(done_fn))
        print(f"treino já concluído ({info['epochs_run']} épocas); usando {best_dir}")
        return best_dir, info["epochs_run"], info["train_time_s"]

    start_ep, best, bad, stopped = 1, None, 0, False
    if resuming:
        st = torch.load(state_fn, map_location="cpu", weights_only=False)
        if st.get("cfg") != cfg:
            raise SystemExit(
                f"ERRO: {state_fn} foi salvo com outra configuração ou com uma versão antiga do código.\n"
                f"  salvo:  {st.get('cfg')}\n  agora:  {cfg}\n"
                f"Apague {last_dir}, {best_dir} e {log_fn} para recomeçar do zero.")
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep, best, bad = st["epoch"] + 1, st["best"], st["bad"]
        if "rng" in st:  # dropout segue a mesma sequência de uma execução sem interrupção
            random.setstate(st["rng"]["py"])
            np.random.set_state(st["rng"]["np"])
            torch.set_rng_state(st["rng"]["torch"])
            if torch.cuda.is_available() and st["rng"]["cuda"] is not None:
                torch.cuda.set_rng_state_all(st["rng"]["cuda"])
        print(f"retomando da época {start_ep} (melhor até agora={best}, sem melhora há {bad})")
        stopped = bad >= args.patience  # a parada antecipada já tinha acontecido antes da interrupção
    elif os.path.exists(log_fn):
        os.remove(log_fn)

    t0, last_ep_time, ep_done, paused = time.time(), None, start_ep - 1, False
    for ep in range(start_ep, args.epochs + 1):
        if stopped:
            break
        if args.stop_after and ep > args.stop_after:
            print(f"parando após a época {args.stop_after} (--stop_after)")
            paused = True
            break
        if args.time_budget_min and last_ep_time and \
                (time.time() - t0 + last_ep_time) / 60 > args.time_budget_min:
            print("orçamento de tempo atingido; seguindo para o teste com o melhor checkpoint")
            paused = True
            break
        te = time.time()
        g = torch.Generator()
        g.manual_seed(args.seed + ep)  # embaralhamento reprodutível também ao retomar
        train_dl = DataLoader(train_data, batch_size=micro, shuffle=True, collate_fn=col, generator=g)
        model.train()
        tot, n = 0.0, 0
        for step, (ids, mask, labels, w) in enumerate(train_dl):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(input_ids=ids, attention_mask=mask, labels=labels)
            if args.insert_weight != 1.0:  # média ponderada por token: peso do exemplo em cada token válido
                tl = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), labels.reshape(-1),
                                     ignore_index=-100, reduction="none").view(labels.shape)
                wt = w.to(device)[:, None] * (labels != -100).float()
                loss = (tl * wt).sum() / wt.sum()
            else:
                loss = out.loss
            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0 or step + 1 == len(train_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            tot += out.loss.item() * ids.size(0)  # registra a perda NÃO ponderada (comparável entre execuções)
            n += ids.size(0)
            if step % 800 == 0:
                print(f"  época {ep} passo {step}/{len(train_dl)} loss={out.loss.item():.4f} lr={sched.get_last_lr()[0]:.2e}")
        train_time = time.time() - te
        dl = dev_loss(model, dev_dl, device, use_bf16)
        vp = generate(model, tok, [d["src"] for d in vsub], device, args.eval_batch_size * 2, args.max_src,
                      args.max_tgt, args.val_beams, sort_by_len=True, quiet=True)
        vm = compute_metrics(vp, [d["tgt"] for d in vsub], [d["src"] for d in vsub])
        last_ep_time = time.time() - te
        ep_done = ep
        write_csv(log_fn, {"epoch": ep, "train_loss": round(tot / n, 5), "dev_loss": round(dl, 5),
                           "val_EM": round(vm["EM"], 2), "val_BLEU": round(vm["BLEU"], 2),
                           "val_len_ratio": round(vm["len_ratio"], 4), "val_unchanged_pct": round(vm["unchanged_pct"], 2),
                           "val_n": len(vsub), "lr_end": f"{sched.get_last_lr()[0]:.3e}",
                           "train_time_s": round(train_time, 1), "epoch_time_s": round(last_ep_time, 1),
                           "elapsed_s": round(time.time() - t0, 1)}, append=True)
        print(f"época {ep}: train_loss={tot / n:.4f} dev_loss={dl:.4f} val_EM={vm['EM']:.2f} val_BLEU={vm['BLEU']:.2f} "
              f"({last_ep_time:.0f}s)")
        score = [-dl] if args.select == "loss" else [vm["EM"], -dl]
        if best is None or score > best:
            best, bad = score, 0
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
            if EDIT["on"]:
                with open(os.path.join(best_dir, "edit_plan.json"), "w") as f:
                    json.dump({"edit_plan": 1, "max_tgt": args.max_tgt}, f)
            print(f"  -> novo melhor checkpoint (critério {args.select})")
        else:
            bad += 1
        if args.save_last:
            # Salvamento atômico: grava tudo em .tmp e só então troca de nome. Se o job morrer no meio
            # (reenfileiramento, preempção), sobra sempre um estado completo (last_ ou last_.old).
            tmp_dir = last_dir + ".tmp"
            if os.path.isdir(tmp_dir):
                shutil.rmtree(tmp_dir)
            model.save_pretrained(tmp_dir)
            tok.save_pretrained(tmp_dir)
            rng = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                   "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best, "bad": bad,
                        "cfg": cfg, "rng": rng}, os.path.join(tmp_dir, "state.pt"))
            if os.path.isdir(last_dir):
                if os.path.isdir(old_dir):
                    shutil.rmtree(old_dir)
                os.replace(last_dir, old_dir)
            os.replace(tmp_dir, last_dir)
            if os.path.isdir(old_dir):
                shutil.rmtree(old_dir)
        if bad >= args.patience:
            print("parada antecipada")
            break
    if paused:  # pausa de sessão (Kaggle): mantém last_<run>/ para continuar com --resume
        return best_dir, ep_done, time.time() - t0
    with open(done_fn, "w") as f:
        json.dump({"epochs_run": ep_done, "train_time_s": round(time.time() - t0, 1)}, f)
    if args.cleanup:
        for d in (last_dir, old_dir, last_dir + ".tmp"):
            if os.path.isdir(d):
                shutil.rmtree(d)  # o estado do otimizador ocupa ~2 GB; o melhor checkpoint fica em best_<run>
    return best_dir, ep_done, time.time() - t0


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "sweep", "test", "nbest", "score"], required=True)
    ap.add_argument("--edit_plan", type=int, default=0, help="1 = treina com saída em formato de edição")
    ap.add_argument("--k", type=int, default=10, help="modo nbest: candidatos por exemplo (= nº de feixes)")
    ap.add_argument("--splits", default="valid,test", help="modos nbest/score: valid (subconjunto --val_n) e/ou test")
    ap.add_argument("--cand_glob", default="", help="modo score: padrão dos nbest_*_{split}.jsonl a unir, "
                                                    "com {split} no lugar do nome do split")
    ap.add_argument("--run", required=True, help="nome da execução (aparece em todos os arquivos de saída)")
    ap.add_argument("--task", choices=HF_TASKS, default="refine-small")
    ap.add_argument("--data_dir", default="", help="pasta com train/valid/test.jsonl (piloto de refatoração)")
    ap.add_argument("--max_src", type=int, default=0, help="0 = padrão da tarefa (130 no refine-small)")
    ap.add_argument("--max_tgt", type=int, default=0, help="0 = padrão da tarefa (120 no refine-small)")
    ap.add_argument("--model", default="Salesforce/codet5-base")
    ap.add_argument("--init_ckpt", default="", help="treina a partir deste checkpoint em vez do pré-treino")
    ap.add_argument("--ckpt", default="", help="checkpoint avaliado nos modos sweep/test")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--epochs", type=int, default=10, help="tamanho do cronograma da taxa de aprendizado")
    ap.add_argument("--stop_after", type=int, default=0, help="para após N épocas sem mudar o cronograma")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--time_budget_min", type=float, default=0, help="não começa época que estouraria o orçamento")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup_frac", type=float, default=0.1)
    ap.add_argument("--warmup_steps", type=int, default=0,
                    help="aquecimento em nº de atualizações; >0 substitui --warmup_frac (script oficial: 1000)")
    ap.add_argument("--score_max_tgt", type=int, default=512,
                    help="modo score: limite do alvo ao pontuar (folgado, para não truncar candidatos longos)")
    ap.add_argument("--lr_start_frac", type=float, default=1.0,
                    help="<1: continuação sem aquecimento, lr começa em frac*lr e cai até 0 (0.667 = onde a "
                         "replicação parou: fim da época 4 de um cronograma de 10)")
    ap.add_argument("--insert_weight", type=float, default=1.0,
                    help="peso na perda dos exemplos cuja correção contém inserção de tokens (1 = sem ponderação)")
    ap.add_argument("--select", choices=["loss", "em"], default="loss",
                    help="critério do melhor checkpoint: perda na validação (replicação) ou EM no subconjunto")
    ap.add_argument("--val_n", type=int, default=1000, help="subconjunto fixo da validação para EM por época / sweep")
    ap.add_argument("--val_beams", type=int, default=1, help="feixes no EM por época (1 = guloso, rápido)")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--length_penalty", type=float, default=1.0)
    ap.add_argument("--grid", default="1:1.0,5:1.0,5:1.5,5:2.0,10:1.0,10:1.5,10:2.0",
                    help="modo sweep: lista feixes:length_penalty")
    ap.add_argument("--test_configs", default="best,10:1.0",
                    help="modo sweep: o que avaliar no teste depois ('best' = melhor EM na validação)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0, help="usa só N exemplos por split (teste rápido)")
    ap.add_argument("--resume", action="store_true", help="retoma de last_<run>/ se existir")
    ap.add_argument("--save_last", type=int, default=1, help="salva estado completo a cada época (para --resume)")
    ap.add_argument("--cleanup", type=int, default=1, help="apaga last_<run>/ ao terminar normalmente")
    args = ap.parse_args()

    EDIT["on"] = bool(args.edit_plan)
    marker = os.path.join(args.ckpt, "edit_plan.json") if args.ckpt else ""
    if marker and os.path.exists(marker):  # checkpoint treinado com formato de edição: detecta sozinho
        EDIT["on"] = True
        args.max_tgt = args.max_tgt or json.load(open(marker)).get("max_tgt", 200)
    if EDIT["on"] and not args.data_dir:
        args.max_tgt = args.max_tgt or {"refine-small": 200, "refine-medium": 400}[args.task]
        print(f"saída em formato de edição ligada (max_tgt={args.max_tgt})")
    if args.data_dir:
        args.max_src, args.max_tgt = args.max_src or 320, args.max_tgt or 320
    else:
        args.max_src = args.max_src or HF_TASKS[args.task]["max_src"]
        args.max_tgt = args.max_tgt or HF_TASKS[args.task]["max_tgt"]
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = bf16_ok()
    print(f"device={device} gpu={gpu_name()} bf16={use_bf16} max_src={args.max_src} max_tgt={args.max_tgt}")
    sp = load_splits(args)

    import transformers
    with open(os.path.join(args.out_dir, f"run_info_{args.run}.json"), "w") as f:
        json.dump({"args": vars(args), "gpu": gpu_name(), "torch": torch.__version__,
                   "transformers": transformers.__version__, "python": platform.python_version(),
                   "sizes": {k: len(v) for k, v in sp.items()}}, f, indent=2)

    if args.mode == "train":
        tok = AutoTokenizer.from_pretrained(args.init_ckpt or args.model)
        best_dir, ep_done, train_time = train(args, sp, tok, device, use_bf16)
        model = T5ForConditionalGeneration.from_pretrained(best_dir).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        extra = {"mode": "train", "model": args.model, "init": args.init_ckpt or "pré-treino", "epochs_run": ep_done,
                 "sched_epochs": args.epochs, "select": args.select, "insert_weight": args.insert_weight,
                 "edit_plan": int(EDIT["on"]), "max_tgt": args.max_tgt,
                 "lr": args.lr, "lr_start_frac": args.lr_start_frac, "batch_size": args.batch_size,
                 "warmup": args.warmup_steps if args.warmup_steps > 0 else args.warmup_frac,
                 "grad_accum": args.grad_accum, "bf16": use_bf16,
                 "train_time_s": round(train_time, 1), "n_params": n_params, "seed": args.seed, "limit": args.limit,
                 "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0}
        run_test(model, tok, sp, args, device, args.run, args.beams, args.length_penalty, extra)
        print(f"checkpoint: {best_dir}")

    else:
        assert args.ckpt, "--ckpt é obrigatório nos modos sweep/test"
        tok = AutoTokenizer.from_pretrained(args.ckpt)
        model = T5ForConditionalGeneration.from_pretrained(args.ckpt).to(device)
        extra = {"mode": args.mode, "ckpt": args.ckpt, "limit": args.limit}
        if args.mode == "test":
            run_test(model, tok, sp, args, device, args.run, args.beams, args.length_penalty, extra)
            return
        if args.mode == "nbest":
            for split in args.splits.split(","):
                data = split_data(sp, split, args.val_n)
                fn = os.path.join(args.out_dir, f"nbest_{args.run}_{split}.jsonl")
                if os.path.exists(fn):
                    print(f"{fn} já existe; pulando")
                    continue
                t = time.time()
                res = gen_nbest(model, tok, [d["src"] for d in data], device, args.eval_batch_size, args.max_src,
                                args.max_tgt, args.k)
                with open(fn + ".tmp", "w") as f:
                    for i, (d, (cs, scs, raws)) in enumerate(zip(data, res)):
                        f.write(json.dumps({"i": i, "src": d["src"], "ref": d["tgt"], "cands": cs, "scores": scs,
                                            "raw": raws}, ensure_ascii=False) + "\n")
                os.replace(fn + ".tmp", fn)
                top1 = compute_metrics([r[0][0] if r[0] else "" for r in res], [d["tgt"] for d in data],
                                       [d["src"] for d in data])
                orc = 100.0 * float(np.mean([" ".join(d["tgt"].split()) in r[0] for d, r in zip(data, res)]))
                print(f"[nbest {args.run} {split}] top-1 {fmt(top1)} | referência entre os {args.k} candidatos: "
                      f"{orc:.2f}% ({time.time() - t:.0f}s)", flush=True)
            return
        if args.mode == "score":
            import glob
            for split in args.splits.split(","):
                data = split_data(sp, split, args.val_n)
                fn = os.path.join(args.out_dir, f"scores_{args.run}_{split}.jsonl")
                if os.path.exists(fn):
                    print(f"{fn} já existe; pulando")
                    continue
                files = sorted(glob.glob(args.cand_glob.replace("{split}", split)))
                assert files, f"nenhum arquivo de candidatos em {args.cand_glob}"
                union = [[] for _ in data]
                for cf in files:
                    for line in open(cf):
                        r = json.loads(line)
                        assert " ".join(r["src"].split()) == " ".join(data[r["i"]]["src"].split()), "candidatos de outro split"
                        for c in r["cands"]:
                            if c not in union[r["i"]]:
                                union[r["i"]].append(c)
                pairs = [(d["src"], c) for d, cs in zip(data, union) for c in cs]
                print(f"[score {args.run} {split}] {len(files)} arquivos, {len(pairs)} pares "
                      f"({len(pairs) / len(data):.1f} candidatos/exemplo)", flush=True)
                t = time.time()
                smax = max(args.max_tgt, args.score_max_tgt)
                sc = score_pairs(model, tok, pairs, device, args.eval_batch_size * 4, args.max_src, smax)
                with open(fn + ".tmp", "w") as f:
                    k = 0
                    for i, cs in enumerate(union):
                        part = sc[k: k + len(cs)]
                        f.write(json.dumps({"i": i, "cands": cs,
                                            "logp_total": [x[0] for x in part], "logp_mean": [x[1] for x in part],
                                            "ntok": [x[2] for x in part], "truncated": [x[3] for x in part],
                                            "scores": [x[1] for x in part]}, ensure_ascii=False) + "\n")
                        k += len(cs)
                os.replace(fn + ".tmp", fn)
                ntr = sum(x[3] for x in sc)
                print(f"[score {args.run} {split}] pronto ({time.time() - t:.0f}s); max_tgt={smax}; "
                      f"alvos truncados: {ntr}", flush=True)
            return
        vsub = val_subset(sp["validation"], args.val_n)
        vs, vr = [d["src"] for d in vsub], [d["tgt"] for d in vsub]
        sweep_fn = os.path.join(args.out_dir, f"decode_sweep_{args.run}.csv")
        done = set()
        if os.path.exists(sweep_fn):  # retoma uma varredura interrompida
            with open(sweep_fn) as f:
                done = {(int(r["beams"]), float(r["length_penalty"])) for r in csv.DictReader(f)}
        for item in args.grid.split(","):
            b, lp = int(item.split(":")[0]), float(item.split(":")[1])
            if (b, lp) in done:
                print(f"[sweep] beams={b} lp={lp} já calculado")
                continue
            t = time.time()
            p = generate(model, tok, vs, device, args.eval_batch_size, args.max_src, args.max_tgt, b, lp,
                         sort_by_len=True, quiet=True)
            m = compute_metrics(p, vr, vs)
            print(f"[sweep] beams={b} lp={lp} {fmt(m)} ({time.time() - t:.0f}s)")
            write_csv(sweep_fn, {"beams": b, "length_penalty": lp, "val_n": len(vs), "BLEU": round(m["BLEU"], 2),
                                 "EM": round(m["EM"], 2), "len_ratio": round(m["len_ratio"], 4),
                                 "unchanged_pct": round(m["unchanged_pct"], 2), "time_s": round(time.time() - t, 1)},
                      append=True)
        with open(sweep_fn) as f:
            rows = list(csv.DictReader(f))
        bestrow = max(rows, key=lambda r: (float(r["EM"]), float(r["BLEU"])))
        print(f"melhor na validação: beams={bestrow['beams']} lp={bestrow['length_penalty']} EM={bestrow['EM']}")
        for c in args.test_configs.split(","):
            if not c:
                continue
            b, lp = (int(bestrow["beams"]), float(bestrow["length_penalty"])) if c == "best" else \
                (int(c.split(":")[0]), float(c.split(":")[1]))
            name = f"{args.run}_b{b}_lp{lp:g}"
            if os.path.exists(os.path.join(args.out_dir, f"results_{name}.csv")):
                print(f"[teste {name}] já existe; pulando")
                continue
            run_test(model, tok, sp, args, device, name, b, lp, {**extra, "chosen_on_val": c == "best"})


if __name__ == "__main__":
    main()
