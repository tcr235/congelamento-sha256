"""Funções comuns da análise da etapa final (protocolo pré-registrado de 23/11/2026).

Leitura dos arquivos gerados por codet5_refine.py, normalização, EM, BLEU-4 e tipo de edição.
edit_plan, edit_kind e corpus_bleu4 são cópias LITERAIS das funções de codet5_refine.py (aqui sem depender do
PyTorch); o teste em testes/teste_pipeline.sh confere que as duas cópias são idênticas.
"""
import collections
import difflib
import json
import math
import os

import numpy as np

SEMENTES = [42, 7, 2026]
ARTIGO = {"small": 21.61, "medium": 13.96}          # EM do CodeT5-base no artigo (Tabela 4)
PASTA_TAREFA = {"small": "refine-small", "medium": "refine-medium"}
TIPOS = ["Remoção", "Substituição", "Inserção", "Mista"]


def norm(s):
    return " ".join(s.split())


def nome_execucao(formato, tarefa, semente):
    """formato: 'e5' (plano de edição) ou 'e6' (controle). Ex.: e5_s42, e6m_s7."""
    return f"{formato}{'m' if tarefa == 'medium' else ''}_s{semente}"


def ler_jsonl(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def escrever_jsonl(caminho, linhas):
    with open(caminho + ".tmp", "w", encoding="utf-8") as f:
        for r in linhas:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(caminho + ".tmp", caminho)


# ----------------------------------------------------------------------------- arquivos das execuções
def carregar_predicoes(pasta, run):
    return ler_jsonl(os.path.join(pasta, f"predictions_{run}.jsonl"))


def carregar_nbest(pasta, run, split):
    linhas = ler_jsonl(os.path.join(pasta, f"nbest_{run}_{split}.jsonl"))
    assert [r["i"] for r in linhas] == list(range(len(linhas))), f"nbest_{run}_{split}: índices fora de ordem"
    return linhas


def carregar_notas(pasta, run, split):
    """Notas que o modelo `run` deu a TODOS os candidatos (união de todos os modelos da tarefa).
    Devolve, por exemplo, um dicionário candidato -> (log-prob total, log-prob média por token)."""
    linhas = ler_jsonl(os.path.join(pasta, f"scores_{run}_{split}.jsonl"))
    assert [r["i"] for r in linhas] == list(range(len(linhas))), f"scores_{run}_{split}: índices fora de ordem"
    if linhas and "logp_total" not in linhas[0]:
        raise SystemExit(f"scores_{run}_{split}.jsonl não tem logp_total: foi gerado pela versão antiga do código "
                         f"(antes do desvio 2). Rode o score de novo.")
    out = []
    for r in linhas:
        if any(r.get("truncated", [])):
            raise SystemExit(f"scores_{run}_{split}.jsonl: há alvos truncados ao pontuar (exemplo {r['i']})")
        out.append({c: (t, m) for c, t, m in zip(r["cands"], r["logp_total"], r["logp_mean"])})
    return out


# ----------------------------------------------------------------------------- métricas
def acertos(preds, refs):
    """Vetor 0/1 de acerto exato, token a token (= EM de codet5_refine.compute_metrics)."""
    return np.array([p.split() == r.split() for p, r in zip(preds, refs)], dtype=np.int8)


def inalteradas(preds, srcs):
    return np.array([p.split() == s.split() for p, s in zip(preds, srcs)], dtype=np.int8)


def razao_comprimento(preds, refs):
    return sum(len(p.split()) for p in preds) / max(1, sum(len(r.split()) for r in refs))


# --- cópia literal de codet5_refine.py (não editar aqui sem editar lá) --------------------------------------
def edit_kind(src, tgt):
    """Tipo da alteração src->tgt em tokens: Remoção / Substituição / Inserção / Mista / Nenhuma."""
    ops = {op for op, *_ in difflib.SequenceMatcher(a=src.split(), b=tgt.split(), autojunk=False).get_opcodes()
           if op != "equal"}
    if not ops:
        return "Nenhuma"
    if len(ops) > 1:
        return "Mista"
    return {"delete": "Remoção", "replace": "Substituição", "insert": "Inserção"}[ops.pop()]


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
# --- fim da cópia literal ---------------------------------------------------------------------------------


def metricas(preds, refs, srcs):
    return {"EM": 100.0 * float(acertos(preds, refs).mean()),
            "BLEU": corpus_bleu4([r.split() for r in refs], [p.split() for p in preds]),
            "razao_comp": razao_comprimento(preds, refs),
            "inalteradas": 100.0 * float(inalteradas(preds, srcs).mean())}
