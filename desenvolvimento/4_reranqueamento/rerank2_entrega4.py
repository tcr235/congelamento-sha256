#!/usr/bin/env python3
"""
Reranqueamento v2 (entrega 4) - roda em CPU sobre os arquivos nbest_* / scores_* gerados no Kaggle.

Na versão 1, somar a nota de TODOS os modelos deu EM de só 7,5%. A nota era a log-probabilidade MÉDIA por token,
que pode favorecer candidatos longos cheios de tokens copiados da entrada (fáceis). Aqui testamos formas de juntar
as notas, sempre escolhendo tudo na VALIDAÇÃO e avaliando o teste uma única vez:
  media  log-probabilidade média por token (versão 1)
  soma   log-probabilidade total do candidato (média x nº de tokens) - o critério probabilístico padrão
  z      média normalizada por exemplo e por modelo (z-score), para pôr os modelos na mesma escala
  rank   posição do candidato na ordem de cada modelo (0 = melhor), normalizada - imune a escala
Para cada forma: seleção gulosa de modelos (pesos iguais) com e sem proibir candidatos idênticos à entrada.

Uso:  python rerank2_entrega4.py --results <pasta com nbest_*/scores_*> --edit_models e5_edit
Saídas em --out: tabela_rerank2.csv, selecao_rerank2.csv, predictions_rerank2.jsonl, diagnostico_rerank2.txt
"""
import argparse
import csv
import difflib
import glob
import json
import math
import os
import re
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", default=".")
ap.add_argument("--edit_models", default="e5_edit", help="modelos treinados com formato de edição (vírgulas)")
ap.add_argument("--tokenizer", default="Salesforce/codet5-base")
ap.add_argument("--refs", default="e5_edit,e2_cont,e6_full", help="modelos de referência para o McNemar")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--cand_models", default="", help="candidatos só dos n-best destes modelos (vírgulas); vazio = todos")
ap.add_argument("--judges", default="", help="juízes fixos (vírgulas); vazio = escolhidos na validação")
ap.add_argument("--kind", default="soma", help="forma de juntar quando --judges é fixo")
ap.add_argument("--no_copy", type=int, default=0, help="proibir cópia quando --judges é fixo")
ap.add_argument("--max_plain", type=int, default=120, help="max_tgt dos modelos de saída normal (medium: 240)")
ap.add_argument("--max_edit", type=int, default=200, help="max_tgt dos modelos de formato de edição (medium: 400)")
a = ap.parse_args()
R, EDITM = a.results, set(a.edit_models.split(","))
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)
norm = lambda s: " ".join(s.split())
LOG = open(os.path.join(a.out, "diagnostico_rerank2.txt"), "w")


def log(*x):
    msg = " ".join(str(v) for v in x)
    print(msg, flush=True)
    LOG.write(msg + "\n")


def edit_plan(src, tgt):
    s, t = src.split(), tgt.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=s, b=t, autojunk=False).get_opcodes():
        if op == "delete":
            out += ["<del>"] + s[i1:i2] + ["<end>"]
        elif op == "insert":
            out += ["<ins>"] + t[j1:j2] + ["<end>"]
        elif op == "replace":
            out += ["<rep>"] + s[i1:i2] + ["<by>"] + t[j1:j2] + ["<end>"]
    return " ".join(out)


from transformers import AutoTokenizer  # noqa: E402

TOK = AutoTokenizer.from_pretrained(a.tokenizer)


def ntok(texts, max_len):
    out = []
    for i in range(0, len(texts), 4096):
        out += [min(len(x), max_len) for x in TOK(texts[i:i + 4096]).input_ids]
    return out


def load(split):
    models = sorted(re.match(r"scores_(.+)_%s\.jsonl" % split, os.path.basename(f)).group(1)
                    for f in glob.glob(os.path.join(R, f"scores_*_{split}.jsonl")))
    models = [m for m in models if not m.startswith(("smoke", "sm_")) and os.path.exists(os.path.join(R, f"nbest_{m}_{split}.jsonl"))]
    nb = {}
    for m in models:
        rows = [json.loads(l) for l in open(os.path.join(R, f"nbest_{m}_{split}.jsonl"))]
        nb[m] = [r["cands"] for r in rows]
        src, ref = [norm(r["src"]) for r in rows], [norm(r["ref"]) for r in rows]
    n = len(src)
    cm = [m for m in models if not a.cand_models or m in a.cand_models.split(",")]
    assert cm, f"nenhum modelo de --cand_models em {models}"
    cands = [list(dict.fromkeys(c for m in cm for c in nb[m][i])) for i in range(n)]
    C = max(len(c) for c in cands)
    M = len(models)
    S = np.full((n, C, M), np.nan)
    for k, m in enumerate(models):
        for line in open(os.path.join(R, f"scores_{m}_{split}.jsonl")):
            r = json.loads(line)
            d = dict(zip(r["cands"], r["scores"]))
            i = r["i"]
            S[i, :len(cands[i]), k] = [d.get(c, np.nan) for c in cands[i]]
    mask = np.zeros((n, C), dtype=bool)
    for i in range(n):
        mask[i, :len(cands[i])] = True
    miss = int((np.isnan(S) & mask[:, :, None]).sum())
    bad = int((~np.isfinite(S) & ~np.isnan(S)).sum())
    log(f"[{split}] {n} exemplos, {M} modelos, {np.mean([len(c) for c in cands]):.1f} candidatos/exemplo; "
        f"notas faltando={miss}, notas infinitas={bad}")
    # comprimento em tokens do que cada modelo pontuou (código, ou plano+código para modelos de edição)
    flat = [(i, j) for i in range(n) for j in range(len(cands[i]))]
    L = np.ones((n, C, M))
    plain = ntok([cands[i][j] for i, j in flat], a.max_plain)
    for k, m in enumerate(models):
        if m in EDITM:
            tl = ntok([f"{edit_plan(src[i], cands[i][j])} <code> {cands[i][j]}" for i, j in flat], a.max_edit)
        else:
            tl = plain
        for (i, j), v in zip(flat, tl):
            L[i, j, k] = v
    is_copy = np.zeros((n, C), dtype=bool)
    is_ref = np.zeros((n, C), dtype=bool)
    clen = np.zeros((n, C))
    for i in range(n):
        for j, c in enumerate(cands[i]):
            is_copy[i, j] = c == src[i]
            is_ref[i, j] = c == ref[i]
            clen[i, j] = len(c.split())
    return dict(models=models, nb=nb, src=src, ref=ref, cands=cands, S=S, L=L, mask=mask, is_copy=is_copy,
                is_ref=is_ref, clen=clen, n=n, rlen=np.array([len(r.split()) for r in ref]))


def features(D, kind):
    S, mask = D["S"].copy(), D["mask"][:, :, None]
    S[np.isnan(S)] = -50.0
    if kind == "media":
        X = S
    elif kind == "soma":
        X = S * D["L"]
    elif kind == "z":
        Sm = np.where(mask, S, np.nan)
        mu, sd = np.nanmean(Sm, 1, keepdims=True), np.nanstd(Sm, 1, keepdims=True)
        X = np.where(mask, (S - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)
    elif kind == "rank":
        Sm = np.where(mask, S, -np.inf)
        order = np.argsort(-Sm, axis=1, kind="stable")
        rk = np.empty_like(order)
        np.put_along_axis(rk, order, np.arange(S.shape[1])[None, :, None], axis=1)
        nc = mask.sum(1, keepdims=True).clip(min=1)
        X = -(rk / nc)  # maior é melhor
    else:
        raise ValueError(kind)
    return np.where(mask, X, 0.0)


def pick(D, X, w, no_copy):
    s = X @ w
    s = np.where(D["mask"], s, -np.inf)
    if no_copy:
        alt = (D["mask"] & ~D["is_copy"]).any(1)
        s = np.where(D["is_copy"] & alt[:, None], -np.inf, s)
    return s.argmax(1)


def hits(D, ch):
    return D["is_ref"][np.arange(D["n"]), ch]


def top1(D, m):
    return np.array([bool(c) and c[0] == r for c, r in zip(D["nb"][m], D["ref"])])


def ci(h):
    idx = rng.integers(0, len(h), size=(a.boot, len(h)))
    return np.percentile(100 * h[idx].mean(1), [2.5, 97.5])


def mcnemar(b0, b1):
    b, c = int((b0 & ~b1).sum()), int((~b0 & b1).sum())
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2))
                            for i in range(k + 1)))


V, T = load("valid"), load("test")
M = V["models"]
assert M == T["models"], (M, T["models"])
log("modelos (juízes possíveis):", M, "| candidatos de:", a.cand_models or "todos")
log("oráculo (referência entre os candidatos): val %.2f | teste %.2f" % (100 * V["is_ref"].any(1).mean(), 100 * T["is_ref"].any(1).mean()))

# ---------------- diagnóstico da versão 1: o que a média de todos escolhe?
Xm = features(V, "media")
ch = pick(V, Xm, np.ones(len(M)), False)
sel_len = V["clen"][np.arange(V["n"]), ch] / V["rlen"]
log("\n[diagnóstico] 'media' com todos os modelos na validação: EM %.2f | comprimento escolhido/ref: mediana %.2f, "
    "p90 %.2f | escolhe cópia da entrada em %.1f%%" % (100 * hits(V, ch).mean(), np.median(sel_len),
                                                       np.percentile(sel_len, 90), 100 * V["is_copy"][np.arange(V["n"]), ch].mean()))
for k, m in enumerate(M):
    sm = np.where(V["mask"], V["S"][:, :, k], np.nan)
    log(f"   {m:10s} nota média: mín {np.nanmin(sm):8.3f}  mediana {np.nanmedian(sm):7.3f}  máx {np.nanmax(sm):6.3f}  | "
        f"nota da referência (quando presente): {np.nanmedian(np.where(V['is_ref'], sm, np.nan)):.3f}")

# ---------------- seleção na validação
KINDS = ["media", "soma", "z", "rank"]
sel, best = [], None
if a.judges:
    J = a.judges.split(",")
    assert all(j in M for j in J), (J, M)
    w0 = np.array([1.0 if x in J else 0.0 for x in M])
    g0 = 100 * hits(V, pick(V, features(V, a.kind), w0, bool(a.no_copy))).mean()
    best = (g0, a.kind, bool(a.no_copy), J)
    sel.append({"forma": a.kind, "proibir_copia": a.no_copy, "modelos": "fixo:" + "+".join(J), "val_EM": round(g0, 2)})
    KINDS_SEL = []
else:
    KINDS_SEL = KINDS
for kind in KINDS_SEL:
    XV = features(V, kind)
    for no_copy in (False, True):
        for m in M:  # cada modelo sozinho como juiz
            w = np.array([1.0 if x == m else 0.0 for x in M])
            sel.append({"forma": kind, "proibir_copia": int(no_copy), "modelos": m, "val_EM": round(100 * hits(V, pick(V, XV, w, no_copy)).mean(), 2)})
        w = np.ones(len(M))
        sel.append({"forma": kind, "proibir_copia": int(no_copy), "modelos": "TODOS", "val_EM": round(100 * hits(V, pick(V, XV, w, no_copy)).mean(), 2)})
        chosen, cur = [], -1.0
        while True:
            cand = []
            for m in M:
                if m in chosen:
                    continue
                w = np.array([1.0 if (x in chosen or x == m) else 0.0 for x in M])
                cand.append((100 * hits(V, pick(V, XV, w, no_copy)).mean(), m))
            if not cand:
                break
            g, m = max(cand)
            if g <= cur + 1e-9:
                break
            chosen.append(m)
            cur = g
        sel.append({"forma": kind, "proibir_copia": int(no_copy), "modelos": "guloso:" + "+".join(chosen), "val_EM": round(cur, 2)})
        if best is None or cur > best[0]:
            best = (cur, kind, no_copy, list(chosen))
log("\nseleção na validação (cada linha: forma de juntar, proibir cópia, modelos, EM na validação):")
for r in sel:
    log("   ", r)
g, kind, no_copy, chosen = best
log(f"\n{'FIXO' if a.judges else 'ESCOLHIDO NA VALIDAÇÃO'}: forma={kind} proibir_cópia={no_copy} modelos={chosen} (val EM {g:.2f})")

# ---------------- teste (uma vez para a escolhida; as demais linhas são só para a tabela comparativa)
refs = {m: top1(T, m) for m in a.refs.split(",") if m in M}
rows = []


def add(name, h, val=None):
    lo, hi = ci(h)
    row = {"metodo": name, "val_EM": val, "test_EM": round(100 * h.mean(), 2), "ic95": f"[{lo:.2f}, {hi:.2f}]"}
    for m, hr in refs.items():
        row[f"p_vs_{m}"] = f"{mcnemar(hr, h):.2g}"
    rows.append(row)


for m in M:
    add(f"{m} sozinho (1º candidato do beam)", top1(T, m), round(100 * top1(V, m).mean(), 2))
for kind_ in KINDS:
    XT, XV = features(T, kind_), features(V, kind_)
    w = np.ones(len(M))
    add(f"{kind_}: todos os modelos", hits(T, pick(T, XT, w, False)), round(100 * hits(V, pick(V, XV, w, False)).mean(), 2))
XT = features(T, kind)
w = np.array([1.0 if x in chosen else 0.0 for x in M])
ch = pick(T, XT, w, no_copy)
add(f"{'FIXO' if a.judges else 'ESCOLHIDO NA VALIDAÇÃO'}: {kind}, {'+'.join(chosen)}{', sem cópia' if no_copy else ''}", hits(T, ch), round(g, 2))
add("oráculo", T["is_ref"].any(1), round(100 * V["is_ref"].any(1).mean(), 2))

for fn, rr in (("tabela_rerank2.csv", rows), ("selecao_rerank2.csv", sel)):
    with open(os.path.join(a.out, fn), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rr[0]))
        wr.writeheader()
        wr.writerows(rr)
with open(os.path.join(a.out, "predictions_rerank2.jsonl"), "w") as f:
    for i in range(T["n"]):
        f.write(json.dumps({"src": T["src"][i], "ref": T["ref"][i], "pred": T["cands"][i][ch[i]]}, ensure_ascii=False) + "\n")
log("\nTESTE:")
for r in rows:
    log("   " + " | ".join(f"{k}={v}" for k, v in r.items()))
LOG.close()
