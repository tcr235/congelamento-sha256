#!/usr/bin/env python3
"""
Análise quantitativa e figuras da entrega 3. Lê tudo de --results (junte ali as saídas do Colab e do Kaggle).
Só usa as execuções cujos arquivos existem; o resto é ignorado em silêncio.

  python analise_entrega3.py --results results

Saídas:
  figures/fig_evolucao.pdf        EM e BLEU-4 no teste de cada etapa, com IC de 95% (bootstrap)
  figures/fig_curvas.pdf          perda e EM na validação por época (replicação + continuação, small, ponderada)
  figures/fig_decodificacao.pdf   EM e razão de comprimento na validação x length penalty, por nº de feixes
  figures/fig_matriz_tipos.pdf    matriz tipo de correção da referência x tipo de alteração produzida
  figures/fig_em_tamanho.pdf      EM por faixa de tamanho da entrada, replicação x melhor modelo
  figures/fig_refatoracao.pdf     piloto de refatoração (se houver)
  results/tabela_comparacao.csv   EM/BLEU com IC + McNemar contra a replicação
  results/amostra_erros_<run>.csv amostra para a análise qualitativa (erros, ganhos e perdas)
"""
import argparse
import collections
import difflib
import glob
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--figures", default="figures")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--baseline", default="refine-small", help="execução de referência (replicação da entrega 2)")
a = ap.parse_args()
R = a.results
os.makedirs(a.figures, exist_ok=True)
plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(0)
C = {"base": "#8C8C8C", "paper": "#4C72B0", "best": "#C44E52", "e1": "#DD8452", "e2": "#55A868", "e3": "#8172B3",
     "e4": "#937860"}
KINDS = ["Remoção", "Substituição", "Inserção", "Mista"]


# ----------------------------------------------------------------------------- utilidades
def load_preds(run):
    fn = os.path.join(R, f"predictions_{run}.jsonl")
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else None


def ngr(seg):
    c = collections.Counter()
    for o in range(1, 5):
        for i in range(len(seg) - o + 1):
            c[tuple(seg[i:i + o])] += 1
    return c


def sent_stats(rows):
    """Estatísticas suficientes do BLEU-4 por exemplo -> permite bootstrap rápido do BLEU de corpus."""
    S = np.zeros((len(rows), 10))
    em = np.zeros(len(rows), dtype=bool)
    for k, r in enumerate(rows):
        h, g = r["pred"].split(), r["ref"].split()
        for ng, c in (ngr(h) & ngr(g)).items():
            S[k, len(ng) - 1] += c
        for o in range(4):
            S[k, 4 + o] = max(0, len(h) - o)
        S[k, 8], S[k, 9] = len(h), len(g)
        em[k] = h == g
    return S, em


def bleu_from(S):
    m, p = S[..., :4], S[..., 4:8]
    prec = (m + 1) / (p + 1)
    geo = np.exp(np.log(prec).mean(-1))
    ratio = S[..., 8] / S[..., 9]
    bp = np.where(ratio > 1, 1.0, np.exp(1 - 1 / np.maximum(ratio, 1e-9)))
    return 100 * geo * bp


def boot(S, em, B):
    n = len(em)
    idx = rng.integers(0, n, size=(B, n))
    ems = 100 * em[idx].mean(1)
    bl = bleu_from(S[idx].sum(1))
    return np.percentile(ems, [2.5, 97.5]), np.percentile(bl, [2.5, 97.5])


def mcnemar(base_ok, new_ok):
    b = int((base_ok & ~new_ok).sum())  # replicação acerta, novo erra
    c = int((~base_ok & new_ok).sum())  # replicação erra, novo acerta
    n, k = b + c, min(b, c)
    if n == 0:
        return b, c, 1.0
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    p = min(1.0, 2 * sum(math.exp(x) for x in lp))  # teste exato bilateral
    return b, c, p


def kind(src, tgt):
    ops = {op for op, *_ in difflib.SequenceMatcher(a=src, b=tgt, autojunk=False).get_opcodes() if op != "equal"}
    if not ops:
        return "Nenhuma"
    return "Mista" if len(ops) > 1 else {"delete": "Remoção", "replace": "Substituição", "insert": "Inserção"}[ops.pop()]


# ----------------------------------------------------------------------------- execuções disponíveis
paper = pd.read_csv(os.path.join(R, "paper_reference.csv")).iloc[0] if os.path.exists(os.path.join(R, "paper_reference.csv")) else None
runs = collections.OrderedDict()  # run -> rótulo
runs[a.baseline] = "E0 Replicação\n(feixe 5)"
dec = sorted(glob.glob(os.path.join(R, "results_e1_dec_*.csv")))
for fn in dec:
    r = pd.read_csv(fn).iloc[0]
    name = os.path.basename(fn)[8:-4]
    tag = "escolhida na val." if str(r.get("chosen_on_val", "")).lower() == "true" else "config. do artigo"
    runs[name] = f"E1 Decodif.\n(feixe {int(r.beams)}, lp {r.length_penalty:g})"
    runs[name] += "\n" + tag
for run, lab in [("e2_cont", "E2 Continuação\n(+3 épocas)"), ("e3_small", "E3 CodeT5-small"),
                 ("e4_peso", "E4 Perda\nponderada")]:
    runs[run] = lab
for fn in sorted(glob.glob(os.path.join(R, "results_e2_cont_*.csv"))):  # E2 avaliado com a decodificação do E1
    name = os.path.basename(fn)[8:-4]
    r = pd.read_csv(fn).iloc[0]
    runs[name] = f"E2 + decodif.\n(feixe {int(r.beams)}, lp {r.length_penalty:g})"

data = {}
for run in list(runs):
    rows = load_preds(run)
    if rows is None:
        runs.pop(run)
        continue
    S, em = sent_stats(rows)
    data[run] = dict(rows=rows, S=S, em=em)
print("execuções encontradas:", list(runs))
if a.baseline not in data:
    raise SystemExit(f"faltam as predições da replicação (predictions_{a.baseline}.jsonl) em {R}")

# ----------------------------------------------------------------------------- tabela com IC e McNemar
tab = []
base_ok = data[a.baseline]["em"]
for run, lab in runs.items():
    d = data[run]
    (el, eh), (bl, bh) = boot(d["S"], d["em"], a.boot)
    b, c, p = mcnemar(base_ok, d["em"]) if run != a.baseline and len(d["em"]) == len(base_ok) else (None, None, None)
    S = d["S"].sum(0)
    tab.append({"run": run, "rotulo": lab.replace("\n", " "), "EM": round(100 * d["em"].mean(), 2),
                "EM_ic95": f"[{el:.2f}, {eh:.2f}]", "BLEU": round(float(bleu_from(S)), 2), "BLEU_ic95": f"[{bl:.2f}, {bh:.2f}]",
                "len_ratio": round(S[8] / S[9], 3),
                "inalteradas_pct": round(100 * np.mean([r["pred"].split() == r["src"].split() for r in d["rows"]]), 2),
                "so_replicacao_acerta": b, "so_este_acerta": c, "mcnemar_p": None if p is None else f"{p:.2g}"})
tab = pd.DataFrame(tab)
tab.to_csv(os.path.join(R, "tabela_comparacao.csv"), index=False)
print(tab.to_string(index=False))

# melhor execução no teste (fora a replicação), usada nas figuras de comparação detalhada
cands = [r for r in runs if r != a.baseline]
best = max(cands, key=lambda r: data[r]["em"].mean()) if cands else None

# ----------------------------------------------------------------------------- fig: evolução
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
labels = (["Artigo\n(CodeT5-base)"] if paper is not None else []) + list(runs.values())
for ax, met in zip(axes, ["EM", "BLEU"]):
    vals, lo, hi, cols = [], [], [], []
    if paper is not None:
        vals.append(paper[met]); lo.append(0); hi.append(0); cols.append(C["paper"])
    for run in runs:
        row = tab[tab.run == run].iloc[0]
        l, h = map(float, row[f"{met}_ic95"].strip("[]").split(","))
        vals.append(row[met]); lo.append(row[met] - l); hi.append(h - row[met])
        cols.append(C["base"] if run == a.baseline else (C["best"] if run == best else C.get(run[:2], "#DD8452")))
    x = np.arange(len(vals))
    ax.bar(x, vals, color=cols, yerr=[lo, hi], capsize=2, error_kw={"lw": 0.7})
    for xx, v, h in zip(x, vals, hi):
        ax.text(xx, v + h, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5)
    base_v = tab[tab.run == a.baseline][met].iloc[0]
    ax.axhline(base_v, color=C["base"], lw=0.7, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=4.8)
    ax.set_title("Exact Match no teste (%)" if met == "EM" else "BLEU-4 no teste")
    ax.grid(axis="y", alpha=0.3)
    lo_y = min(v - l for v, l in zip(vals, lo))
    ax.set_ylim(max(0, lo_y - (3 if met == "EM" else 4)), max(v + h for v, h in zip(vals, hi)) + (1.5 if met == "EM" else 2))
fig.tight_layout(); fig.savefig(os.path.join(a.figures, "fig_evolucao.pdf")); plt.close(fig)
print("[ok] fig_evolucao.pdf")

# ----------------------------------------------------------------------------- fig: curvas por época
logs = {}
for run in ["refine-small", "e2_cont", "e3_small", "e4_peso"]:
    fn = os.path.join(R, f"training_log_{run}.csv")
    if os.path.exists(fn):
        logs[run] = pd.read_csv(fn)
if logs:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    off = int(logs["refine-small"].epoch.max()) if "refine-small" in logs else 0
    sty = {"refine-small": ("E0 Replicação", C["base"], "o"), "e2_cont": ("E2 Continuação de E0", C["e2"], "s"),
           "e3_small": ("E3 CodeT5-small", C["e3"], "^"), "e4_peso": ("E4 Perda ponderada", C["e4"], "D")}
    for run, df in logs.items():
        lab, col, mk = sty[run]
        ep = df.epoch + (off if run == "e2_cont" else 0)
        ax1.plot(ep, df.dev_loss, marker=mk, ms=3, color=col, label=lab)
        if "val_EM" in df:
            ax2.plot(ep, df.val_EM, marker=mk, ms=3, color=col, label=lab)
    if "e2_cont" in logs and off:
        for ax in (ax1, ax2):
            ax.axvline(off + 0.5, color="gray", lw=0.6, ls=":")
        ax2.text(off + 0.6, ax2.get_ylim()[0], "retomada", fontsize=5.5, va="bottom", color="gray")
    ax1.set_title("Perda na validação"); ax2.set_title("EM na validação (%, 1.000 ex., guloso)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Época"); ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax1.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(a.figures, "fig_curvas.pdf")); plt.close(fig)
    print("[ok] fig_curvas.pdf")

# ----------------------------------------------------------------------------- fig: varredura de decodificação
sw = sorted(glob.glob(os.path.join(R, "decode_sweep_*.csv")))
if sw:
    df = pd.read_csv(sw[0])
    print(df.to_string(index=False))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    g1 = df[df.beams == 1]
    for b, col in zip(sorted(df.beams.unique()), ["#999999", C["e1"], C["best"], C["e2"]]):
        s = df[df.beams == b].sort_values("length_penalty")
        if b == 1:
            for ax, m in ((ax1, "EM"), (ax2, "len_ratio")):
                ax.axhline(float(s[m].iloc[0]), color=col, ls="--", lw=0.8, label="guloso (1 feixe)")
            continue
        ax1.plot(s.length_penalty, s.EM, marker="o", ms=3, color=col, label=f"{b} feixes")
        ax2.plot(s.length_penalty, s.len_ratio, marker="o", ms=3, color=col, label=f"{b} feixes")
    ax2.axhline(1.0, color="black", lw=0.6, ls=":")
    ax1.set_title("EM na validação (%)"); ax2.set_title("Comprimento predição / referência")
    for ax in (ax1, ax2):
        ax.set_xlabel("length penalty"); ax.grid(alpha=0.3)
    ax1.legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(a.figures, "fig_decodificacao.pdf")); plt.close(fig)
    print("[ok] fig_decodificacao.pdf")


# ----------------------------------------------------------------------------- fig: matriz de tipos
def kinds_of(rows):
    return pd.DataFrame([{"ref": kind(r["src"].split(), r["ref"].split()), "pred": kind(r["src"].split(), r["pred"].split()),
                          "em": r["pred"].split() == r["ref"].split(), "n_src": len(r["src"].split())} for r in rows])


show = [a.baseline] + ([best] if best else [])
K = {run: kinds_of(data[run]["rows"]) for run in show}
fig, axes = plt.subplots(1, len(show), figsize=(3.5 * len(show), 2.6))
axes = np.atleast_1d(axes)
cols_k = KINDS + ["Nenhuma"]
for ax, run in zip(axes, show):
    d = K[run]
    M = pd.crosstab(d.ref, d.pred, normalize="index").reindex(index=KINDS, columns=cols_k).fillna(0) * 100
    im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=100)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v > 55 else "black")
    ax.set_xticks(range(len(cols_k))); ax.set_xticklabels(["Remoção", "Substit.", "Inserção", "Mista", "Sem\nalteração"], fontsize=6)
    ax.set_yticks(range(len(KINDS))); ax.set_yticklabels([f"{k} (EM {100 * d[d.ref == k].em.mean():.0f}%)" for k in KINDS], fontsize=6)
    ax.set_xlabel("Tipo de alteração feita pelo modelo"); ax.set_title(runs[run].replace("\n", " "), fontsize=7)
axes[0].set_ylabel("Tipo da correção de referência")
fig.colorbar(im, ax=axes.tolist(), fraction=0.025, label="% da linha")
fig.savefig(os.path.join(a.figures, "fig_matriz_tipos.pdf"), bbox_inches="tight"); plt.close(fig)
print("[ok] fig_matriz_tipos.pdf")

# ----------------------------------------------------------------------------- fig: EM por tamanho da entrada
bins = [0, 20, 30, 40, 50, 1000]
blab = ["<20", "20-29", "30-39", "40-49", "≥50"]
fig, ax = plt.subplots(figsize=(3.4, 2.3))
w = 0.8 / len(show)
for k, run in enumerate(show):
    d = K[run].assign(bin=pd.cut(K[run].n_src, bins, right=False, labels=blab))
    g = d.groupby("bin", observed=False).em.agg(["mean", "size"])
    se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"].clip(lower=1))
    ax.bar(np.arange(len(blab)) + (k - (len(show) - 1) / 2) * w, 100 * g["mean"], w, yerr=196 * se, capsize=2,
           color=C["base"] if run == a.baseline else C["best"], label=runs[run].split("\n")[0], error_kw={"lw": 0.6})
ax.set_xticks(range(len(blab))); ax.set_xticklabels(blab)
ax.set_xlabel("Tamanho da entrada (tokens)"); ax.set_ylabel("EM (%)"); ax.legend(fontsize=6); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(a.figures, "fig_em_tamanho.pdf")); plt.close(fig)
print("[ok] fig_em_tamanho.pdf")
for run in show:
    d = K[run]
    print(run, "EM por tipo:", (100 * d.groupby("ref").em.mean()).round(1).to_dict())

# ----------------------------------------------------------------------------- amostras para análise qualitativa
def diff_str(src, tgt):
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=src, b=tgt, autojunk=False).get_opcodes():
        if op == "delete":
            out.append(f"-[{' '.join(src[i1:i2])}]")
        elif op == "insert":
            out.append(f"+[{' '.join(tgt[j1:j2])}]")
        elif op == "replace":
            out.append(f"[{' '.join(src[i1:i2])}]->[{' '.join(tgt[j1:j2])}]")
    return " ".join(out)


for run in show:
    rows, d = data[run]["rows"], K[run]
    err = [i for i in range(len(rows)) if not d.em[i]]
    pick = sorted(np.random.default_rng(1).choice(err, size=min(60, len(err)), replace=False).tolist())
    rec = [{"idx": i, "tipo_ref": d.ref[i], "tipo_pred": d.pred[i], "diff_ref": diff_str(rows[i]["src"].split(), rows[i]["ref"].split()),
            "diff_pred": diff_str(rows[i]["src"].split(), rows[i]["pred"].split()), "src": rows[i]["src"],
            "ref": rows[i]["ref"], "pred": rows[i]["pred"], "categoria": ""} for i in pick]
    pd.DataFrame(rec).to_csv(os.path.join(R, f"amostra_erros_{run}.csv"), index=False)
if best:
    b0, b1 = data[a.baseline], data[best]
    for nm, mask in (("ganhos", ~b0["em"] & b1["em"]), ("perdas", b0["em"] & ~b1["em"])):
        ids = np.where(mask)[0][:40]
        pd.DataFrame([{"idx": int(i), "src": b0["rows"][i]["src"], "ref": b0["rows"][i]["ref"],
                       "pred_replicacao": b0["rows"][i]["pred"], f"pred_{best}": b1["rows"][i]["pred"],
                       "diff_ref": diff_str(b0["rows"][i]["src"].split(), b0["rows"][i]["ref"].split())} for i in ids]
                     ).to_csv(os.path.join(R, f"{nm}_{best}.csv"), index=False)
    print(f"melhor execução: {best}; ganhos={int((~b0['em'] & b1['em']).sum())} perdas={int((b0['em'] & ~b1['em']).sum())}")

# ----------------------------------------------------------------------------- piloto de refatoração
bruns = [("b_copia", "Cópia da\nentrada"), ("b_zeroshot", "Ckpt. refin.\nsem ajuste"), ("b_pre", "Ajuste a partir\ndo pré-treino"),
         ("b_ref", "Ajuste a partir\ndo ckpt. refin.")]
res = {}
for run, lab in bruns:
    fn = os.path.join(R, f"results_{run}.csv")
    if os.path.exists(fn):
        res[run] = pd.read_csv(fn).iloc[0]
if res:
    first = next(iter(res.values()))
    res = {"b_copia": pd.Series({"BLEU": first.copy_BLEU, "EM": first.copy_EM}), **res}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.4))
    for ax, m in zip(axes, ["BLEU", "EM"]):
        names = [dict(bruns)[r] for r in res]
        vals = [float(res[r][m]) for r in res]
        bars = ax.bar(range(len(vals)), vals, color=["#999999", C["e1"], C["e3"], C["best"]][:len(vals)])
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, fontsize=4.5)
        ax.set_title("BLEU-4" if m == "BLEU" else "EM (%)"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.figures, "fig_refatoracao.pdf")); plt.close(fig)
    print("[ok] fig_refatoracao.pdf")
    for r, v in res.items():
        print(r, dict(v))
