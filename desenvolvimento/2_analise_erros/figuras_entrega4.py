#!/usr/bin/env python3
"""
Estatísticas e figuras da entrega 4. Lê tudo de --dados (subpastas small/ e medium/) e escreve:
  figures/fig_evolucao.pdf, fig_decodificacao.pdf, fig_curvas.pdf, fig_matriz_tipos.pdf   (entrega 3, regeradas)
  figures/fig_final.pdf          EM no teste com IC 95%: artigo x controle x formato de edição x reranqueamento
  figures/fig_tipos_final.pdf    EM por tipo de correção: controle x formato de edição x reranqueamento
  figures/fig_curvas_e5e6.pdf    EM na validação por época: formato de edição x controle (small e medium)
  estatisticas_entrega4.json       todos os números citados no texto
Uso: python figuras_draft3.py --dados dados --out figures
"""
import argparse
import collections
import difflib
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dados", default="dados")
ap.add_argument("--out", default="figures")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
S, M = os.path.join(a.dados, "small"), os.path.join(a.dados, "medium")
plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(0)
norm = lambda s: " ".join(s.split())
KINDS = ["Remoção", "Substituição", "Inserção", "Mista"]
C = {"paper": "#4C72B0", "paper2": "#A1B6D8", "base": "#8C8C8C", "ctrl": "#B0B0B0", "e1": "#DD8452", "e2": "#55A868",
     "e3": "#8172B3", "e4": "#937860", "edit": "#DD8452", "plain": "#8C8C8C", "rerank": "#C44E52"}
STATS = {}


# ------------------------------------------------------------------ utilidades
def load(path):
    return [json.loads(l) for l in open(path)]


def ngr(seg):
    c = collections.Counter()
    for o in range(1, 5):
        for i in range(len(seg) - o + 1):
            c[tuple(seg[i:i + o])] += 1
    return c


def suff(rows):
    """Estatísticas suficientes do BLEU-4 por exemplo + acerto exato."""
    X = np.zeros((len(rows), 10))
    em = np.zeros(len(rows), dtype=bool)
    for k, r in enumerate(rows):
        h, g = r["pred"].split(), r["ref"].split()
        for ng, c in (ngr(h) & ngr(g)).items():
            X[k, len(ng) - 1] += c
        for o in range(4):
            X[k, 4 + o] = max(0, len(h) - o)
        X[k, 8], X[k, 9] = len(h), len(g)
        em[k] = h == g
    return X, em


def bleu(X):
    m, p = X[..., :4], X[..., 4:8]
    geo = np.exp(np.log((m + 1) / (p + 1)).mean(-1))
    ratio = X[..., 8] / X[..., 9]
    return 100 * geo * np.where(ratio > 1, 1.0, np.exp(1 - 1 / np.maximum(ratio, 1e-9)))


def mcnemar(b0, b1):
    b, c = int((b0 & ~b1).sum()), int((~b0 & b1).sum())
    n, k = b + c, min(b, c)
    if n == 0:
        return b, c, 1.0
    p = min(1.0, 2 * sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2))
                         for i in range(k + 1)))
    return b, c, p


def kind(src, tgt):
    ops = {op for op, *_ in difflib.SequenceMatcher(a=src, b=tgt, autojunk=False).get_opcodes() if op != "equal"}
    if not ops:
        return "Nenhuma"
    return "Mista" if len(ops) > 1 else {"delete": "Remoção", "replace": "Substituição", "insert": "Inserção"}[ops.pop()]


def run_stats(rows, src_rows=None):
    X, em = suff(rows)
    idx = rng.integers(0, len(em), size=(a.boot, len(em)))
    lo, hi = np.percentile(100 * em[idx].mean(1), [2.5, 97.5])
    blo, bhi = np.percentile(bleu(X[idx].sum(1)), [2.5, 97.5])
    T = X.sum(0)
    unch = np.mean([norm(r["pred"]) == norm(r["src"]) for r in rows])
    return dict(em=em, EM=100 * em.mean(), lo=lo, hi=hi, BLEU=float(bleu(T)), blo=blo, bhi=bhi,
                len_ratio=T[8] / T[9], unch=100 * unch)


def by_kind(rows, em):
    k = np.array([kind(r["src"].split(), r["ref"].split()) for r in rows])
    pk = np.array([kind(r["src"].split(), r["pred"].split()) for r in rows])
    return k, pk, {t: 100 * em[k == t].mean() for t in KINDS}


# ------------------------------------------------------------------ dados
SM = {"e0": "refine-small", "e0c": "e0_ctrl", "e1": "e1_dec_b10_lp1", "e2": "e2_cont", "e3": "e3_small",
      "e4": "e4_peso", "e5": "e5_edit", "e6": "e6_full"}
for k in "ABCDEFG":
    SM["rr" + k] = f"rerank_{k}"
small = {k: load(os.path.join(S, f"predictions_{v}.jsonl")) for k, v in SM.items()}
medium = {"e5m": load(os.path.join(M, "predictions_e5m_edit.jsonl")), "e6m": load(os.path.join(M, "predictions_e6m_full.jsonl")),
          "rrm": load(os.path.join(M, "predictions_rerank.jsonl"))}
# o reranqueamento salva src/ref normalizados; confere o alinhamento com as predições originais
for D, base in ((small, "e0"), (medium, "e6m")):
    ref = [norm(r["ref"]) for r in D[base]]
    for k, rows in D.items():
        assert [norm(r["ref"]) for r in rows] == ref, k
        for r, b in zip(rows, D[base]):
            r["src"] = b["src"]
ST = {k: run_stats(v) for k, v in small.items()}
MT = {k: run_stats(v) for k, v in medium.items()}
paper = pd.read_csv(os.path.join(S, "paper_reference.csv")).set_index("task")
P_SMALL, P_SMALL_S = paper.loc["refine-small"], paper.loc["refine-small-codet5-small"]
P_MED = {"EM": 13.96, "BLEU": 87.64, "copy_BLEU": 90.91}


def rec(name, st, ref=None, refname=None):
    d = {k: round(float(st[k]), 2) for k in ("EM", "lo", "hi", "BLEU", "blo", "bhi", "len_ratio", "unch")}
    if ref is not None:
        b, c, p = mcnemar(ref, st["em"])
        d[f"mcnemar_vs_{refname}"] = {"so_ref": b, "so_este": c, "p": float(f"{p:.3g}")}
    STATS[name] = d


for k in small:
    rec(f"small/{k}", ST[k], ST["e0"]["em"], "e0")
for k in ("e5", "rrA", "rrB", "rrC", "rrD", "rrE", "rrF", "rrG"):
    for r in ("e6", "e5", "e2"):
        if k != r:
            b, c, p = mcnemar(ST[r]["em"], ST[k]["em"])
            STATS[f"small/{k}"][f"mcnemar_vs_{r}"] = {"so_ref": b, "so_este": c, "p": float(f"{p:.3g}")}
for k in ("rrA", "rrD", "rrE", "rrF", "rrG"):
    b, c, p = mcnemar(ST["rrB"]["em"], ST[k]["em"])
    STATS[f"small/{k}"]["mcnemar_vs_rrB"] = {"so_ref": b, "so_este": c, "p": float(f"{p:.3g}")}
for k in medium:
    rec(f"medium/{k}", MT[k], MT["e6m"]["em"], "e6m")
b, c, p = mcnemar(MT["e5m"]["em"], MT["rrm"]["em"])
STATS["medium/rrm"]["mcnemar_vs_e5m"] = {"so_ref": b, "so_este": c, "p": float(f"{p:.3g}")}
# fração das reamostragens acima do artigo
for nm, st, pv in (("small/rrB", ST["rrB"], P_SMALL["EM"]), ("small/e5", ST["e5"], P_SMALL["EM"]),
                   ("medium/rrm", MT["rrm"], P_MED["EM"]), ("medium/e5m", MT["e5m"], P_MED["EM"])):
    idx = rng.integers(0, len(st["em"]), size=(a.boot, len(st["em"])))
    STATS[nm]["frac_boot_acima_artigo"] = round(float((100 * st["em"][idx].mean(1) > pv).mean()), 3)
# EM por tipo e distribuição dos tipos de saída
for nm, D, T, keys in (("small", small, ST, ("e0", "e6", "e5", "rrB")), ("medium", medium, MT, ("e6m", "e5m", "rrm"))):
    for k in keys:
        kk, pk, emk = by_kind(D[k], T[k]["em"])
        STATS[f"{nm}/{k}"]["EM_por_tipo"] = {t: round(v, 1) for t, v in emk.items()}
        STATS[f"{nm}/{k}"]["saida_por_tipo_pct"] = {t: round(100 * float((pk == t).mean()), 1) for t in KINDS + ["Nenhuma"]}
    STATS[f"{nm}/n_por_tipo"] = {t: int((kk == t).sum()) for t in KINDS}
STATS["small/uniao_e5_e6"] = round(100 * float((ST["e5"]["em"] | ST["e6"]["em"]).mean()), 2)
STATS["medium/uniao_e5m_e6m"] = round(100 * float((MT["e5m"]["em"] | MT["e6m"]["em"]).mean()), 2)


# ------------------------------------------------------------------ figuras da entrega 3 (regeradas)
def hbars(ax, labels, vals, lo, hi, cols, ref_line=None, title="", pad=1.5, dec=1):
    y = np.arange(len(vals))[::-1]
    xerr = [np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)]
    ax.barh(y, vals, color=cols, xerr=xerr, capsize=2, error_kw={"lw": 0.7}, height=0.7)
    for yy, v, h in zip(y, vals, hi):
        ax.text(h + 0.1, yy, f"{v:.{dec}f}".replace(".", ","), va="center", fontsize=6)
    if ref_line is not None:
        ax.axvline(ref_line, color=C["base"], lw=0.7, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(max(0, min(lo) - 2), max(hi) + pad)


ev = [("Artigo: CodeT5-base (feixe 10)", None, "paper"), ("Artigo: CodeT5-small (feixe 10)", None, "paper2"),
      ("E0: replicação (entrega 2; 4 épocas, feixe 5)", "e0", "base"),
      ("E0': replicação repetida (script novo)", "e0c", "ctrl"), ("E1: E0 + decodificação do artigo (feixe 10)", "e1", "e1"),
      ("E2: E0 + 3 épocas de continuação", "e2", "e2"), ("E3: CodeT5-small (10 épocas)", "e3", "e3"),
      ("E4: perda ponderada p/ inserções", "e4", "e4")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.8 + 0.27 * len(ev)), sharey=True)
for ax, met in zip(axes, ("EM", "BLEU")):
    vals, lo, hi, cols = [], [], [], []
    for lab, k, col in ev:
        if k is None:
            v = float((P_SMALL if col == "paper" else P_SMALL_S)[met])
            vals.append(v); lo.append(v); hi.append(v)
        else:
            st = ST[k]
            vals.append(st[met]); lo.append(st["lo" if met == "EM" else "blo"]); hi.append(st["hi" if met == "EM" else "bhi"])
        cols.append(C[col])
    hbars(ax, [l for l, _, _ in ev], vals, lo, hi, cols, ST["e0"][met],
          "Exact Match no teste (%)" if met == "EM" else "BLEU-4 no teste")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_evolucao.pdf")); plt.close(fig)

sw = pd.read_csv(os.path.join(S, "decode_sweep_e1_dec.csv"))
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
for b, col in zip(sorted(sw.beams.unique()), ["#999999", C["e1"], C["rerank"]]):
    sb = sw[sw.beams == b].sort_values("length_penalty")
    for ax, m in zip(axs, ("EM", "BLEU", "len_ratio")):
        if b == 1:
            ax.axhline(float(sb[m].iloc[0]), color=col, ls="--", lw=0.8, label="guloso (1 feixe)")
        else:
            ax.plot(sb.length_penalty, sb[m], marker="o", ms=3, color=col, label=f"{b} feixes")
axs[2].axhline(1.0, color="black", lw=0.6, ls=":")
for ax, t in zip(axs, ("(a) EM na validação (%)", "(b) BLEU-4 na validação", "(c) Comprimento pred./ref.")):
    ax.set_title(t, fontsize=7.5); ax.set_xlabel("length penalty"); ax.grid(alpha=0.3); ax.set_xticks([1.0, 1.5, 2.0])
axs[0].legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_decodificacao.pdf")); plt.close(fig)

logs = {k: pd.read_csv(os.path.join(S, f"training_log_{v}.csv")) for k, v in
        (("e0", "refine-small"), ("e0c", "e0_ctrl"), ("e2", "e2_cont"), ("e3", "e3_small"), ("e4", "e4_peso"))}
off = int(logs["e0"].epoch.max())
sty = {"e0": ("E0 Replicação", C["base"], "o"), "e0c": ("E0' Repetição", C["paper"], "v"),
       "e2": ("E2 Continuação de E0", C["e2"], "s"), "e3": ("E3 CodeT5-small", C["e3"], "^"), "e4": ("E4 Perda ponderada", C["e4"], "D")}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
for k, df in logs.items():
    lab, col, mk = sty[k]
    ep = df.epoch + (off if k == "e2" else 0)
    ax1.plot(ep, df.dev_loss, marker=mk, ms=3, color=col, label=lab)
    if "val_EM" in df:
        ax2.plot(ep, df.val_EM, marker=mk, ms=3, color=col, label=lab)
g = float(sw.query("beams == 1").EM.iloc[0])
ax2.plot([off], [g], marker="o", ms=4, color=C["base"])
for ax in (ax1, ax2):
    ax.axvline(off + 0.5, color="gray", lw=0.6, ls=":"); ax.set_xlabel("Época"); ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
ax2.text(off + 0.6, ax2.get_ylim()[0] + 0.3, "retomada", fontsize=5.5, va="bottom", color="gray")
ax1.set_title("Perda na validação"); ax2.set_title("EM na validação (%, 1.000 ex., guloso)")
ax1.legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_curvas.pdf")); plt.close(fig)


def matrix(ax, rows, em, title, first):
    k, pk, _ = by_kind(rows, em)
    cols = KINDS + ["Nenhuma"]
    Mx = np.array([[100 * np.mean(pk[k == r] == c) for c in cols] for r in KINDS])
    im = ax.imshow(Mx, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(KINDS)):
        for j in range(len(cols)):
            ax.text(j, i, f"{Mx[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if Mx[i, j] > 55 else "black")
        ax.text(len(cols) - 0.4, i, f"EM\n{100 * em[k == KINDS[i]].mean():.1f}%".replace(".", ","), va="center", fontsize=5.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(["Remoção", "Substit.", "Inserção", "Mista", "Sem\nalteração"], fontsize=6)
    ax.set_yticks(range(len(KINDS))); ax.set_yticklabels(KINDS if first else [], fontsize=6.5)
    ax.set_xlabel("Tipo de alteração feita pelo modelo"); ax.set_title(title, fontsize=7)
    return im


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.35})
matrix(axes[0], small["e0c"], ST["e0c"]["em"], "E0': replicação repetida (script novo)", True)
im = matrix(axes[1], small["e4"], ST["e4"]["em"], "E4: perda ponderada p/ inserções", False)
axes[0].set_ylabel("Tipo da correção de referência")
fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.06, label="% da linha")
fig.savefig(os.path.join(a.out, "fig_matriz_tipos.pdf"), bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ figuras novas (entrega 4)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.9})
rows_s = [("Artigo: CodeT5-base", None, "paper"), ("Replicação (E0, 4 épocas)", "e0", "ctrl"),
          ("Controle: saída normal (E6)", "e6", "plain"), ("Formato de edição (E5)", "e5", "edit"),
          ("Edição + reranqueamento", "rrB", "rerank")]
rows_m = [("Artigo: CodeT5-base", None, "paper"), ("Controle: saída normal (E6m)", "e6m", "plain"),
          ("Formato de edição (E5m)", "e5m", "edit"), ("Edição + reranqueamento", "rrm", "rerank")]
for ax, rows, T, pv, title in ((ax1, rows_s, ST, P_SMALL["EM"], "(a) Refinamento small (EM no teste, %)"),
                               (ax2, rows_m, MT, P_MED["EM"], "(b) Refinamento medium (EM no teste, %)")):
    vals, lo, hi, cols = [], [], [], []
    for lab, k, col in rows:
        if k is None:
            vals.append(pv); lo.append(pv); hi.append(pv)
        else:
            vals.append(T[k]["EM"]); lo.append(T[k]["lo"]); hi.append(T[k]["hi"])
        cols.append(C[col])
    hbars(ax, [l for l, _, _ in rows], vals, lo, hi, cols, None, title, pad=1.6, dec=2)
    ax.axvline(pv, color=C["paper"], lw=0.8, ls="--")
fig.savefig(os.path.join(a.out, "fig_final.pdf"), bbox_inches="tight"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=False)
for ax, D, T, keys, title in ((axes[0], small, ST, ("e6", "e5", "rrB"), "(a) small"),
                              (axes[1], medium, MT, ("e6m", "e5m", "rrm"), "(b) medium")):
    x = np.arange(len(KINDS))
    w = 0.27
    for j, (k, lab, col) in enumerate(zip(keys, ("Controle", "Edição", "Edição + rerank."), (C["plain"], C["edit"], C["rerank"]))):
        _, _, emk = by_kind(D[k], T[k]["em"])
        ax.bar(x + (j - 1) * w, [emk[t] for t in KINDS], w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["Remo-\nção", "Subst.", "Inser-\nção", "Mista"], fontsize=6)
    ax.set_title(title, fontsize=7.5); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("EM no teste (%)")
axes[0].legend(fontsize=5.5, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_tipos_final.pdf")); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1))
for ax, base, pair, title in ((axes[0], S, ("e5_edit", "e6_full"), "(a) small"), (axes[1], M, ("e5m_edit", "e6m_full"), "(b) medium")):
    for run, lab, col, mk in zip(pair, ("Edição", "Controle"), (C["edit"], C["plain"]), ("o", "s")):
        df = pd.read_csv(os.path.join(base, f"training_log_{run}.csv"))
        ax.plot(df.epoch, df.val_EM, marker=mk, ms=3, color=col, label=lab)
    ax.set_title(title, fontsize=7.5); ax.set_xlabel("Época"); ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
axes[0].set_ylabel("EM na validação (%)")
axes[0].legend(fontsize=5.5, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_curvas_e5e6.pdf")); plt.close(fig)

for nm, base, pair in (("small", S, ("e5_edit", "e6_full")), ("medium", M, ("e5m_edit", "e6m_full"))):
    for run in pair:
        df = pd.read_csv(os.path.join(base, f"training_log_{run}.csv"))
        STATS[f"{nm}/curva_{run}"] = df.val_EM.round(1).tolist()

json.dump(STATS, open("estatisticas_entrega4.json", "w"), indent=1, ensure_ascii=False)
for k, v in STATS.items():
    if isinstance(v, dict):
        print(k, {kk: vv for kk, vv in v.items() if kk in ("EM", "lo", "hi", "BLEU", "len_ratio", "unch") or kk.startswith("mcnemar") or kk.startswith("frac")})
    else:
        print(k, v)
