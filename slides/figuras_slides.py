"""Gráficos dos slides no estilo da apresentação de referência (vermelho/cinza, DejaVu Sans, grade tracejada)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
RED, DRED, LRED, DGRAY, LGRAY, INK = "#C00000", "#800000", "#E06666", "#555555", "#AAAAAA", "#222222"
VIRG = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": "#BBBBBB", "axes.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": DGRAY, "ytick.color": INK,
    "axes.labelcolor": DGRAY, "xtick.labelsize": 16, "ytick.labelsize": 17, "legend.fontsize": 15,
})


def ler(t, *p):
    return json.load(open(f"{RES}/analise/saida_{t}/" + "/".join(p), encoding="utf-8"))


# ---------------- hipóteses ----------------
ROT = {"H1": "H1  plano > controle", "H2": "H2  rerank > E5", "H3": "H3  rerank > artigo",
       "H4": "H4  formatos > mesmo formato", "H5": "H5  treinado > soma",
       "H1m": "H1m  plano > controle", "H2m": "H2m  rerank > E5", "H3m": "H3m  rerank > artigo"}
linhas = []
for t in ("small", "medium"):
    for h, v in ler(t, "resultados.json")["hipoteses"].items():
        sem = v["por_semente"]
        if v.get("regra_sinal") is None:
            sem = [x - v["constante"] for x in sem]
        linhas.append((h, v["diferenca"], v["ic95"], sem, v["suportada"]))

fig, ax = plt.subplots(figsize=(11.4, 7.1), dpi=100)
n = len(linhas)
for k, (h, d, ic, sem, sup) in enumerate(reversed(linhas)):
    cor = RED if sup else DGRAY
    ax.plot(ic, [k, k], color=cor, lw=3, solid_capstyle="butt")
    ax.scatter(sem, [k + 0.24] * len(sem), marker="|", s=160, lw=2.2, color=LGRAY, zorder=2)
    ax.scatter([d], [k], marker="D", s=170, zorder=3, color=cor if sup else "white", edgecolor=cor, lw=2.2)
    ax.text(max(ic[1], max(sem)) + 0.1, k, f"{d:+.2f}".replace(".", ","), va="center", fontsize=15, fontweight="bold", color=cor)
ax.axvline(0, color=INK, lw=1.2, ls="--")
ax.axhline(2.5, color="#CCCCCC", lw=1.2)
ax.text(4.95, 2.62, "small", ha="right", va="bottom", fontsize=14, color=DGRAY)
ax.text(4.95, 2.38, "medium", ha="right", va="top", fontsize=14, color=DGRAY)
ax.set_yticks(range(n))
ax.set_yticklabels([ROT[h] for h, *_ in reversed(linhas)])
ax.tick_params(axis="y", length=0)
ax.set_xlim(-0.5, 5.0)
ax.set_ylim(-0.6, n - 0.3)
ax.xaxis.grid(True, ls="--", color="#DDDDDD", lw=1)
ax.set_axisbelow(True)
ax.set_xlabel("Diferença de EM (pontos percentuais)")
ax.xaxis.set_major_formatter(VIRG)
ax.legend(handles=[
    Line2D([], [], marker="D", ls="none", ms=11, color=RED, label="suportada (Holm + sinal)"),
    Line2D([], [], marker="D", ls="none", ms=11, mfc="white", mec=DGRAY, mew=2, label="não suportada"),
    Line2D([], [], marker="|", ls="none", ms=14, mew=2.2, color=LGRAY, label="cada semente")],
    loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.4)
fig.tight_layout()
fig.savefig(f"{OUT}/hipoteses_slide.png", dpi=200, facecolor="white")
plt.close(fig)

# ---------------- qualitativa ----------------
cats = ["1", "2", "3", "4", "5", "6", "7"]
nomes = ["correta", "equivalente", "quase certa", "remoção indevida", "edição em outro lugar",
         "mesma região, outra edição", "idêntica à entrada"]
cores = ["#1A7A3C", "#5FAF73", "#B7DDC0", RED, LRED, DRED, LGRAY]
texto = ["white", "white", INK, "white", INK, "white", INK]
SIS = [("E6", "Controle (E6)"), ("E5", "Plano de edição (E5)"), ("Rerank", "Rerank(E5, E6)")]
fig, axs = plt.subplots(1, 2, figsize=(18.0, 4.9), dpi=100, sharey=True)
for ax, t, tit in zip(axs, ("small", "medium"), ("small", "medium (exploratório)")):
    tab = ler(t, "qualitativa", "qualitativa.json")
    for k, (s, _) in enumerate(SIS):
        tot = sum(tab[s].values())
        esq = 0.0
        for c, cor, tc in zip(cats, cores, texto):
            v = 100.0 * tab[s][c] / tot
            ax.barh(k, v, left=esq, color=cor, edgecolor="white", lw=1.2, height=0.66)
            if v >= 7:
                ax.text(esq + v / 2, k, f"{v:.0f}%", ha="center", va="center", fontsize=15, fontweight="bold", color=tc)
            esq += v
    ax.set_yticks(range(len(SIS)))
    ax.set_yticklabels([nm for _, nm in SIS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% das saídas anotadas")
    ax.set_title(tit, fontsize=18, fontweight="bold", color=INK, loc="left")
    ax.xaxis.grid(True, ls="--", color="#DDDDDD", lw=1)
    ax.set_axisbelow(True)
axs[0].invert_yaxis()
fig.legend(handles=[Patch(color=c, label=f"{i}. {nm}") for i, c, nm in zip(cats, cores, nomes)],
           frameon=False, ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=14,
           handlelength=1.2, handletextpad=0.4, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(f"{OUT}/qualitativa_slide.png", dpi=200, facecolor="white")
plt.close(fig)
print("ok")
