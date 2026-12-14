#!/usr/bin/env python3
"""Figuras do artigo final, geradas a partir das saídas da análise (não entra nas decisões; fora do congelamento).

Uso (na pasta analise/):
    python figuras.py --small saida_small --medium saida_medium \
                      --logs_small ../results/refine-small --logs_medium ../results/refine-medium --saida figuras
Qualquer entrada ausente só faz a figura correspondente ser pulada. Gera PDFs prontos para o Overleaf:
  fig_hipoteses.pdf   diferença de EM por hipótese, IC 95% e uma marca por semente (H1-H5, H1m-H3m)
  fig_sistemas.pdf    EM de cada sistema em cada semente, com a média e o artigo
  fig_tipos.pdf       EM por tipo de correção (média nas sementes, IC 95%)
  fig_qualitativa.pdf categorias da anotação cega por sistema
  fig_curvas.pdf      EM na validação por época, E5 e E6, uma linha por semente
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COL, DUPLA = 3.5, 7.16           # larguras de coluna e de página no IEEEtran (polegadas)
COR = {"E6": "#8c8c8c", "E5": "#dd8452", "Rerank": "#c44e52", "Treinado": "#4c72b0",
       "MesmoFormato": "#55a868", "JuizesTodasSementes": "#8172b3"}
NOME = {"E6": "Controle (E6)", "E5": "Plano de edição (E5)", "Rerank": "Rerank(E5, E6)",
        "MesmoFormato": "Par do mesmo formato", "Treinado": "Reranqueador treinado",
        "JuizesTodasSementes": "Juízes de 6 modelos"}
ROTULO_H = {"H1": "H1  plano > controle", "H2": "H2  rerank > E5", "H3": "H3  rerank > artigo",
            "H4": "H4  formatos > mesmo formato", "H5": "H5  treinado > soma",
            "H1m": "H1m plano > controle", "H2m": "H2m rerank > E5m", "H3m": "H3m rerank > artigo"}
VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def ler(caminho):
    return json.load(open(caminho, encoding="utf-8")) if caminho and os.path.exists(caminho) else None


def salvar(fig, saida, nome):
    caminho = os.path.join(saida, nome)
    fig.savefig(caminho, bbox_inches="tight")
    plt.close(fig)
    print("gerada:", caminho)


def fig_hipoteses(resultados, saida):
    linhas = []
    for tarefa, r in resultados:
        for h, v in r["hipoteses"].items():
            sem = v["por_semente"]
            if v.get("regra_sinal") is None:           # H3: por semente vem a EM; converte para diferença
                sem = [x - v["constante"] for x in sem]
            linhas.append((h, v["diferenca"], v["ic95"], sem, v["suportada"]))
    if not linhas:
        return
    fig, ax = plt.subplots(figsize=(COL, 0.32 * len(linhas) + 0.6))
    for k, (h, d, ic, sem, sup) in enumerate(reversed(linhas)):
        ax.plot(ic, [k, k], color="black", lw=1.2)
        ax.scatter([d], [k], marker="D", s=28, zorder=3, color="black" if sup else "white", edgecolor="black")
        ax.scatter(sem, [k + 0.18] * len(sem), marker="|", s=40, color="#4c72b0", zorder=2)
    ax.axvline(0, color="#c44e52", lw=0.8, ls="--")
    ax.set_yticks(range(len(linhas)))
    ax.set_yticklabels([ROTULO_H.get(h, h) for h, *_ in reversed(linhas)])
    ax.set_xlabel("Diferença de EM (pontos percentuais)")
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.scatter([], [], marker="D", color="black", label="suportada (Holm + sinal)")
    ax.scatter([], [], marker="D", color="white", edgecolor="black", label="não suportada")
    ax.scatter([], [], marker="|", s=40, color="#4c72b0", label="cada semente")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False, fontsize=6, handletextpad=0.3)
    n_medium = sum(1 for t, r in resultados if t == "medium" for _ in r["hipoteses"])
    if 0 < n_medium < len(linhas):                 # separa as famílias small e medium
        ax.axhline(n_medium - 0.5, color="#bbbbbb", lw=0.6)
    salvar(fig, saida, "fig_hipoteses.pdf")


def fig_sistemas(resultados, saida):
    if not resultados:
        return
    fig, axs = plt.subplots(1, len(resultados), figsize=(DUPLA if len(resultados) > 1 else COL, 2.0), squeeze=False)
    for ax, (tarefa, r) in zip(axs[0], resultados):
        nomes = [n for n in NOME if n in r["sistemas"]]
        for k, n in enumerate(nomes):
            t = r["sistemas"][n]
            ax.barh(k, t["EM_media"], color=COR[n], alpha=0.85, height=0.6)
            ax.plot(t["EM_ic95"], [k, k], color="black", lw=1)
            ax.scatter(t["EM_por_semente"], [k] * len(t["EM_por_semente"]), s=10, color="black", zorder=3)
        ax.axvline(r["artigo"], color="black", ls="--", lw=0.8)
        ax.set_yticks(range(len(nomes)))
        ax.set_yticklabels([NOME[n] for n in nomes])
        ax.set_ylim(len(nomes) - 0.5, -1.0)
        ax.text(r["artigo"], -0.6, " artigo", fontsize=7, va="center")
        ems = [x for n in nomes for x in r["sistemas"][n]["EM_por_semente"]] + [r["artigo"]]
        ax.set_xlim(max(0, min(ems) - 3), max(ems) + 2)
        ax.set_xlabel("EM no teste (%)")
        ax.set_title(f"({'ab'[resultados.index((tarefa, r))]}) {tarefa}")
        ax.xaxis.set_major_formatter(VIRGULA)
    fig.tight_layout()
    salvar(fig, saida, "fig_sistemas.pdf")


def fig_tipos(robustezes, saida):
    if not robustezes:
        return
    tipos = ["Remoção", "Substituição", "Inserção", "Mista"]
    fig, axs = plt.subplots(1, len(robustezes), figsize=(DUPLA if len(robustezes) > 1 else COL, 1.9), squeeze=False)
    for j, (ax, (tarefa, r)) in enumerate(zip(axs[0], robustezes)):
        nomes = [n for n in ("E6", "E5", "Rerank", "MesmoFormato", "Treinado") if n in r["em_por_tipo"]]
        larg = 0.8 / len(nomes)
        for k, n in enumerate(nomes):
            em = [r["em_por_tipo"][n][t]["EM"] for t in tipos]
            ic = [r["em_por_tipo"][n][t]["ic95"] for t in tipos]
            xs = [i + (k - (len(nomes) - 1) / 2) * larg for i in range(len(tipos))]
            ax.bar(xs, em, width=larg, color=COR[n], label=NOME[n])
            ax.errorbar(xs, em, yerr=[[e - a for e, (a, b) in zip(em, ic)], [b - e for e, (a, b) in zip(em, ic)]],
                        fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
        ax.set_xticks(range(len(tipos)))
        ax.set_xticklabels(tipos)
        ax.set_ylabel("EM no teste (%)")
        ax.yaxis.set_major_formatter(VIRGULA)
        ax.set_title(f"({'ab'[j]}) {tarefa}")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=len(l), frameon=False)
    fig.tight_layout()
    salvar(fig, saida, "fig_tipos.pdf")


def fig_qualitativa(tabs, saida):
    """tabs: lista de (tarefa, tabela de categorias por sistema); um painel por tarefa."""
    tabs = [(t, x) for t, x in tabs if x]
    if not tabs:
        return
    cats = ["1", "2", "3", "4", "5", "6", "7"]
    nomes_cat = ["correta", "equivalente", "quase certa", "remoção indevida", "edição em outro lugar",
                 "mesma região, outra edição", "idêntica à entrada"]
    cores = ["#2a7f3e", "#7fbf7b", "#d9f0d3", "#e7d4e8", "#c2a5cf", "#9970ab", "#bdbdbd"]
    fig, axs = plt.subplots(1, len(tabs), figsize=(DUPLA if len(tabs) > 1 else COL, 1.5), squeeze=False)
    for j, (ax, (tarefa, tab)) in enumerate(zip(axs[0], tabs)):
        _painel_qualitativa(ax, tab, cats, cores)
        ax.set_title(f"({'ab'[j]}) {tarefa}" + (" (exploratório)" if tarefa == "medium" else ""))
        if j > 0:
            ax.set_yticklabels([])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=cor, label=f"{c}. {nm}") for c, cor, nm in zip(cats, cores, nomes_cat)],
               frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6)
    salvar(fig, saida, "fig_qualitativa.pdf")


def _painel_qualitativa(ax, tab, cats, cores):
    sist = [n for n in NOME if n in tab] + [n for n in tab if n not in NOME]
    for k, s in enumerate(sist):
        tot = sum(tab[s].values()) or 1
        esq = 0.0
        for c, cor in zip(cats, cores):
            v = 100.0 * tab[s].get(c, tab[s].get(int(c), 0)) / tot
            ax.barh(k, v, left=esq, color=cor, edgecolor="white", lw=0.5, height=0.6)
            if v >= 7:
                ax.text(esq + v / 2, k, f"{v:.0f}", ha="center", va="center", fontsize=6)
            esq += v
    ax.set_yticks(range(len(sist)))
    ax.set_yticklabels([NOME.get(s, s) for s in sist])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% das saídas anotadas")


def fig_curvas(pastas, saida, sementes=(42, 7, 2026)):
    paineis = []
    for tarefa, pasta in pastas:
        m = "m" if tarefa == "medium" else ""
        curvas = {}
        for fmt in ("e5", "e6"):
            for s in sementes:
                fn = os.path.join(pasta, f"training_log_{fmt}{m}_s{s}.csv")
                if os.path.exists(fn):
                    rows = list(csv.DictReader(open(fn, encoding="utf-8")))
                    curvas[(fmt, s)] = ([int(r["epoch"]) for r in rows], [float(r["val_EM"]) for r in rows])
        if curvas:
            paineis.append((tarefa, curvas))
    if not paineis:
        return
    fig, axs = plt.subplots(1, len(paineis), figsize=(DUPLA if len(paineis) > 1 else COL, 1.9), squeeze=False)
    estilo = {42: "-", 7: "--", 2026: ":"}
    for j, (ax, (tarefa, curvas)) in enumerate(zip(axs[0], paineis)):
        for (fmt, s), (ep, em) in curvas.items():
            cor = COR["E5" if fmt == "e5" else "E6"]
            ax.plot(ep, em, color=cor, ls=estilo.get(s, "-"), lw=1)
            b = max(range(len(em)), key=lambda i: em[i])
            ax.scatter([ep[b]], [em[b]], color=cor, s=12, zorder=3)
        ax.set_xlabel("Época")
        ax.set_ylabel("EM na validação (%)")
        ax.yaxis.set_major_formatter(VIRGULA)
        ax.set_title(f"({'ab'[j]}) {tarefa}")
        if j == 0:
            ax.plot([], [], color=COR["E5"], label="plano de edição")
            ax.plot([], [], color=COR["E6"], label="controle")
            for s, ls in estilo.items():
                ax.plot([], [], color="black", ls=ls, lw=1, label=f"semente {s}")
            ax.scatter([], [], color="black", s=12, label="ponto escolhido")
            ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    salvar(fig, saida, "fig_curvas.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", default="saida_small")
    ap.add_argument("--medium", default="saida_medium")
    ap.add_argument("--logs_small", default="../results/refine-small")
    ap.add_argument("--logs_medium", default="../results/refine-medium")
    ap.add_argument("--saida", default="figuras")
    args = ap.parse_args()
    os.makedirs(args.saida, exist_ok=True)
    res, rob = [], []
    for tarefa, pasta in (("small", args.small), ("medium", args.medium)):
        r = ler(os.path.join(pasta, "resultados.json"))
        if r:
            from comum import ARTIGO
            r["artigo"] = ARTIGO[tarefa]
            res.append((tarefa, r))
        b = ler(os.path.join(pasta, "robustez.json"))
        if b:
            rob.append((tarefa, b))
    fig_hipoteses(res, args.saida)
    fig_sistemas(res, args.saida)
    fig_tipos(rob, args.saida)
    fig_qualitativa([("small", ler(os.path.join(args.small, "qualitativa", "qualitativa.json"))),
                     ("medium", ler(os.path.join(args.medium, "qualitativa", "qualitativa.json")))], args.saida)
    fig_curvas([(t, p) for t, p in (("small", args.logs_small), ("medium", args.logs_medium)) if os.path.isdir(p)],
               args.saida)


if __name__ == "__main__":
    main()
