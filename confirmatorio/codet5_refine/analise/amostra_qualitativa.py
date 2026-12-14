#!/usr/bin/env python3
"""Análise qualitativa cega (seção 8 do protocolo).

Passo 1 (antes de anotar):  python amostra_qualitativa.py preparar --saida saida_small
  - sorteia, com random.Random(0), 60 exemplos do teste entre os que pelo menos um de {E5_42, E6_42, Rerank_42} erra;
  - para cada exemplo, embaralha as três saídas (outro random.Random(0), independente do sorteio) e as rotula A, B, C;
  - grava qualitativa/anotacao.csv (para anotar) e qualitativa/chave_NAO_ABRIR.json (quem gerou cada saída);
  - grava qualitativa/exemplos_relatorio.jsonl: 30 exemplos em que o Rerank acerta e E5 e E6 erram, e 30 em que o
    Rerank erra e algum dos dois acerta (semente 0). Esses NÃO são cegos: abra só depois de terminar a anotação.
Passo 2: preencha a coluna "categoria" de anotacao.csv com um número de 1 a 7 (abaixo), sem abrir a chave.
Passo 3 (depois de anotar tudo):  python amostra_qualitativa.py revelar --saida saida_small
  - confere que todas as linhas têm categoria válida e só então junta com a chave e tabula por sistema.

Categorias: 1 correta; 2 equivalente à referência; 3 quase certa (≤ 2 tokens); 4 remoção indevida;
5 edição em outro lugar; 6 mesma região, edição diferente; 7 idêntica à entrada."""
import argparse
import csv
import json
import os
import random

from comum import ler_jsonl, norm

SISTEMAS = ["E5", "E6", "Rerank"]
SEMENTE_EXEMPLOS = 42
CATEGORIAS = {1: "correta", 2: "equivalente à referência", 3: "quase certa (≤ 2 tokens)", 4: "remoção indevida",
              5: "edição em outro lugar", 6: "mesma região, edição diferente", 7: "idêntica à entrada"}


def carregar(saida):
    preds = {s: ler_jsonl(os.path.join(saida, "predicoes", f"{s}_s{SEMENTE_EXEMPLOS}.jsonl")) for s in SISTEMAS}
    n = len(preds["E5"])
    assert all(len(v) == n for v in preds.values())
    ok = {s: [norm(r["pred"]) == norm(r["ref"]) for r in v] for s, v in preds.items()}
    return preds, ok, n


def preparar(saida):
    pasta = os.path.join(saida, "qualitativa")
    if os.path.exists(os.path.join(pasta, "anotacao.csv")):
        raise SystemExit("qualitativa/anotacao.csv já existe; não sobrescrevo uma anotação em andamento")
    os.makedirs(pasta, exist_ok=True)
    preds, ok, n = carregar(saida)
    elegiveis = [i for i in range(n) if not all(ok[s][i] for s in SISTEMAS)]
    amostra = random.Random(0).sample(elegiveis, min(60, len(elegiveis)))
    emb = random.Random(0)
    linhas, chave = [], {}
    for k, i in enumerate(amostra, 1):
        ordem = SISTEMAS[:]
        emb.shuffle(ordem)
        for letra, s in zip("ABC", ordem):
            r = preds[s][i]
            linhas.append({"exemplo": k, "saida": letra, "entrada": r["src"], "referencia": r["ref"],
                           "predicao": r["pred"], "categoria": "", "observacao": ""})
            chave[f"{k}{letra}"] = {"sistema": s, "indice_teste": i}
    with open(os.path.join(pasta, "anotacao.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    json.dump(chave, open(os.path.join(pasta, "chave_NAO_ABRIR.json"), "w"), indent=1)
    # exemplos para o relatório (não cegos)
    ganho = [i for i in range(n) if ok["Rerank"][i] and not ok["E5"][i] and not ok["E6"][i]]
    perda = [i for i in range(n) if not ok["Rerank"][i] and (ok["E5"][i] or ok["E6"][i])]
    rng = random.Random(0)
    sel = [("rerank_acerta_ambos_erram", i) for i in rng.sample(ganho, min(30, len(ganho)))] + \
          [("rerank_erra_algum_acerta", i) for i in rng.sample(perda, min(30, len(perda)))]
    with open(os.path.join(pasta, "exemplos_relatorio.jsonl"), "w", encoding="utf-8") as f:
        for grupo, i in sel:
            f.write(json.dumps({"grupo": grupo, "indice_teste": i, "entrada": preds["E5"][i]["src"],
                                "referencia": preds["E5"][i]["ref"],
                                **{s: preds[s][i]["pred"] for s in SISTEMAS}}, ensure_ascii=False) + "\n")
    print(f"{len(amostra)} exemplos sorteados de {len(elegiveis)} elegíveis; {len(linhas)} saídas para anotar em "
          f"{pasta}/anotacao.csv")
    print(f"exemplos para o relatório: {len(ganho)} ganhos e {len(perda)} perdas do Rerank; 30 de cada sorteados")


def revelar(saida):
    pasta = os.path.join(saida, "qualitativa")
    linhas = list(csv.DictReader(open(os.path.join(pasta, "anotacao.csv"), encoding="utf-8")))
    faltam = [f"{r['exemplo']}{r['saida']}" for r in linhas if r["categoria"].strip() not in map(str, CATEGORIAS)]
    if faltam:
        raise SystemExit(f"{len(faltam)} saídas sem categoria válida (ex.: {faltam[:5]}); termine a anotação antes")
    chave = json.load(open(os.path.join(pasta, "chave_NAO_ABRIR.json")))
    tab = {s: {c: 0 for c in CATEGORIAS} for s in SISTEMAS}
    for r in linhas:
        tab[chave[f"{r['exemplo']}{r['saida']}"]["sistema"]][int(r["categoria"])] += 1
    L = ["# Análise qualitativa cega: categorias por sistema (semente 42)", "",
         "| Categoria | " + " | ".join(SISTEMAS) + " |", "|---|" + "---|" * len(SISTEMAS)]
    for c, nome in CATEGORIAS.items():
        L.append(f"| {c}. {nome} | " + " | ".join(str(tab[s][c]) for s in SISTEMAS) + " |")
    L.append(f"| Total | " + " | ".join(str(sum(tab[s].values())) for s in SISTEMAS) + " |")
    open(os.path.join(pasta, "qualitativa.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(tab, open(os.path.join(pasta, "qualitativa.json"), "w"), indent=1, ensure_ascii=False)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("passo", choices=["preparar", "revelar"])
    ap.add_argument("--saida", required=True)
    args = ap.parse_args()
    preparar(args.saida) if args.passo == "preparar" else revelar(args.saida)


if __name__ == "__main__":
    main()
