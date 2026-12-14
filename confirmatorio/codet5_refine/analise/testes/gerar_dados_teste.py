#!/usr/bin/env python3
"""Gera arquivos FALSOS no formato exato de codet5_refine.py (predictions_, nbest_, scores_) para testar a análise
ponta a ponta. Cenário 'efeito': o plano de edição é um pouco melhor e os juízes são informativos (o reranqueamento
deve ganhar). Cenário 'nulo': E5 e E6 iguais e juízes sem informação (nenhuma hipótese de diferença deve passar)."""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from comum import edit_plan, nome_execucao  # noqa: E402

VOC = [f"VAR_{k}" for k in range(1, 9)] + [f"METHOD_{k}" for k in range(1, 5)] + \
      ["(", ")", "{", "}", ";", "=", "return", "if", "+", "1", "0", "this", "."]


def editar(src, rng):
    t = src.split()
    op = rng.choice(["del", "rep", "ins", "mix"])
    i = rng.randrange(1, len(t) - 1)
    if op == "del":
        t = t[:i] + t[i + rng.randint(1, 3):]
    elif op == "rep":
        t = t[:i] + [rng.choice(VOC)] + t[i + 1:]
    elif op == "ins":
        t = t[:i] + [rng.choice(VOC) for _ in range(rng.randint(1, 3))] + t[i:]
    else:
        t = t[:i] + [rng.choice(VOC)] + t[i + 2:]
        j = rng.randrange(1, len(t))
        t = t[:j] + [rng.choice(VOC)] + t[j:]
    return " ".join(t)


def exemplos(n, rng):
    out = []
    while len(out) < n:
        src = "public void METHOD_1 ( ) { " + " ".join(rng.choice(VOC) for _ in range(rng.randint(6, 25))) + " }"
        ref = editar(src, rng)
        if ref != src:
            out.append((src, ref))
    return out


def nbest(src, ref, p_ref, rng, k=10):
    cands = []
    if rng.random() < p_ref:
        cands.append(ref)
    while len(cands) < k:
        c = editar(src, rng) if rng.random() > 0.1 else src
        if c not in cands:
            cands.append(c)
    rng.shuffle(cands)
    if ref in cands and rng.random() < 0.6:      # a referência tende a vir no topo
        cands.remove(ref)
        cands.insert(0, ref)
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", required=True)
    ap.add_argument("--cenario", choices=["efeito", "nulo"], required=True)
    ap.add_argument("--tarefa", default="small")
    ap.add_argument("--n_teste", type=int, default=800)
    ap.add_argument("--n_valid", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(args.pasta, exist_ok=True)
    rng = random.Random(123)
    dados = {"valid": exemplos(args.n_valid, rng), "test": exemplos(args.n_teste, rng)}
    p_ref = {"e5": 0.40, "e6": 0.36} if args.cenario == "efeito" else {"e5": 0.38, "e6": 0.38}
    bonus = 3.0 if args.cenario == "efeito" else 0.0
    sementes = [42, 7, 2026]
    nbs = {}
    for s in sementes:
        for f in ("e5", "e6"):
            run = nome_execucao(f, args.tarefa, s)
            r2 = random.Random(f"{run}")
            for split, exs in dados.items():
                linhas = []
                for i, (src, ref) in enumerate(exs):
                    cs = nbest(src, ref, p_ref[f], r2)
                    raw = [(f"{edit_plan(src, c) if r2.random() > 0.1 else '<del> ; <end>'} <code> {c}") if f == "e5"
                           else c for c in cs]
                    linhas.append({"i": i, "src": src, "ref": ref, "cands": cs,
                                   "scores": [round(-0.1 * k, 5) for k in range(len(cs))], "raw": raw})
                nbs[(run, split)] = linhas
                with open(os.path.join(args.pasta, f"nbest_{run}_{split}.jsonl"), "w") as fo:
                    for l in linhas:
                        fo.write(json.dumps(l) + "\n")
                if split == "test":
                    with open(os.path.join(args.pasta, f"predictions_{run}.jsonl"), "w") as fo:
                        for l in linhas:
                            fo.write(json.dumps({"src": l["src"], "ref": l["ref"], "pred": l["cands"][0]}) + "\n")
    runs = [nome_execucao(f, args.tarefa, s) for s in sementes for f in ("e5", "e6")]
    for juiz in runs:
        r3 = random.Random(f"juiz-{juiz}")
        for split, exs in dados.items():
            with open(os.path.join(args.pasta, f"scores_{juiz}_{split}.jsonl"), "w") as fo:
                for i, (src, ref) in enumerate(exs):
                    uni = []
                    for run in sorted(runs):
                        for c in nbs[(run, split)][i]["cands"]:
                            if c not in uni:
                                uni.append(c)
                    tot, med, nt = [], [], []
                    for c in uni:
                        n = len(c.split()) + 1
                        t = -2.0 - 0.05 * n + r3.gauss(0, 1.5) + (bonus if c == ref else 0.0)
                        tot.append(round(t, 5)); nt.append(n); med.append(round(t / n, 6))
                    fo.write(json.dumps({"i": i, "cands": uni, "logp_total": tot, "logp_mean": med, "ntok": nt,
                                         "truncated": [False] * len(uni), "scores": med}) + "\n")
    print(f"dados falsos ({args.cenario}) em {args.pasta}")


if __name__ == "__main__":
    main()
