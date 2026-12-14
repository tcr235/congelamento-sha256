#!/usr/bin/env python3
"""Robustez 1 (seção 6 do protocolo): vazamento treino -> teste.
Um exemplo de teste é DUPLICADO se sua entrada, com espaços normalizados, aparece igual no treino; é DUPLICADO DE
PAR se entrada e saída aparecem iguais. A análise sem duplicados exclui os duplicados de entrada (o critério mais
amplo, que contém os de par). Roda na CPU.
Uso: python vazamento.py --tarefa small --saida vazamento_small.json
(no Apuana: carregue o ambiente e o modo offline do config.sh; os dados vêm do cache em ~/hf_cache)"""
import argparse
import hashlib
import json

from comum import norm


def hash_entradas(srcs):
    return hashlib.sha256("\n".join(norm(s) for s in srcs).encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefa", choices=["small", "medium"], required=True)
    ap.add_argument("--saida", required=True)
    args = ap.parse_args()
    from datasets import load_dataset
    d = load_dataset("google/code_x_glue_cc_code_refinement", args.tarefa)
    treino_ent = {norm(r["buggy"]) for r in d["train"]}
    treino_par = {(norm(r["buggy"]), norm(r["fixed"])) for r in d["train"]}
    teste = list(d["test"])
    dup_ent = [i for i, r in enumerate(teste) if norm(r["buggy"]) in treino_ent]
    dup_par = [i for i, r in enumerate(teste) if (norm(r["buggy"]), norm(r["fixed"])) in treino_par]
    # informativo: entrada duplicada mas com correção diferente no treino
    out = {"tarefa": args.tarefa, "n_treino": len(d["train"]), "n_teste": len(teste),
           "hash_teste": hash_entradas([r["buggy"] for r in teste]),
           "n_duplicata_entrada": len(dup_ent), "pct_duplicata_entrada": round(100 * len(dup_ent) / len(teste), 2),
           "n_duplicata_par": len(dup_par), "pct_duplicata_par": round(100 * len(dup_par) / len(teste), 2),
           "duplicata_entrada": dup_ent, "duplicata_par": dup_par}
    json.dump(out, open(args.saida, "w"), indent=1)
    print({k: v for k, v in out.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
