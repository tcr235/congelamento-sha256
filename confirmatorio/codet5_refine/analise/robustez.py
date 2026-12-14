#!/usr/bin/env python3
"""Robustez 2 e 4 (seção 6 do protocolo), sobre as predições gravadas por confirmatorio.py.
2) Avaliador oficial: BLEU-4 com evaluator/bleu.py do repositório do CodeT5 (cópia sem alterações em
   bleu_oficial.py) e EM oficial (pred.strip() == ref.strip(), como em run_gen.py). Se diferirem dos nossos na 2ª
   casa decimal, reportam-se os oficiais.
4) EM por tipo de correção (remoção, substituição, inserção, mista), média nas sementes, com IC 95% (bootstrap).
Uso: python robustez.py --saida saida_small"""
import argparse
import glob
import json
import os
import re
import tempfile

import numpy as np

import estatistica as est
from bleu_oficial import _bleu
from comum import TIPOS, acertos, edit_kind, ler_jsonl, metricas


def oficial(preds, refs):
    for x in preds + refs:
        assert "\n" not in x.strip(), "quebra de linha dentro de uma predição/referência"
    with tempfile.TemporaryDirectory() as t:
        po, ro = os.path.join(t, "pred.txt"), os.path.join(t, "gold.txt")
        open(po, "w", encoding="utf-8").write("".join(p.strip() + "\n" for p in preds))
        open(ro, "w", encoding="utf-8").write("".join(r.strip() + "\n" for r in refs))
        bleu = _bleu(ro, po)
    em = 100.0 * float(np.mean([p.strip() == r.strip() for p, r in zip(preds, refs)]))
    return {"BLEU": bleu, "EM": round(em, 2)}


def f2(x):
    return f"{x:.2f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True, help="pasta de saída do confirmatorio.py")
    ap.add_argument("--reamostragens", type=int, default=est.N_REAMOSTRAGENS)
    args = ap.parse_args()
    arquivos = sorted(glob.glob(os.path.join(args.saida, "predicoes", "*.jsonl")))
    assert arquivos, "rode o confirmatorio.py antes"
    L = ["# Robustez: avaliador oficial e EM por tipo de correção", "",
         "## Avaliador oficial (CodeT5 evaluator/bleu.py; EM = pred.strip() == ref.strip())", "",
         "| Predições | EM nossa | EM oficial | BLEU nosso | BLEU oficial | Igual na 2ª casa? |", "|---|---|---|---|---|---|"]
    res, por_sistema = {"avaliador_oficial": {}, "em_por_tipo": {}}, {}
    tipos = None
    for a in arquivos:
        nome = os.path.basename(a)[:-6]
        rs = ler_jsonl(a)
        preds, refs, srcs = [r["pred"] for r in rs], [r["ref"] for r in rs], [r["src"] for r in rs]
        nosso = metricas(preds, refs, srcs)
        of = oficial(preds, refs)
        igual = round(nosso["EM"], 2) == of["EM"] and round(nosso["BLEU"], 2) == of["BLEU"]
        res["avaliador_oficial"][nome] = {"nosso": {"EM": round(nosso["EM"], 2), "BLEU": round(nosso["BLEU"], 2)},
                                          "oficial": of, "igual_2a_casa": igual}
        L.append(f"| {nome} | {f2(nosso['EM'])} | {f2(of['EM'])} | {f2(nosso['BLEU'])} | {f2(of['BLEU'])} | "
                 f"{'sim' if igual else '**não: reportar o oficial**'} |")
        if tipos is None:
            tipos = np.array([edit_kind(s, r) for s, r in zip(srcs, refs)])
        m = re.match(r"(.+)_s(\d+)$", nome)
        por_sistema.setdefault(m.group(1) if m else nome, []).append(acertos(preds, refs))
    L += ["", "## EM por tipo de correção (média nas sementes; IC 95% por *bootstrap*)", "",
          "| Sistema | " + " | ".join(f"{t} (n={int((tipos == t).sum())})" for t in TIPOS) + " |",
          "|---|" + "---|" * len(TIPOS)]
    for nome, vets in por_sistema.items():
        M = np.stack(vets)
        cel, res["em_por_tipo"][nome] = [], {}
        for t in TIPOS:
            sub = M[:, tipos == t]
            em = float(sub.mean() * 100) if sub.size else float("nan")
            ic = est.bootstrap_ic_em(sub, args.reamostragens)
            res["em_por_tipo"][nome][t] = {"EM": em, "ic95": ic}
            cel.append(f"{f2(em)} ({f2(ic[0])}–{f2(ic[1])})")
        L.append(f"| {nome} ({len(vets)} semente{'s' if len(vets) > 1 else ''}) | " + " | ".join(cel) + " |")
    outros = int((~np.isin(tipos, TIPOS)).sum())
    if outros:
        L += ["", f"{outros} exemplos com tipo 'Nenhuma' (referência igual à entrada) ficam fora da tabela por tipo."]
    open(os.path.join(args.saida, "robustez.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(args.saida, "robustez.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
