#!/usr/bin/env python3
"""Análise confirmatória da etapa final, como fixada no protocolo pré-registrado (23/11/2026; desvios na seção 10).

Família principal (small): H1-H5 com Holm (alfa 0,05). Família medium: H1m-H3m com Holm.
Uso (na pasta analise/, depois que os treinos e os scores terminarem):
    python confirmatorio.py --tarefa small  --pasta ../results/refine-small  --saida saida_small
    python confirmatorio.py --tarefa medium --pasta ../results/refine-medium --saida saida_medium
Opcional: --duplicatas vazamento_small.json (gerado por vazamento.py) para a análise de robustez sem duplicados.

Nada aqui é escolhido olhando o teste: o par da H4 e o C da H5 vêm da validação; o resto é fixo.
"""
import argparse
import hashlib
import json
import os
import platform
import sys

import numpy as np

import estatistica as est
import h5_reranqueador as h5
from comum import (ARTIGO, SEMENTES, acertos, carregar_nbest, carregar_notas, carregar_predicoes, escrever_jsonl,
                   metricas, nome_execucao, norm)
from reranqueamento import oraculo, reranquear

AQUI = os.path.dirname(os.path.abspath(__file__))
ARQUIVOS_CONGELADOS = ["comum.py", "estatistica.py", "reranqueamento.py", "h5_reranqueador.py", "confirmatorio.py",
                       "robustez.py", "vazamento.py", "amostra_qualitativa.py", "bleu_oficial.py"]


def conferir_congelamento():
    """Compara o hash de cada arquivo de análise com o registrado em CONGELADO.sha256."""
    reg = os.path.join(AQUI, "CONGELADO.sha256")
    if not os.path.exists(reg):
        return {"situacao": "CONGELADO.sha256 ausente", "iguais": False}
    esperado = {}
    for linha in open(reg, encoding="utf-8"):
        if linha.strip() and not linha.startswith("#"):
            h, nome = linha.split()
            esperado[nome] = h
    difere = []
    for nome in ARQUIVOS_CONGELADOS:
        h = hashlib.sha256(open(os.path.join(AQUI, nome), "rb").read()).hexdigest()
        if esperado.get(nome) != h:
            difere.append(nome)
    return {"situacao": "idêntico ao congelado" if not difere else f"DIFERE do congelado: {difere}",
            "iguais": not difere}


# ----------------------------------------------------------------------------- carga
def carregar(pasta, tarefa, sementes):
    dados = {}
    for s in sementes:
        r5, r6 = nome_execucao("e5", tarefa, s), nome_execucao("e6", tarefa, s)
        d = {"pred5": carregar_predicoes(pasta, r5), "pred6": carregar_predicoes(pasta, r6)}
        for fmt, r in (("5", r5), ("6", r6)):
            for split in ("valid", "test"):
                d[f"nb{fmt}_{split}"] = carregar_nbest(pasta, r, split)
                d[f"sc{fmt}_{split}"] = carregar_notas(pasta, r, split)
        dados[s] = d
    # alinhamento: todas as execuções têm de ver os mesmos exemplos, na mesma ordem
    ref0 = dados[sementes[0]]
    srcs = [r["src"] for r in ref0["pred5"]]
    refs = [r["ref"] for r in ref0["pred5"]]
    for s, d in dados.items():
        for k in ("pred5", "pred6"):
            assert [norm(r["src"]) for r in d[k]] == [norm(x) for x in srcs], f"{k} s{s}: teste desalinhado"
            assert [norm(r["ref"]) for r in d[k]] == [norm(x) for x in refs], f"{k} s{s}: referências desalinhadas"
        for k in ("nb5_test", "nb6_test"):
            assert [norm(r["src"]) for r in d[k]] == [norm(x) for x in srcs], f"{k} s{s}: n-best de teste desalinhado"
        for k in ("nb5_valid", "nb6_valid"):
            assert [norm(r["src"]) for r in d[k]] == [norm(r["src"]) for r in ref0["nb5_valid"]], \
                f"{k} s{s}: n-best de validação desalinhado"
        for k in ("sc5_test", "sc6_test"):
            assert len(d[k]) == len(srcs), f"{k} s{s}: notas de teste com tamanho errado"
    refs_val = [r["ref"] for r in ref0["nb5_valid"]]
    return dados, srcs, refs, refs_val


# ----------------------------------------------------------------------------- sistemas
def construir_sistemas(dados, sementes, refs_val, tarefa):
    """Predições de teste de cada sistema, por semente, mais o registro das escolhas feitas na validação."""
    sist, escolhas, oraculos = {}, {}, {}
    proxima = {s: sementes[(k + 1) % len(sementes)] for k, s in enumerate(sementes)}
    for s in sementes:
        d = dados[s]
        sist[("E5", s)] = [r["pred"] for r in d["pred5"]]
        sist[("E6", s)] = [r["pred"] for r in d["pred6"]]
        p, c = reranquear([d["nb5_test"], d["nb6_test"]], [d["sc5_test"], d["sc6_test"]])
        sist[("Rerank", s)] = p
        oraculos[s] = c
    if tarefa != "small":
        return sist, escolhas, oraculos
    for s in sementes:
        d, d1 = dados[s], dados[proxima[s]]
        # H4: pares do mesmo formato; o melhor dos dois é escolhido pela EM na validação (desvio 5)
        em_val, pred_test = {}, {}
        for fmt in ("5", "6"):
            pv, _ = reranquear([d[f"nb{fmt}_valid"], d1[f"nb{fmt}_valid"]], [d[f"sc{fmt}_valid"], d1[f"sc{fmt}_valid"]])
            em_val[fmt] = 100.0 * float(acertos(pv, refs_val).mean())
            pred_test[fmt], _ = reranquear([d[f"nb{fmt}_test"], d1[f"nb{fmt}_test"]],
                                           [d[f"sc{fmt}_test"], d1[f"sc{fmt}_test"]])
        fmt = "5" if em_val["5"] >= em_val["6"] else "6"          # empate -> formato de edição
        sist[("MesmoFormato", s)] = pred_test[fmt]
        escolhas[f"H4_s{s}"] = {"par_escolhido": f"E{fmt}_s{s} + E{fmt}_s{proxima[s]}",
                                "em_validacao": {f"E5_s{s}+E5_s{proxima[s]}": em_val["5"],
                                                 f"E6_s{s}+E6_s{proxima[s]}": em_val["6"]}}
        # H5: reranqueador treinado na validação desta semente, aplicado ao teste uma vez
        Xv, yv, gv, _ = h5.montar(d["nb5_valid"], d["nb6_valid"], d["sc5_valid"], d["sc6_valid"], refs_val)
        modelo, info = h5.ajustar(Xv, yv, gv, len(refs_val))
        Xt, _, gt, ct = h5.montar(d["nb5_test"], d["nb6_test"], d["sc5_test"], d["sc6_test"])
        sist[("Treinado", s)] = h5.prever(modelo, Xt, gt, ct)
        escolhas[f"H5_s{s}"] = info
    return sist, escolhas, oraculos


def hipoteses(tarefa):
    """(nome, sistema A, sistema B ou constante, descrição). A hipótese é 'A > B'."""
    sufixo = "" if tarefa == "small" else "m"
    hs = [(f"H1{sufixo}", "E5", "E6", "plano de edição > controle, mesmo orçamento"),
          (f"H2{sufixo}", "Rerank", "E5", "reranqueamento > melhor modelo único (E5)"),
          (f"H3{sufixo}", "Rerank", ARTIGO[tarefa], f"reranqueamento > artigo ({str(ARTIGO[tarefa]).replace('.', ',')}%)")]
    if tarefa == "small":
        hs += [("H4", "Rerank", "MesmoFormato", "complementaridade dos formatos > mesmo nº de modelos do mesmo formato"),
               ("H5", "Treinado", "Rerank", "reranqueador treinado > soma das notas")]
    return hs


def matriz(sist, nome, sementes, refs, mascara=None):
    M = np.stack([acertos(sist[(nome, s)], refs) for s in sementes])
    return M if mascara is None else M[:, mascara]


def testar(sist, sementes, refs, tarefa, mascara=None, reps=est.N_REAMOSTRAGENS):
    res = {}
    for nome, a, b, desc in hipoteses(tarefa):
        A = matriz(sist, a, sementes, refs, mascara)
        if isinstance(b, float):
            r = est.bootstrap_contra_constante(A, b, reps)
            r["regra_sinal"] = None
        else:
            B = matriz(sist, b, sementes, refs, mascara)
            r = est.bootstrap_diferenca(A, B, reps)
            r["regra_sinal"] = est.regra_do_sinal(r["por_semente"])
            r["mcnemar_por_semente"] = {str(s): est.mcnemar_exato(A[k], B[k]) for k, s in enumerate(sementes)}
        r.update({"A": a, "B": b, "descricao": desc})
        res[nome] = r
    adj = est.holm({k: v["p"] for k, v in res.items()})
    for k, v in res.items():
        v["p_holm"] = adj[k]
        v["suportada"] = bool(adj[k] < 0.05 and (v["regra_sinal"] is None or v["regra_sinal"]["ok"]))
    return res


# ----------------------------------------------------------------------------- relatório
def f2(x):
    return f"{x:.2f}".replace(".", ",")


def fpm(p):
    return f"{p:.4f}".replace(".", ",") if p >= 1e-4 else f"{p:.1e}".replace(".", ",")


def fp(p, reps):
    return f"< {1 / reps:.0e}".replace(".", ",") if p == 0 else f"{p:.4f}".replace(".", ",")


def escrever_relatorio(caminho, tarefa, sementes, tab, res, res_dedup, escolhas, extra, congel, n_teste, n_dedup):
    L = [f"# Análise confirmatória — {tarefa} ({n_teste} exemplos de teste, sementes {', '.join(map(str, sementes))})",
         "", f"Código de análise: **{congel['situacao']}**.", ""]
    if len(sementes) == 2:
        L += ["**Só 2 sementes: regra do sinal exige as 2 (regra 5 da seção 9, declarar como desvio).**", ""]
    L += ["## Hipóteses (família com Holm, α = 0,05)", "",
          "| | Hipótese | Diferença média (p.p.) | Por semente | IC 95% | p | p (Holm) | Sinal | Decisão |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        dif = f2(v["diferenca"])
        porsem = " / ".join(f2(x) for x in v["por_semente"])
        if v["regra_sinal"] is not None:
            sinal = f"{v['regra_sinal']['positivas']}/{v['regra_sinal']['de']}"
        else:
            sinal = "—"
            porsem += f" (EM média {f2(v['em_media'])}, IC {f2(v['ic95_em'][0])} a {f2(v['ic95_em'][1])})"
        dec = "**suportada**" if v["suportada"] else "não suportada"
        L.append(f"| {k} | {v['descricao']} | {dif} | {porsem} | {f2(v['ic95'][0])} a {f2(v['ic95'][1])} | "
                 f"{fp(v['p'], v['reamostragens'])} | {fp(v['p_holm'], v['reamostragens'])} | {sinal} | {dec} |")
    nrep = f"{next(iter(res.values()))['reamostragens']:,}".replace(",", ".")
    L += ["", f"p: fração das {nrep} reamostragens *bootstrap* pareadas com diferença ≤ 0 (H3: EM média ≤ artigo). "
          "Sinal: sementes com diferença positiva / total.", "", "### McNemar exato por semente (complementar)", "",
          "| Hipótese | Semente | A acerta, B erra | B acerta, A erra | p |", "|---|---|---|---|---|"]
    for k, v in res.items():
        for s, m in v.get("mcnemar_por_semente", {}).items():
            L.append(f"| {k} | {s} | {m['a_acerta_b_erra']} | {m['b_acerta_a_erra']} | {fpm(m['p'])} |")
    L += ["", "## Métricas por sistema (média ± desvio-padrão entre sementes)", "",
          "| Sistema | EM | IC 95% (EM média) | BLEU-4 | Inalteradas (%) | Razão de comprimento | Por semente (EM) |",
          "|---|---|---|---|---|---|---|"]
    for nome, t in tab.items():
        L.append(f"| {nome} | {f2(t['EM_media'])} ± {f2(t['EM_dp'])} | {f2(t['EM_ic95'][0])} a {f2(t['EM_ic95'][1])} | "
                 f"{f2(t['BLEU_media'])} ± {f2(t['BLEU_dp'])} | {f2(t['inalteradas_media'])} | "
                 f"{t['razao_comp_media']:.3f}".replace(".", ",") + f" | {' / '.join(f2(x) for x in t['EM_por_semente'])} |")
    L += ["", f"Artigo (CodeT5-base): {f2(ARTIGO[tarefa])}% de EM.", ""]
    if escolhas:
        L += ["## Escolhas feitas na validação", ""]
        for k, v in escolhas.items():
            if k.startswith("H4"):
                L.append(f"- {k}: {v['par_escolhido']} (EM na validação: "
                         + "; ".join(f"{a} = {f2(b)}" for a, b in v["em_validacao"].items()) + ")")
            else:
                L.append(f"- {k}: C = {v['C']} (EM na validação cruzada: "
                         + "; ".join(f"C={c}: {f2(e)}" for c, e in v["em_cv"].items()) + ")")
        L.append("")
    L += ["## Complementar e exploratório (fora da família confirmatória)", ""]
    for k, v in extra.items():
        L.append(f"- {k}: {v}")
    if res_dedup is not None:
        L += ["", f"## Robustez: teste sem entradas duplicadas do treino ({n_dedup} de {n_teste} exemplos)", "",
              "| | Diferença média (p.p.) | IC 95% | p |", "|---|---|---|---|"]
        for k, v in res_dedup.items():
            L.append(f"| {k} | {f2(v['diferenca'])} | {f2(v['ic95'][0])} a {f2(v['ic95'][1])} | "
                     f"{fp(v['p'], v['reamostragens'])} |")
        L += ["", "A decisão das hipóteses usa o teste completo (análise primária); esta tabela é só robustez."]
    open(caminho, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefa", choices=["small", "medium"], required=True)
    ap.add_argument("--pasta", required=True, help="pasta com predictions_*, nbest_* e scores_* da tarefa")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sementes", type=int, nargs="+", default=SEMENTES)
    ap.add_argument("--duplicatas", default="", help="JSON do vazamento.py (robustez sem duplicados)")
    ap.add_argument("--reamostragens", type=int, default=est.N_REAMOSTRAGENS, help="só para testes; o protocolo usa 10.000")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.saida, "predicoes"), exist_ok=True)
    congel = conferir_congelamento()
    print("código de análise:", congel["situacao"])
    if args.reamostragens != est.N_REAMOSTRAGENS:
        print(f"ATENÇÃO: {args.reamostragens} reamostragens (o protocolo fixa {est.N_REAMOSTRAGENS})")

    dados, srcs, refs, refs_val = carregar(args.pasta, args.tarefa, args.sementes)
    print(f"{len(refs)} exemplos de teste, {len(refs_val)} de validação, sementes {args.sementes}")
    sist, escolhas, cands_rr = construir_sistemas(dados, args.sementes, refs_val, args.tarefa)

    # exploratório: juízes de todas as sementes (6 modelos) com os candidatos de todos
    todos_nb = [dados[s][f"nb{f}_test"] for s in args.sementes for f in ("5", "6")]
    todos_sc = [dados[s][f"sc{f}_test"] for s in args.sementes for f in ("5", "6")]
    p_multi, c_multi = reranquear(todos_nb, todos_sc)

    # tabela por sistema
    tab, linhas_csv = {}, []
    for nome in dict.fromkeys(n for n, _ in sist):
        ms = [metricas(sist[(nome, s)], refs, srcs) for s in args.sementes]
        em = [m["EM"] for m in ms]
        M = matriz(sist, nome, args.sementes, refs)
        tab[nome] = {"EM_por_semente": em, "EM_media": float(np.mean(em)), "EM_dp": float(np.std(em, ddof=1)),
                     "EM_ic95": est.bootstrap_ic_em(M, args.reamostragens),
                     "BLEU_media": float(np.mean([m["BLEU"] for m in ms])),
                     "BLEU_dp": float(np.std([m["BLEU"] for m in ms], ddof=1)),
                     "inalteradas_media": float(np.mean([m["inalteradas"] for m in ms])),
                     "razao_comp_media": float(np.mean([m["razao_comp"] for m in ms]))}
        for s, m in zip(args.sementes, ms):
            linhas_csv.append({"sistema": nome, "semente": s, **{k: round(v, 4) for k, v in m.items()}})
            escrever_jsonl(os.path.join(args.saida, "predicoes", f"{nome}_s{s}.jsonl"),
                           [{"i": i, "src": a, "ref": b, "pred": c} for i, (a, b, c) in
                            enumerate(zip(srcs, refs, sist[(nome, s)]))])
    escrever_jsonl(os.path.join(args.saida, "predicoes", "JuizesTodasSementes.jsonl"),
                   [{"i": i, "src": a, "ref": b, "pred": c} for i, (a, b, c) in enumerate(zip(srcs, refs, p_multi))])

    res = testar(sist, args.sementes, refs, args.tarefa, reps=args.reamostragens)

    extra = {}
    A, B = matriz(sist, "Rerank", args.sementes, refs), matriz(sist, "E6", args.sementes, refs)
    r = est.bootstrap_diferenca(A, B, args.reamostragens)
    extra["Rerank × E6 (complementar)"] = (f"diferença {f2(r['diferenca'])} p.p., IC {f2(r['ic95'][0])} a "
                                          f"{f2(r['ic95'][1])}, p = {fp(r['p'], r['reamostragens'])}")
    extra["Oráculo do Rerank (referência entre os candidatos), por semente"] = " / ".join(
        f2(oraculo(cands_rr[s], refs)) for s in args.sementes)
    em_multi = 100.0 * float(acertos(p_multi, refs).mean())
    extra["Exploratório: juízes de todas as sementes (6 modelos), EM"] = (
        f"{f2(em_multi)} (IC {' a '.join(f2(x) for x in est.bootstrap_ic_em(acertos(p_multi, refs), args.reamostragens))}; "
        f"oráculo {f2(oraculo(c_multi, refs))})")

    res_dedup, n_dedup = None, None
    if args.duplicatas:
        dup = json.load(open(args.duplicatas))
        assert dup["n_teste"] == len(refs), "arquivo de duplicatas é de outro conjunto de teste"
        from vazamento import hash_entradas
        assert dup["hash_teste"] == hash_entradas(srcs), "arquivo de duplicatas: entradas do teste não batem"
        mascara = np.ones(len(refs), dtype=bool)
        mascara[dup["duplicata_entrada"]] = False
        n_dedup = int(mascara.sum())
        res_dedup = testar(sist, args.sementes, refs, args.tarefa, mascara, args.reamostragens)
        for nome in tab:
            tab[nome]["EM_sem_duplicatas_media"] = float(matriz(sist, nome, args.sementes, refs, mascara).mean() * 100)

    escrever_relatorio(os.path.join(args.saida, "relatorio.md"), args.tarefa, args.sementes, tab, res, res_dedup,
                       escolhas, extra, congel, len(refs), n_dedup)
    import csv
    with open(os.path.join(args.saida, "metricas_por_semente.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0]))
        w.writeheader()
        w.writerows(linhas_csv)
    import sklearn
    json.dump({"tarefa": args.tarefa, "sementes": args.sementes, "congelamento": congel,
               "hipoteses": res, "robustez_sem_duplicatas": res_dedup, "sistemas": tab, "escolhas_validacao": escolhas,
               "complementar_exploratorio": extra,
               "ambiente": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
               "comando": " ".join(sys.argv)},
              open(os.path.join(args.saida, "resultados.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(open(os.path.join(args.saida, "relatorio.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
