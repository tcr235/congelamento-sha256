"""Reranqueamento pela Eq. 2: os candidatos de um conjunto de modelos são unidos e vence o de maior soma das
log-probabilidades TOTAIS dadas pelos juízes. Empate: o primeiro na ordem da união (modelos na ordem dada, e cada
lista na ordem do beam), o que torna o resultado determinístico."""


def uniao(listas_nbest, i):
    vistos, out = set(), []
    for nb in listas_nbest:
        for c in nb[i]["cands"]:
            if c not in vistos:
                vistos.add(c)
                out.append(c)
    return out


def reranquear(listas_nbest, notas_juizes):
    """listas_nbest: nbest de cada modelo que fornece candidatos (lista de listas de registros).
    notas_juizes: notas (carregar_notas) de cada juiz. Devolve (predições, candidatos por exemplo)."""
    n = len(listas_nbest[0])
    assert all(len(nb) == n for nb in listas_nbest) and all(len(nj) == n for nj in notas_juizes)
    preds, cands_por_ex = [], []
    for i in range(n):
        cands = uniao(listas_nbest, i)
        melhor, melhor_nota = None, None
        for c in cands:
            try:
                nota = sum(nj[i][c][0] for nj in notas_juizes)
            except KeyError:
                raise SystemExit(f"candidato sem nota de algum juiz no exemplo {i}: os scores não cobrem todos os "
                                 f"n-best (rode os jobs de score depois de todos os treinos)")
            if melhor_nota is None or nota > melhor_nota:
                melhor, melhor_nota = c, nota
        preds.append(melhor if melhor is not None else "")
        cands_por_ex.append(cands)
    return preds, cands_por_ex


def oraculo(cands_por_ex, refs):
    """% de exemplos em que a referência está entre os candidatos."""
    return 100.0 * sum(" ".join(r.split()) in set(c) for c, r in zip(cands_por_ex, refs)) / max(1, len(refs))
