"""Testes da seção 4 do protocolo: bootstrap pareado com várias sementes, Holm, McNemar exato e regra do sinal."""
import math

import numpy as np

N_REAMOSTRAGENS = 10_000
SEMENTE_BOOTSTRAP = 0


def _indices(n, reps, seed, bloco=500):
    """Mesmas reamostragens para todas as hipóteses (mesma semente): números aleatórios comuns, reprodutíveis."""
    rng = np.random.default_rng(seed)
    feito = 0
    while feito < reps:
        k = min(bloco, reps - feito)
        yield rng.integers(0, n, size=(k, n))
        feito += k


def bootstrap_diferenca(A, B, reps=N_REAMOSTRAGENS, seed=SEMENTE_BOOTSTRAP):
    """A, B: matrizes 0/1 (sementes x exemplos) de acerto dos sistemas A e B no MESMO conjunto de exemplos.
    Em cada reamostragem, a mesma amostra de exemplos vale para todas as sementes e a estatística é a média, sobre as
    sementes, da diferença de EM (A - B), em pontos percentuais. p unilateral = fração das reamostragens com
    diferença <= 0 (regra do protocolo, seção 4)."""
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    assert A.shape == B.shape and A.ndim == 2
    D = (A - B).mean(axis=0) * 100.0          # por exemplo, média sobre as sementes
    dist = np.concatenate([D[idx].mean(axis=1) for idx in _indices(D.size, reps, seed)])
    return {"diferenca": float(D.mean()),
            "por_semente": [float(x) for x in ((A - B).mean(axis=1) * 100.0)],
            "ic95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
            "p": float((dist <= 0).mean()),
            "p_mais1": float(((dist <= 0).sum() + 1) / (reps + 1)),   # variante conservadora, só informativa
            "reamostragens": reps}


def bootstrap_contra_constante(A, constante, reps=N_REAMOSTRAGENS, seed=SEMENTE_BOOTSTRAP):
    """H3: EM média nas sementes contra uma constante (o valor do artigo). p = fração das reamostragens <= constante."""
    A = np.asarray(A, dtype=np.float64)
    M = A.mean(axis=0) * 100.0
    dist = np.concatenate([M[idx].mean(axis=1) for idx in _indices(M.size, reps, seed)])
    return {"em_media": float(M.mean()), "constante": constante, "diferenca": float(M.mean() - constante),
            "por_semente": [float(x) for x in A.mean(axis=1) * 100.0],
            "ic95_em": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
            "ic95": [float(np.percentile(dist, 2.5)) - constante, float(np.percentile(dist, 97.5)) - constante],
            "p": float((dist <= constante).mean()),
            "p_mais1": float(((dist <= constante).sum() + 1) / (reps + 1)),
            "reamostragens": reps}


def bootstrap_ic_em(a, reps=N_REAMOSTRAGENS, seed=SEMENTE_BOOTSTRAP):
    """IC 95% da EM de um vetor 0/1 (ou da média sobre sementes, se matriz)."""
    a = np.asarray(a, dtype=np.float64)
    m = (a.mean(axis=0) if a.ndim == 2 else a) * 100.0
    if m.size == 0:
        return [float("nan"), float("nan")]
    dist = np.concatenate([m[idx].mean(axis=1) for idx in _indices(m.size, reps, seed)])
    return [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))]


def holm(pvals):
    """pvals: dict nome -> p. Devolve dict nome -> p ajustado por Holm (step-down)."""
    nomes = sorted(pvals, key=lambda k: pvals[k])
    m = len(nomes)
    ajust, maior = {}, 0.0
    for j, k in enumerate(nomes):
        maior = max(maior, min(1.0, (m - j) * pvals[k]))
        ajust[k] = maior
    return ajust


def mcnemar_exato(a, b):
    """Teste exato de McNemar (bilateral) entre dois vetores 0/1 de acerto pareados."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        return {"a_acerta_b_erra": 0, "b_acerta_a_erra": 0, "p": 1.0}
    k = min(n10, n01)
    cauda = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n   # divisão exata entre inteiros grandes
    return {"a_acerta_b_erra": n10, "b_acerta_a_erra": n01, "p": min(1.0, 2.0 * cauda)}


def regra_do_sinal(por_semente):
    """Mesmo sinal (positivo, na direção da hipótese) em pelo menos 2 das 3 sementes; com 2 sementes, nas 2
    (regra 5 da seção 9)."""
    s = len(por_semente)
    if s < 2:
        raise ValueError("a análise confirmatória precisa de pelo menos 2 sementes")
    exigidas = 2
    positivas = sum(1 for x in por_semente if x > 0)
    return {"positivas": positivas, "exigidas": exigidas, "de": s, "ok": positivas >= exigidas}
