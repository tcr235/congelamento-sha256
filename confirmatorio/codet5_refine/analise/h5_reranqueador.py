"""H5: reranqueador treinado (regressão logística com penalidade L2), exatamente como especificado na seção 4 do
protocolo e esclarecido no desvio 6.

Variáveis (15), calculadas para cada candidato da união dos n-best de E5ₛ e E6ₛ:
  1-4   log-probabilidade total e média por token de cada juiz (E5ₛ, E6ₛ)
  5-6   posição do candidato no beam de cada modelo (1..10; 11 se ausente)
  7     presença nas duas listas (0/1)
  8     tamanho do candidato / tamanho da entrada (em tokens)
  9     candidato idêntico à entrada (0/1)
  10-13 tipo de edição entrada -> candidato (remoção, substituição, inserção, mista; one-hot, "nenhuma" = 9)
  14    consistência plano/código: o plano gerado pelo E5ₛ é igual ao plano canônico (edit_plan) entre a entrada e
        o código gerado (0/1); 0 quando não há plano gerado
  15    sem plano gerado (o candidato não está no n-best do E5ₛ) (0/1)
Rótulo: candidato idêntico à referência. Variáveis padronizadas (média 0, desvio 1) dentro do pipeline.
Regularização C em {0,01; 0,1; 1; 10}, escolhida por validação cruzada em 5 partes agrupada por exemplo (as partes
são sorteadas com numpy default_rng(0)), maximizando a EM (em cada exemplo vence o candidato de maior
probabilidade; empate -> primeiro na ordem da união). Empate de EM entre valores de C -> o menor C (mais regular).
O modelo final é ajustado em toda a validação e aplicado ao teste uma vez por semente."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from comum import TIPOS, edit_kind, edit_plan, norm
from reranqueamento import uniao

VARIAVEIS = ["logp_total_E5", "logp_media_E5", "logp_total_E6", "logp_media_E6", "posicao_E5", "posicao_E6",
             "nas_duas_listas", "tamanho_relativo", "identico_entrada"] + \
            [f"tipo_{t}" for t in TIPOS] + ["consistencia_plano", "sem_plano_gerado"]
VALORES_C = [0.01, 0.1, 1.0, 10.0]
PARTES = 5


def plano_gerado(bruto):
    """Texto antes do último <code> na saída bruta do modelo com plano; None se não houver <code>."""
    if "<code>" not in bruto:
        return None
    return norm(bruto.rsplit("<code>", 1)[0])


def montar(nb5, nb6, sc5, sc6, refs=None):
    """Devolve X (candidatos x 15), y (ou None), id do exemplo de cada linha e a lista de candidatos por exemplo."""
    X, y, grupo, cands_por_ex = [], [], [], []
    for i in range(len(nb5)):
        src = nb5[i]["src"]
        assert norm(src) == norm(nb6[i]["src"]), f"E5 e E6 desalinhados no exemplo {i}"
        pos5 = {c: k + 1 for k, c in enumerate(nb5[i]["cands"])}
        pos6 = {c: k + 1 for k, c in enumerate(nb6[i]["cands"])}
        bruto5 = dict(zip(nb5[i]["cands"], nb5[i]["raw"]))
        cands = uniao([nb5, nb6], i)
        cands_por_ex.append(cands)
        ntok_src = max(1, len(src.split()))
        for c in cands:
            t5, m5 = sc5[i][c]
            t6, m6 = sc6[i][c]
            tipo = edit_kind(src, c)
            if c in bruto5:
                pg = plano_gerado(bruto5[c])
                consist, sem_plano = int(pg is not None and pg == norm(edit_plan(src, c))), 0
            else:
                consist, sem_plano = 0, 1
            X.append([t5, m5, t6, m6, pos5.get(c, 11), pos6.get(c, 11), int(c in pos5 and c in pos6),
                      len(c.split()) / ntok_src, int(c.split() == src.split())] +
                     [int(tipo == t) for t in TIPOS] + [consist, sem_plano])
            grupo.append(i)
            if refs is not None:
                y.append(int(c == norm(refs[i])))
    return (np.asarray(X, dtype=np.float64), (np.asarray(y) if refs is not None else None),
            np.asarray(grupo), cands_por_ex)


def _escolher(prob, grupo, n_ex):
    """Índice (linha) do candidato escolhido em cada exemplo: maior probabilidade, empate -> primeira linha."""
    escolha = np.full(n_ex, -1)
    melhor = np.full(n_ex, -np.inf)
    for linha, (g, p) in enumerate(zip(grupo, prob)):
        if p > melhor[g]:
            melhor[g], escolha[g] = p, linha
    return escolha


def _modelo(C):
    # penalidade L2: é o padrão do LogisticRegression em todas as versões do scikit-learn
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def _em_escolha(prob, y, grupo, exemplos):
    """EM nos exemplos dados (ids originais), escolhendo por exemplo o candidato de maior probabilidade."""
    pos = {e: k for k, e in enumerate(exemplos)}
    local = np.array([pos[g] for g in grupo])
    esc = _escolher(prob, local, len(exemplos))
    return 100.0 * float(np.mean([y[e] if e >= 0 else 0 for e in esc]))


def ajustar(X, y, grupo, n_ex):
    """Validação cruzada agrupada por exemplo para escolher C; depois ajuste em toda a validação."""
    rng = np.random.default_rng(0)
    parte = np.empty(n_ex, dtype=int)
    parte[rng.permutation(n_ex)] = np.arange(n_ex) % PARTES
    linha_parte = parte[grupo]
    cv = {}
    for C in VALORES_C:
        ems = []
        for k in range(PARTES):
            tr, te = linha_parte != k, linha_parte == k
            m = _modelo(C).fit(X[tr], y[tr])
            prob = m.predict_proba(X[te])[:, 1]
            exemplos = np.flatnonzero(parte == k)
            ems.append(_em_escolha(prob, y[te], grupo[te], exemplos))
        cv[C] = float(np.mean(ems))
    melhor_C = min(VALORES_C, key=lambda C: (-cv[C], C))
    final = _modelo(melhor_C).fit(X, y)
    coef = dict(zip(VARIAVEIS, final[-1].coef_[0].round(4).tolist()))
    return final, {"C": melhor_C, "em_cv": cv, "coeficientes_padronizados": coef}


def prever(modelo, X, grupo, cands_por_ex):
    prob = modelo.predict_proba(X)[:, 1]
    esc = _escolher(prob, grupo, len(cands_por_ex))
    # a linha escolhida pertence ao exemplo; recupera o texto do candidato
    inicio = np.searchsorted(grupo, np.arange(len(cands_por_ex)))
    return [cands_por_ex[g][esc[g] - inicio[g]] if esc[g] >= 0 else "" for g in range(len(cands_por_ex))]
