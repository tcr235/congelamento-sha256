# Análise da etapa final (protocolo pré-registrado de 23/11/2026)

Implementa as seções 4, 5, 6 e 8 do protocolo. O código foi **congelado antes de existir qualquer resultado
confirmatório** (`CONGELADO.sha256`); o `confirmatorio.py` confere os hashes e escreve no topo do relatório se o
código é idêntico ao congelado. Qualquer mudança posterior entra na seção 10 (Desvios).

| Arquivo | O que faz | Seção do protocolo |
|---|---|---|
| `confirmatorio.py` | Reranqueamento (Eq. 2), H1–H5 (*small*) ou H1m–H3m (*medium*), Holm, regra do sinal, McNemar, métricas por semente, exploratórios | 4, 5, 6.3, 7 |
| `h5_reranqueador.py` | Reranqueador treinado: 15 variáveis, regressão logística L2, C por validação cruzada agrupada | 4 (H5), desvio 6 |
| `reranqueamento.py` | União dos candidatos e soma das log-probabilidades totais; empate → primeiro da união | 3, 4 |
| `estatistica.py` | *Bootstrap* pareado com várias sementes (10.000), Holm, McNemar exato, regra do sinal | 4 |
| `vazamento.py` | Duplicados treino→teste (entrada; entrada+saída) | 6.1 |
| `robustez.py` | Avaliador oficial do CodeT5 e EM por tipo de correção com IC | 6.2, 6.4 |
| `amostra_qualitativa.py` | Amostra cega de 60 exemplos, chave escondida, revelação só com tudo anotado | 8 |
| `figuras.py` | Figuras do artigo a partir das saídas (fora do congelamento: não entra em nenhuma decisão) | — |
| `bleu_oficial.py` | `evaluator/bleu.py` do repositório do CodeT5, sem alterações (Apache 2.0) | 6.2 |
| `testes/` | Dados falsos no formato real e teste ponta a ponta | — |

## Ordem de uso

Tudo roda na CPU, no ambiente do cluster (numpy, scipy, scikit-learn) ou no notebook.
```
cd ~/codet5_refine/analise
bash testes/teste_pipeline.sh                      # 1 min; deve terminar em TESTES OK
# já pode rodar (não depende dos treinos; precisa do cache do HF -> ambiente do cluster, modo offline):
python vazamento.py --tarefa small  --saida vazamento_small.json
python vazamento.py --tarefa medium --saida vazamento_medium.json
# depois que treinos E scores de uma tarefa terminarem:
python confirmatorio.py --tarefa small --pasta ../results/refine-small --saida saida_small --duplicatas vazamento_small.json
python robustez.py --saida saida_small
python amostra_qualitativa.py preparar --saida saida_small     # anotar saida_small/qualitativa/anotacao.csv
python amostra_qualitativa.py revelar  --saida saida_small     # só depois de anotar tudo
```
Depois de tudo: `python figuras.py` (padrões: `saida_small`, `saida_medium`, `../results/...`) gera os PDFs em `figuras/`.
(Para o *medium*, troque `small` por `medium`; a família tem só H1m–H3m e não há amostra qualitativa.)

## Decisões de implementação (fixadas antes dos dados)

- **EM:** igualdade token a token (`split()`), como no treino; o avaliador oficial (strip) é conferido em `robustez.py`.
- **p do *bootstrap*:** fração das 10.000 reamostragens com diferença ≤ 0, como registrado. O relatório também guarda
  a variante (k+1)/(B+1), só informativa. Reamostragens com `numpy.random.default_rng(0)`, as mesmas para todas as
  hipóteses.
- **Holm** sobre os p brutos da família; suportada = p ajustado < 0,05 **e** regra do sinal (exceto H3).
- **H2** compara com E5ₛ, como registrado; Rerank × E6ₛ aparece como complementar.
- **H4:** o par do mesmo formato é escolhido pela EM na validação (desvio 5); ₛ₊₁ é a próxima semente, em ciclo.
- **H5:** variáveis e procedimento no cabeçalho de `h5_reranqueador.py`; partes da validação cruzada sorteadas com
  `default_rng(0)`; empate de EM → menor C.
- **Sem duplicados:** exclui os exemplos cuja **entrada** aparece no treino (critério mais amplo).
- **Embaralhamento da anotação cega:** `random.Random(0)` independente do sorteio dos exemplos.

## Limitação conhecida (reportar)

O *bootstrap* mede a incerteza da amostra de **exemplos de teste**, com os modelos fixos. A variação entre **treinos**
(sementes) entra só pela regra do sinal e pelo desvio-padrão entre sementes; com 3 sementes, isso é pouco para
estimar essa variação. Em simulação, o teste tem cerca de 58% de poder para um efeito real de +1,0 ponto no pior
caso de Holm (p < 0,01), e a taxa de falsos positivos sob a nula ficou em 6,7% ± 1,4% (300 simulações, α = 5%).
