# Análise confirmatória — medium (6545 exemplos de teste, sementes 42, 7, 2026)

Código de análise: **idêntico ao congelado**.

## Hipóteses (família com Holm, α = 0,05)

| | Hipótese | Diferença média (p.p.) | Por semente | IC 95% | p | p (Holm) | Sinal | Decisão |
|---|---|---|---|---|---|---|---|---|
| H1m | plano de edição > controle, mesmo orçamento | 0,65 | 0,89 / 0,92 / 0,14 | 0,04 a 1,25 | 0,0191 | 0,0191 | 3/3 | **suportada** |
| H2m | reranqueamento > melhor modelo único (E5) | 3,64 | 3,30 / 3,83 / 3,77 | 3,10 a 4,18 | < 1e-04 | < 1e-04 | 3/3 | **suportada** |
| H3m | reranqueamento > artigo (13,96%) | 3,83 | 17,40 / 18,23 / 17,75 (EM média 17,79, IC 16,96 a 18,64) | 3,00 a 4,68 | < 1e-04 | < 1e-04 | — | **suportada** |

p: fração das 10.000 reamostragens *bootstrap* pareadas com diferença ≤ 0 (H3: EM média ≤ artigo). Sinal: sementes com diferença positiva / total.

### McNemar exato por semente (complementar)

| Hipótese | Semente | A acerta, B erra | B acerta, A erra | p |
|---|---|---|---|---|
| H1m | 42 | 424 | 366 | 0,0425 |
| H1m | 7 | 420 | 360 | 0,0346 |
| H1m | 2026 | 457 | 448 | 0,7903 |
| H2m | 42 | 425 | 209 | 6,5e-18 |
| H2m | 7 | 401 | 150 | 2,1e-27 |
| H2m | 2026 | 525 | 278 | 2,1e-18 |

## Métricas por sistema (média ± desvio-padrão entre sementes)

| Sistema | EM | IC 95% (EM média) | BLEU-4 | Inalteradas (%) | Razão de comprimento | Por semente (EM) |
|---|---|---|---|---|---|---|
| E5 | 14,16 ± 0,21 | 13,45 a 14,88 | 86,75 ± 0,84 | 0,95 | 0,963 | 14,10 / 14,39 / 13,98 |
| E6 | 13,51 ± 0,31 | 12,80 a 14,24 | 88,36 ± 0,41 | 15,19 | 0,982 | 13,22 / 13,48 / 13,84 |
| Rerank | 17,79 ± 0,41 | 16,96 a 18,64 | 88,18 ± 0,17 | 0,00 | 0,976 | 17,40 / 18,23 / 17,75 |

Artigo (CodeT5-base): 13,96% de EM.

## Complementar e exploratório (fora da família confirmatória)

- Rerank × E6 (complementar): diferença 4,28 p.p., IC 3,81 a 4,76, p = < 1e-04
- Oráculo do Rerank (referência entre os candidatos), por semente: 36,96 / 36,41 / 38,59
- Exploratório: juízes de todas as sementes (6 modelos), EM: 19,69 (IC 18,75 a 20,67; oráculo 46,98)

## Robustez: teste sem entradas duplicadas do treino (6545 de 6545 exemplos)

| | Diferença média (p.p.) | IC 95% | p |
|---|---|---|---|
| H1m | 0,65 | 0,04 a 1,25 | 0,0191 |
| H2m | 3,64 | 3,10 a 4,18 | < 1e-04 |
| H3m | 3,83 | 3,00 a 4,68 | < 1e-04 |

A decisão das hipóteses usa o teste completo (análise primária); esta tabela é só robustez.
