# Análise confirmatória — small (5835 exemplos de teste, sementes 42, 7, 2026)

Código de análise: **idêntico ao congelado**.

## Hipóteses (família com Holm, α = 0,05)

| | Hipótese | Diferença média (p.p.) | Por semente | IC 95% | p | p (Holm) | Sinal | Decisão |
|---|---|---|---|---|---|---|---|---|
| H1 | plano de edição > controle, mesmo orçamento | 1,59 | 2,59 / 1,44 / 0,75 | 0,89 a 2,30 | < 1e-04 | < 1e-04 | 3/3 | **suportada** |
| H2 | reranqueamento > melhor modelo único (E5) | 2,22 | 1,39 / 2,93 / 2,35 | 1,66 a 2,78 | < 1e-04 | < 1e-04 | 3/3 | **suportada** |
| H3 | reranqueamento > artigo (21,61%) | 3,26 | 24,64 / 25,19 / 24,76 (EM média 24,87, IC 23,90 a 25,86) | 2,29 a 4,25 | < 1e-04 | < 1e-04 | — | **suportada** |
| H4 | complementaridade dos formatos > mesmo nº de modelos do mesmo formato | 0,39 | -0,05 / 0,69 / 0,55 | -0,17 a 0,98 | 0,0882 | 0,1764 | 2/3 | não suportada |
| H5 | reranqueador treinado > soma das notas | 0,23 | 0,14 / 0,21 / 0,36 | -0,21 a 0,69 | 0,1573 | 0,1764 | 3/3 | não suportada |

p: fração das 10.000 reamostragens *bootstrap* pareadas com diferença ≤ 0 (H3: EM média ≤ artigo). Sinal: sementes com diferença positiva / total.

### McNemar exato por semente (complementar)

| Hipótese | Semente | A acerta, B erra | B acerta, A erra | p |
|---|---|---|---|---|
| H1 | 42 | 542 | 391 | 8,6e-07 |
| H1 | 7 | 502 | 418 | 0,0062 |
| H1 | 2026 | 559 | 515 | 0,1895 |
| H2 | 42 | 316 | 235 | 0,0006 |
| H2 | 7 | 357 | 186 | 1,9e-13 |
| H2 | 2026 | 504 | 367 | 3,9e-06 |
| H4 | 42 | 300 | 303 | 0,9351 |
| H4 | 7 | 292 | 252 | 0,0944 |
| H4 | 2026 | 412 | 380 | 0,2707 |
| H5 | 42 | 195 | 187 | 0,7203 |
| H5 | 7 | 211 | 199 | 0,5870 |
| H5 | 2026 | 240 | 219 | 0,3506 |

## Métricas por sistema (média ± desvio-padrão entre sementes)

| Sistema | EM | IC 95% (EM média) | BLEU-4 | Inalteradas (%) | Razão de comprimento | Por semente (EM) |
|---|---|---|---|---|---|---|
| E5 | 22,64 ± 0,53 | 21,73 a 23,58 | 72,84 ± 1,11 | 0,29 | 0,907 | 23,26 / 22,26 / 22,42 |
| E6 | 21,05 ± 0,53 | 20,18 a 21,96 | 74,55 ± 1,57 | 3,52 | 0,935 | 20,67 / 20,82 / 21,66 |
| Rerank | 24,87 ± 0,29 | 23,90 a 25,86 | 76,87 ± 1,13 | 0,00 | 0,961 | 24,64 / 25,19 / 24,76 |
| MesmoFormato | 24,47 ± 0,24 | 23,44 a 25,51 | 72,39 ± 0,77 | 0,00 | 0,888 | 24,70 / 24,51 / 24,22 |
| Treinado | 25,10 ± 0,31 | 24,09 a 26,12 | 72,39 ± 0,56 | 0,00 | 0,884 | 24,78 / 25,40 / 25,12 |

Artigo (CodeT5-base): 21,61% de EM.

## Escolhas feitas na validação

- H4_s42: E5_s42 + E5_s7 (EM na validação: E5_s42+E5_s7 = 24,65; E6_s42+E6_s7 = 19,70)
- H5_s42: C = 10.0 (EM na validação cruzada: C=0.01: 23,10; C=0.1: 23,45; C=1.0: 23,50; C=10.0: 23,55)
- H4_s7: E5_s7 + E5_s2026 (EM na validação: E5_s7+E5_s2026 = 25,00; E6_s7+E6_s2026 = 18,85)
- H5_s7: C = 10.0 (EM na validação cruzada: C=0.01: 25,70; C=0.1: 26,05; C=1.0: 26,25; C=10.0: 26,30)
- H4_s2026: E5_s2026 + E5_s42 (EM na validação: E5_s2026+E5_s42 = 23,65; E6_s2026+E6_s42 = 19,90)
- H5_s2026: C = 0.1 (EM na validação cruzada: C=0.01: 23,55; C=0.1: 24,50; C=1.0: 24,35; C=10.0: 24,35)

## Complementar e exploratório (fora da família confirmatória)

- Rerank × E6 (complementar): diferença 3,82 p.p., IC 3,22 a 4,43, p = < 1e-04
- Oráculo do Rerank (referência entre os candidatos), por semente: 56,83 / 55,60 / 55,97
- Exploratório: juízes de todas as sementes (6 modelos), EM: 26,77 (IC 25,66 a 27,92; oráculo 65,35)

## Robustez: teste sem entradas duplicadas do treino (5835 de 5835 exemplos)

| | Diferença média (p.p.) | IC 95% | p |
|---|---|---|---|
| H1 | 1,59 | 0,89 a 2,30 | < 1e-04 |
| H2 | 2,22 | 1,66 a 2,78 | < 1e-04 |
| H3 | 3,26 | 2,29 a 4,25 | < 1e-04 |
| H4 | 0,39 | -0,17 a 0,98 | 0,0882 |
| H5 | 0,23 | -0,21 a 0,69 | 0,1573 |

A decisão das hipóteses usa o teste completo (análise primária); esta tabela é só robustez.
