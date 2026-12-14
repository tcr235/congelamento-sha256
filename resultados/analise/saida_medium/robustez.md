# Robustez: avaliador oficial e EM por tipo de correção

## Avaliador oficial (CodeT5 evaluator/bleu.py; EM = pred.strip() == ref.strip())

| Predições | EM nossa | EM oficial | BLEU nosso | BLEU oficial | Igual na 2ª casa? |
|---|---|---|---|---|---|
| E5_s2026 | 13,98 | 13,98 | 86,71 | 86,71 | sim |
| E5_s42 | 14,10 | 14,10 | 85,93 | 85,93 | sim |
| E5_s7 | 14,39 | 14,39 | 87,60 | 87,60 | sim |
| E6_s2026 | 13,84 | 13,84 | 88,82 | 88,82 | sim |
| E6_s42 | 13,22 | 13,22 | 88,26 | 88,26 | sim |
| E6_s7 | 13,48 | 13,48 | 88,01 | 88,01 | sim |
| JuizesTodasSementes | 19,69 | 19,69 | 88,59 | 88,59 | sim |
| Rerank_s2026 | 17,75 | 17,75 | 88,33 | 88,33 | sim |
| Rerank_s42 | 17,40 | 17,40 | 88,21 | 88,21 | sim |
| Rerank_s7 | 18,23 | 18,23 | 88,00 | 88,00 | sim |

## EM por tipo de correção (média nas sementes; IC 95% por *bootstrap*)

| Sistema | Remoção (n=1930) | Substituição (n=1372) | Inserção (n=1605) | Mista (n=1638) |
|---|---|---|---|---|
| E5 (3 sementes) | 30,14 (28,39–31,88) | 13,99 (12,46–15,55) | 5,63 (4,78–6,54) | 3,83 (3,09–4,60) |
| E6 (3 sementes) | 24,01 (22,40–25,65) | 14,07 (12,49–15,67) | 7,52 (6,44–8,64) | 6,55 (5,49–7,65) |
| JuizesTodasSementes (1 semente) | 33,89 (31,81–36,06) | 22,67 (20,48–24,86) | 11,84 (10,28–13,46) | 8,18 (6,90–9,52) |
| Rerank (3 sementes) | 31,40 (29,59–33,23) | 20,77 (18,85–22,69) | 9,82 (8,58–11,11) | 7,08 (5,96–8,20) |
