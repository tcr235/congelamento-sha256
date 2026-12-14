# Robustez: avaliador oficial e EM por tipo de correção

## Avaliador oficial (CodeT5 evaluator/bleu.py; EM = pred.strip() == ref.strip())

| Predições | EM nossa | EM oficial | BLEU nosso | BLEU oficial | Igual na 2ª casa? |
|---|---|---|---|---|---|
| E5_s2026 | 22,42 | 22,42 | 71,62 | 71,62 | sim |
| E5_s42 | 23,26 | 23,26 | 73,09 | 73,09 | sim |
| E5_s7 | 22,26 | 22,26 | 73,80 | 73,80 | sim |
| E6_s2026 | 21,66 | 21,66 | 75,46 | 75,46 | sim |
| E6_s42 | 20,67 | 20,67 | 72,74 | 72,74 | sim |
| E6_s7 | 20,82 | 20,82 | 75,46 | 75,46 | sim |
| JuizesTodasSementes | 26,77 | 26,77 | 77,90 | 77,90 | sim |
| MesmoFormato_s2026 | 24,22 | 24,22 | 71,63 | 71,63 | sim |
| MesmoFormato_s42 | 24,70 | 24,70 | 73,18 | 73,18 | sim |
| MesmoFormato_s7 | 24,51 | 24,51 | 72,37 | 72,37 | sim |
| Rerank_s2026 | 24,76 | 24,76 | 77,33 | 77,33 | sim |
| Rerank_s42 | 24,64 | 24,64 | 75,58 | 75,58 | sim |
| Rerank_s7 | 25,19 | 25,19 | 77,70 | 77,70 | sim |
| Treinado_s2026 | 25,12 | 25,12 | 72,64 | 72,64 | sim |
| Treinado_s42 | 24,78 | 24,78 | 71,74 | 71,74 | sim |
| Treinado_s7 | 25,40 | 25,40 | 72,79 | 72,79 | sim |

## EM por tipo de correção (média nas sementes; IC 95% por *bootstrap*)

| Sistema | Remoção (n=2228) | Substituição (n=1267) | Inserção (n=1230) | Mista (n=1110) |
|---|---|---|---|---|
| E5 (3 sementes) | 39,98 (38,23–41,74) | 18,39 (16,60–20,23) | 7,67 (6,50–8,89) | 9,31 (7,84–10,87) |
| E6 (3 sementes) | 33,89 (32,23–35,53) | 18,86 (17,07–20,73) | 7,72 (6,59–8,89) | 12,55 (10,93–14,29) |
| JuizesTodasSementes (1 semente) | 41,70 (39,68–43,76) | 24,78 (22,42–27,15) | 13,58 (11,71–15,53) | 13,69 (11,71–15,77) |
| MesmoFormato (3 sementes) | 42,77 (40,87–44,70) | 20,60 (18,55–22,68) | 8,27 (6,91–9,67) | 10,12 (8,50–11,86) |
| Rerank (3 sementes) | 39,23 (37,45–41,01) | 23,23 (21,18–25,31) | 11,38 (9,89–12,90) | 12,85 (11,11–14,65) |
| Treinado (3 sementes) | 43,96 (42,13–45,78) | 20,52 (18,55–22,55) | 7,53 (6,34–8,81) | 11,95 (10,27–13,75) |
