# Fase de desenvolvimento (semente 1234)

Código e resultados dos experimentos que orientaram o método, rodados no Kaggle com 2 GPUs T4 e no Google Colab com uma T4. Os resultados confirmatórios, com as sementes 42, 7 e 2026, ficam fora desta pasta.

Os notebooks do Kaggle trazem o script embutido numa célula `%%writefile`. Por isso cada um roda sozinho, mesmo sem os arquivos `.py` ao lado.

## Mapa dos experimentos

| Experimento | Arquivo | Resultado |
|---|---|---|
| E0 replicação, 4 épocas de 10 | ver a nota 1 | `resultados/replicacao_small/training_log_refine-small.csv` |
| E0' repetição da replicação | `1_replicacao/entrega4_codet5.py`, comando em `comandos_desenvolvimento.sh` | `resultados/replicacao_small/*e0_ctrl*` |
| E1 decodificação com 10 feixes | `1_replicacao/entrega4_codet5.py`, modo `sweep` | `resultados/replicacao_small/decode_sweep_e1_dec.csv` e `results_e1_dec_*.csv` |
| E2 mais 3 épocas | `1_replicacao/entrega4_codet5.py`, opções `--init_ckpt` e `--lr_start_frac` | `resultados/replicacao_small/*e2_cont*` |
| E3 CodeT5-small | `1_replicacao/entrega4_codet5.py`, opção `--model Salesforce/codet5-small` | `resultados/replicacao_small/*e3_small*` |
| E4 perda ponderada | `1_replicacao/entrega4_codet5.py`, opção `--insert_weight 2.0` | `resultados/replicacao_small/*e4_peso*` |
| Classificação dos erros por tipo de correção | `2_analise_erros/analise_entrega3.py`, função `kind` | figuras da entrega 3 |
| EM por tipo, intervalos e McNemar dos resultados de desenvolvimento | `2_analise_erros/figuras_entrega4.py` | figuras da entrega 4 |
| E5 e E6 no small, 10 épocas | `1_replicacao/entrega4_codet5.py`, opção `--edit_plan 1`, comando em `comandos_desenvolvimento.sh`, ver a nota 2 | `resultados/e5_e6_small/` |
| E5m e E6m no medium, 8 épocas: 12,86% contra 11,64%, McNemar p = 0,003 | `3_plano_edicao_E5_E6/rodar_kaggle_medium.ipynb`, gerado por `build_notebooks_c.py` | `resultados/e5_e6_medium/`, sessão 2 de 20/11. A sessão 1 interrompida está em `sessao1_interrompida/` |
| Busca das 72 configurações de reranqueamento | `4_reranqueamento/rerank2_entrega4.py` e `rodar_kaggle_cpu_rerank2.ipynb` | `resultados/reranqueamento_small/selecao_rerank2.csv` e `tabela_rerank2.csv` |
| Ablação dos juízes: 22,86%, 24,03% e 24,18% | `4_reranqueamento/rodar_kaggle_cpu_ablacao_rerank.ipynb`, gerado por `build_notebook_ablacao.py` | `resultados/reranqueamento_small/ablacao/resumo_ablacao.csv`, configurações F, B e A |
| Reranqueamento do medium: 14,48% | `4_reranqueamento/rodar_kaggle_medium_rerank.ipynb`, gerado por `build_notebook_medium_rerank.py` | `resultados/reranqueamento_medium/rerank_fixo/` |

Na ablação, as letras querem dizer:

- **A:** candidatos dos 7 modelos e juízes escolhidos na validação.
- **B:** candidatos e juízes E5 e E6, com soma das notas.
- **F:** candidatos de E5 e E6, julgados só por E5.
- **C, D, E e G:** as demais variações, descritas no nome de cada pasta.

## Notas

1. **O script original de E0 não está nesta pasta.** A primeira replicação rodou no Colab com o script da entrega 2, e a versão final dele não ficou nesta conta. Os arquivos de E0 que existem aqui são o log de treino e as predições. O E0' repete a configuração de E0 com o script de desenvolvimento, que descende daquele e grava os argumentos de cada execução em `run_info_*.json`.
2. **O notebook de E5 e E6 no small ficou no Kaggle.** São os notebooks da entrega 4 e da continuação 4b, na seção "Your Work" do Kaggle. Os comandos em `comandos_desenvolvimento.sh` foram reconstruídos dos logs de treino e de score. O script é o mesmo, e as diferenças possíveis estão só em opções de execução, como o tamanho do micro-lote.
3. **A primeira versão do reranqueamento não está aqui.** Ela usava a média por token e deu o resultado anômalo de 7,5%. O código dela estava no mesmo notebook do Kaggle. Os resultados dela estão em `resultados/reranqueamento_small/tabela_rerank.csv`, `rerank_selecao.csv` e `log_rerank.txt`.
4. **Os argumentos usados em cada execução estão nos arquivos `run_info_*.json`.** Isso vale para E0' a E4. Nos arquivos de E5 e E6 no small, o modo registrado é o último que rodou, o de score, e não o de treino.
5. **As predições de cada execução estão em `predicoes/`** (`small/` e `medium/`). Elas permitem refazer a análise de erros e as figuras sem treinar de novo.
6. **O medium rodou em duas sessões do Kaggle.** A sessão 1, de 19/11, parou pelo orçamento de tempo com 6 épocas no E5m e 7 no E6m, e deu 12,44% e 11,21%. A sessão 2, de 20/11, retomou do estado salvo, completou as 8 épocas e deu 12,86% e 11,64%. Os números do relatório e o reranqueamento do medium, de 14,48%, usam a sessão 2. Ela está na pasta principal, e a sessão 1 fica em `sessao1_interrompida/` só como registro.
7. **Os `run_info` da sessão 2 do medium registram o último modo que rodou, o n-best,** e não o treino. Os argumentos do treino estão no `run_info` da sessão 1, com 8 épocas, `--resume` e orçamento de 560 minutos, e a retomada aparece no início dos logs da sessão 2.
8. **Datas:** `linha_do_tempo_desenvolvimento.csv` traz a data e a fonte de cada etapa. As mesmas datas estão em `../protocolo/registro_execucoes.csv`.
