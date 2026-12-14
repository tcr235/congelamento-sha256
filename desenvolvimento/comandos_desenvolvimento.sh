#!/bin/bash
# Comandos da fase de desenvolvimento (semente 1234), na ordem em que os experimentos rodaram.
# Os argumentos de E0' a E4 vêm dos arquivos run_info_*.json em resultados/replicacao_small/,
# que o próprio script grava com todos os argumentos de cada execução.
# Os de E5 e E6 no small foram reconstruídos a partir dos logs, porque o notebook original
# ficou na conta do Kaggle (rodar_kaggle_entrega4 e a continuação 4b).
# Todos usam 1_replicacao/entrega4_codet5.py. Plataforma: Kaggle 2x T4 e Google Colab T4.
set -e
S=1_replicacao/entrega4_codet5.py

# E0'  repetição da replicação: 4 épocas de um cronograma de 10 (Kaggle)
python $S --mode train --run e0_ctrl --task refine-small --epochs 10 --stop_after 4 --save_last 0

# E1   varredura de decodificação sobre o checkpoint de E0 (Colab)
#      grade 1:1.0, 5:1.0, 5:1.5, 5:2.0, 10:1.0, 10:1.5, 10:2.0 na validação, teste na escolhida e em 10:1.0
python $S --mode sweep --run e1_dec --ckpt results/best_refine-small

# E2   continuação de E0 por 3 épocas, taxa começando em 0,667 do pico, escolha pela EM (Colab)
python $S --mode train --run e2_cont --init_ckpt results/best_refine-small \
    --epochs 3 --lr_start_frac 0.667 --select em --resume
python $S --mode test --run e2_cont_b5_lp1 --ckpt results/best_e2_cont

# E3   CodeT5-small, orçamento de 4 horas (Kaggle)
python $S --mode train --run e3_small --model Salesforce/codet5-small \
    --grad_accum 1 --eval_batch_size 32 --time_budget_min 240 --save_last 0

# E4   perda ponderada: peso 2 nos exemplos com inserção, mesma ordem dos dados que E0' (Kaggle)
python $S --mode train --run e4_peso --insert_weight 2.0 --epochs 10 --stop_after 4 --save_last 0

# E5 e E6 no small: 10 épocas, escolha pela EM gulosa em 1.000 exemplos fixos (Kaggle, uma T4 cada)
python $S --mode train --run e5_edit --edit_plan 1 --epochs 10 --select em
python $S --mode train --run e6_full --epochs 10 --select em

# n-best com 10 candidatos: 2.000 exemplos da validação e o teste inteiro, para cada modelo do projeto
for r in e5_edit e6_full; do
    python $S --mode nbest --run $r --ckpt results/best_$r --k 10 --val_n 2000
done
#   (o mesmo para e0, e0_ctrl, e2_cont, e3_small e e4_peso, a partir dos checkpoints de cada um)

# notas: cada modelo pontua a união dos candidatos de todos os modelos
for r in e5_edit e6_full; do
    python $S --mode score --run $r --ckpt results/best_$r --val_n 2000 --cand_glob "results/nbest_*_{split}.jsonl"
done

# busca das 72 configurações de reranqueamento, escolhida na validação (só CPU)
python 4_reranqueamento/rerank2_entrega4.py --results results --out rerank2 --edit_models e5_edit
# ablação dos juízes (configurações A a G): ver 4_reranqueamento/rodar_kaggle_cpu_ablacao_rerank.ipynb

# medium (E5m, E6m, 8 épocas, com retomada entre sessões do Kaggle): 3_plano_edicao_E5_E6/rodar_kaggle_medium.ipynb
# reranqueamento do medium: 4_reranqueamento/rodar_kaggle_medium_rerank.ipynb
