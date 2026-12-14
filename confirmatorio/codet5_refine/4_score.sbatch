#!/bin/bash
#SBATCH --job-name=codet5_score
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
# Cada modelo dá nota aos candidatos de TODOS os modelos da mesma tarefa (todas as sementes e formatos).
# Com isso, qualquer par de juízes (H2, H4, juízes com várias sementes) é calculado depois, sem GPU.
# Uso: sbatch -p short-simple --array=1-6 4_score.sbatch runs_small.txt
set -euo pipefail
source config.sh
ativar_ambiente
modo_offline
CODE="${CODE:-$PROJ/codet5_refine.py}"
echo "código: $CODE ($(md5sum "$CODE" | cut -c1-8))"

RUNS_FILE="${1:?informe o arquivo de execuções}"
read -r RUN TASK EDIT SEED < <(grep -v '^#' "$RUNS_FILE" | sed -n "${SLURM_ARRAY_TASK_ID}p")
O="$OUT_ROOT/$TASK"
if [ "$TASK" = "refine-small" ]; then VALN=2000; else VALN=1000; fi
# Memória medida pelo PyTorch (numa fatia MIG o nvidia-smi informa a placa inteira)
MEM=$(python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**20)" 2>/dev/null || true)
[ -n "$MEM" ] || MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR==1')
if [ "$MEM" -ge 30000 ]; then EB=16; elif [ "$MEM" -ge 16000 ]; then EB=8; else EB=4; fi

# Confere se os n-best de todos os modelos do arquivo existem (algum treino pode ter falhado)
N=0
for r in $(grep -v '^#' "$RUNS_FILE" | awk '{print $1}'); do
    for s in valid test; do [ -f "$O/nbest_${r}_${s}.jsonl" ] || { echo "faltando: nbest_${r}_${s}.jsonl"; N=1; }; done
done
[ "$N" = 0 ] || { echo "n-best incompleto; rode este job de novo quando todos os treinos terminarem"; exit 1; }

GLOB="$O/nbest_*_s*_{split}.jsonl"
python -u "$CODE" --mode score --run "$RUN" --ckpt "$O/best_$RUN" --task "$TASK" --seed "$SEED" \
    --out_dir "$O" --val_n "$VALN" --eval_batch_size "$EB" --cand_glob "$GLOB"
cp "$O/scores_${RUN}_"*.jsonl "$PROJ/results/$TASK/"
echo "[$(date)] score de $RUN concluído"
