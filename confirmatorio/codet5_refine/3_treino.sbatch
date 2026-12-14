#!/bin/bash
#SBATCH --job-name=codet5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x_%A_%a.out
# Uma execução por índice do array. Cada linha do arquivo de execuções: RUN TASK EDIT SEED
# Etapas: treino (até 50 épocas, paciência 5 na EM da validação) -> teste (5 feixes) -> n-best (10 feixes).
# Regime: o do script oficial do CodeT5 (sh/run_exp.py: 50 épocas, 1.000 passos de aquecimento, lr 5e-5, lote 32),
# com as diferenças pré-registradas (seleção e paciência pela EM, clipping 1,0). Ver desvio 1 do protocolo.
# O código executado é a cópia congelada em $CODE (feita pelo 5_submeter.sh), para que editar codet5_refine.py
# depois não mude um treino que já está na fila ou que volte de um reenfileiramento.
# Partição e tempo vêm do 5_submeter.sh. Se o tempo estiver acabando (15 min antes), o job se
# reenfileira e depois continua da última época salva; o mesmo vale para preempção.
# Uso: sbatch -p short-simple --array=1-6 3_treino.sbatch runs_small.txt
set -euo pipefail
source config.sh
ativar_ambiente
modo_offline
CODE="${CODE:-$PROJ/codet5_refine.py}"
echo "código: $CODE ($(md5sum "$CODE" | cut -c1-8))"

RUNS_FILE="${1:?informe o arquivo de execuções}"
read -r RUN TASK EDIT SEED < <(grep -v '^#' "$RUNS_FILE" | sed -n "${SLURM_ARRAY_TASK_ID}p")
O="$OUT_ROOT/$TASK"
mkdir -p "$O" "$PROJ/results/$TASK"
echo "[$(date)] execução=$RUN tarefa=$TASK plano_de_edição=$EDIT semente=$SEED nó=$(hostname) reinícios=${SLURM_RESTART_COUNT:-0}"

# Lote efetivo sempre 32; o micro-lote só depende da memória da GPU (não muda o resultado esperado).
# Memória medida pelo PyTorch: numa fatia MIG (ex.: A100 1g.10gb) o nvidia-smi informa a placa inteira (80 GB).
MEM=$(python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**20)" 2>/dev/null || true)
[ -n "$MEM" ] || MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR==1')
GPUNOME=$(python -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "?")
if [ "$TASK" = "refine-small" ]; then
    VALN=2000; if [ "$MEM" -ge 30000 ]; then GA=1; elif [ "$MEM" -ge 16000 ]; then GA=4; else GA=8; fi
else
    VALN=1000; if [ "$MEM" -ge 70000 ]; then GA=1; elif [ "$MEM" -ge 30000 ]; then GA=2; elif [ "$MEM" -ge 16000 ]; then GA=8; else GA=16; fi
fi
if [ "$MEM" -ge 30000 ]; then EB=16; elif [ "$MEM" -ge 16000 ]; then EB=8; else EB=4; fi
echo "GPU: $GPUNOME (${MEM} MiB) -> grad_accum=$GA eval_batch=$EB"
case "$GPUNOME" in *MIG*) echo "ATENÇÃO: fatia MIG da GPU; o treino será bem mais lento (use --exclude neste nó)";; esac

COMMON="--task $TASK --edit_plan $EDIT --seed $SEED --out_dir $O --eval_batch_size $EB"

etapas() {
    python -u "$CODE" --mode train --run "$RUN" $COMMON \
        --epochs 50 --warmup_steps 1000 --patience 5 --select em --val_n 1000 --grad_accum "$GA" \
        --resume --save_last 1 --cleanup 1
    python -u "$CODE" --mode nbest --run "$RUN" --ckpt "$O/best_$RUN" $COMMON --val_n "$VALN" --k 10
}

reenfileirar() {
    if [ "${SLURM_RESTART_COUNT:-0}" -ge 5 ]; then
        echo "[$(date)] já reenfileirado ${SLURM_RESTART_COUNT} vezes: parando sem reenfileirar (verifique à mão)"
        pkill -TERM -P "$PID" 2>/dev/null || true
        kill "$PID" 2>/dev/null || true
        exit 1
    fi
    echo "[$(date)] reenfileirando $SLURM_JOB_ID (limite de tempo ou vigia de travamento)"
    pkill -TERM -P "$PID" 2>/dev/null || true   # o python (filho); o salvamento atômico protege o checkpoint
    kill "$PID" 2>/dev/null || true
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
trap reenfileirar USR1
etapas &
PID=$!

# Vigia de travamento: o treino, o teste e o n-best imprimem progresso a cada poucos minutos. Se o log deste job
# ficar LIMITE_MIN minutos sem nenhuma linha nova, o job é considerado travado: o python é encerrado e o job volta
# para a fila pelo mesmo caminho do limite de tempo (a retomada parte do último checkpoint salvo).
LIMITE_MIN=60
LOG_JOB=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -oP 'StdOut=\K\S+' || true)
vigia() {
    while sleep 300; do
        [ -n "$LOG_JOB" ] && [ -f "$LOG_JOB" ] || continue
        IDADE=$(( ( $(date +%s) - $(stat -c %Y "$LOG_JOB") ) / 60 ))
        if [ "$IDADE" -ge "$LIMITE_MIN" ]; then
            echo "[$(date)] VIGIA: $IDADE min sem saída nova; considerando travado"
            kill -USR1 $$
            return
        fi
    done
}
vigia &
VIGIA=$!
wait "$PID"
kill "$VIGIA" 2>/dev/null || true

# Guarda os arquivos leves na pasta com backup (os checkpoints ficam no scratch)
cp "$O"/*"$RUN"*.csv "$O"/*"$RUN"*.jsonl "$O"/run_info_"$RUN".json "$PROJ/results/$TASK/" 2>/dev/null || true
cp "$O/best_$RUN/TRAIN_DONE.json" "$PROJ/results/$TASK/train_done_$RUN.json" 2>/dev/null || true
echo "[$(date)] $RUN concluída"
