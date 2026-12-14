#!/bin/bash
# Faz tudo de uma vez, sem precisar de interação: instalação -> teste rápido -> fila do small e do medium.
# Os treinos só começam se o teste rápido terminar sem erro.
# Tudo vira job do Slurm na hora: o script termina em segundos e a conexão pode cair depois.
#   cd ~/codet5_refine && bash 6_tudo.sh
cd "$(dirname "$0")"
source config.sh
mkdir -p logs
exec > >(tee -a logs/tudo.log) 2>&1
set -euo pipefail

echo "[$(date)] 1/3 instalação como job na partição install"
if [ -x "$ENV_DIR/bin/python" ] && [ -f logs/instalacao_ok ]; then
    echo "já instalado, pulando"; DEP_SMOKE=""
else
    INST=$(sbatch --parsable -p install --qos="$QOS" -c 8 --mem 32G --time 30:00 -J instalar \
        -o logs/instalar_%j.out --wrap "bash 1_instalar.sh && touch logs/instalacao_ok")
    echo "instalação: job $INST (log em logs/instalar_${INST}.out)"; DEP_SMOKE="--dependency=afterok:$INST"
fi

echo "[$(date)] 2/3 teste rápido (começa quando a instalação terminar)"
SMOKE=$(sbatch --parsable $DEP_SMOKE 2_smoke.sbatch)
echo "teste rápido: job $SMOKE (log em logs/smoke_codet5_${SMOKE}.out)"

echo "[$(date)] 3/3 fila dos treinos, condicionada ao teste rápido"
DEPOIS_DE=$SMOKE bash 5_submeter.sh small
DEPOIS_DE=$SMOKE bash 5_submeter.sh medium
echo "[$(date)] tudo enviado. Acompanhe com: squeue -u \$USER"
