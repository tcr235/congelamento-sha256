#!/bin/bash
# Coloca na fila os treinos confirmatórios e os jobs de score (que esperam os treinos terminarem).
# Rode só depois que o 2_smoke.sbatch terminar com "SMOKE OK".
# Uso: bash 5_submeter.sh small      (6 treinos do small em short-simple + 6 scores)
#      bash 5_submeter.sh medium     (6 treinos do medium em long-simple + 6 scores)
set -euo pipefail
cd "$(dirname "$0")"
source config.sh
mkdir -p logs

case "${1:?small ou medium}" in
  small)  F=runs_small.txt;  P=$PART_SMALL;  T="2-00:00:00" ;;
  medium) F=runs_medium.txt; P=$PART_MEDIUM; T="6-00:00:00" ;;
  *) echo "use small ou medium"; exit 1 ;;
esac
N=$(grep -vc '^#' "$F")
# Cópia congelada do código para estes jobs (editar codet5_refine.py depois não os afeta)
mkdir -p "$PROJ/snapshots"
SNAP="$PROJ/snapshots/codet5_refine_$(date +%Y%m%d_%H%M%S)_$1.py"
cp codet5_refine.py "$SNAP"
echo "código congelado em $SNAP ($(md5sum "$SNAP" | cut -c1-8))"
# DEPOIS_DE=<id do teste rápido>: os treinos só começam se o teste terminar sem erro
D=${DEPOIS_DE:+--dependency=afterok:$DEPOIS_DE}
# %3 = no máximo 3 GPUs ao mesmo tempo por array (a cota é do grupo; ajuste se o grupo permitir mais)
J=$(sbatch --parsable --export=ALL,CODE="$SNAP" -p "$P" --qos="$QOS" --time="$T" --job-name="tr_$1" $D --array=1-"$N"%3 3_treino.sbatch "$F")
S=$(sbatch --parsable --export=ALL,CODE="$SNAP" -p "$PART_SMALL" --qos="$QOS" --job-name="sc_$1" --dependency=afterany:"$J" --array=1-"$N"%3 4_score.sbatch "$F")
echo "treinos: $J ($P) | scores: $S (começam quando todos os treinos terminarem)"
echo "acompanhe com: squeue -u \$USER   e   tail -f logs/tr_$1_${J}_1.out"
