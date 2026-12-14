#!/bin/bash
# Cancela os treinos e scores confirmatórios e apaga o que eles já gravaram, para recomeçar do zero com o
# código atual (usado em 24/11/2026 para aplicar o desvio 1 do protocolo: aquecimento de 1.000 passos).
# Não mexe na instalação, no cache nem nos testes rápidos. Pede confirmação antes de apagar.
# Uso: bash 7_recomecar.sh   e depois   bash 6_tudo.sh
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

echo "Seus jobs agora:"
squeue -u "$USER" -o "%.10i %.14j %.9T %.10M %R" || true
echo
echo "Isto vai cancelar os jobs tr_small, tr_medium, sc_small e sc_medium e apagar checkpoints, logs de treino,"
echo "predições, n-best e scores das execuções listadas em runs_small.txt e runs_medium.txt."
read -r -p "Digite SIM para continuar: " R
[ "$R" = "SIM" ] || { echo "Nada foi feito."; exit 0; }

# Cancela por ID (o scancel não aceita lista de nomes; o squeue aceita).
IDS=$(squeue -h -u "$USER" --name=tr_small,tr_medium,sc_small,sc_medium -o "%F" | sort -u | tr '\n' ' ')
if [ -n "$IDS" ]; then
    echo "cancelando: $IDS"
    scancel $IDS
fi
echo "aguardando os jobs encerrarem..."
for _ in $(seq 1 60); do
    [ -z "$(squeue -h -u "$USER" --name=tr_small,tr_medium,sc_small,sc_medium)" ] && break
    sleep 5
done
if [ -n "$(squeue -h -u "$USER" --name=tr_small,tr_medium,sc_small,sc_medium)" ]; then
    echo "ERRO: ainda há jobs tr_/sc_ na fila; nada foi apagado. Confira com squeue -u \$USER."
    exit 1
fi

for F in runs_small.txt runs_medium.txt; do
    grep -v '^#' "$F" | while read -r RUN TASK EDIT SEED; do
        [ -n "${RUN:-}" ] || continue
        O="$OUT_ROOT/$TASK"
        rm -rf "$O/best_$RUN" "$O/last_$RUN" "$O/last_$RUN.old" "$O/last_$RUN.tmp"
        rm -f "$O/training_log_$RUN.csv" "$O/results_$RUN.csv" "$O/predictions_$RUN.jsonl" "$O/run_info_$RUN.json"
        rm -f "$O/nbest_${RUN}_valid.jsonl" "$O/nbest_${RUN}_test.jsonl" "$O/scores_${RUN}_valid.jsonl" "$O/scores_${RUN}_test.jsonl"
        rm -f "$O"/nbest_"${RUN}"_*.jsonl.tmp "$O"/scores_"${RUN}"_*.jsonl.tmp
        rm -f "$PROJ/results/$TASK/training_log_$RUN.csv" "$PROJ/results/$TASK/results_$RUN.csv" \
              "$PROJ/results/$TASK/predictions_$RUN.jsonl" "$PROJ/results/$TASK/run_info_$RUN.json" \
              "$PROJ/results/$TASK/train_done_$RUN.json" "$PROJ/results/$TASK/nbest_${RUN}_valid.jsonl" \
              "$PROJ/results/$TASK/nbest_${RUN}_test.jsonl" "$PROJ/results/$TASK/scores_${RUN}_valid.jsonl" \
              "$PROJ/results/$TASK/scores_${RUN}_test.jsonl"
        echo "limpo: $TASK/$RUN"
    done
done
mkdir -p logs/antigos
mv logs/tr_* logs/sc_* logs/antigos/ 2>/dev/null || true
echo "Pronto. Logs antigos em logs/antigos/. Agora rode: bash 6_tudo.sh"
