#!/bin/bash
# Andamento dos treinos, testes, n-best e scores, SEM mostrar nenhuma métrica de validação ou de teste
# (para não ver resultados confirmatórios antes da hora). Uso: bash andamento.sh
cd "$(dirname "$0")"
source config.sh
squeue -u "$USER" -o "%.14i %.12j %.9T %.11M %.22R"
echo
printf "%-14s %-8s %-9s %-13s %s\n" "execução" "épocas" "min/ép." "situação" "etapas prontas"   # larguras maiores: acentos ocupam 2 bytes
# Tarefas de treino na fila ou rodando, uma por linha: "tr_small 4" (arrays expandidos com -r)
FILA=$(squeue -r -h -u "$USER" -o "%j %K" 2>/dev/null || true)
# Tarefas rodando com o id do array, para achar o log: "tr_small 32994 4"
RODANDO=$(squeue -h -u "$USER" -t R -o "%j %F %K" 2>/dev/null || true)
AGORA=$(date +%s)
for F in runs_small.txt runs_medium.txt; do
  if [ "$F" = runs_small.txt ]; then JN=tr_small; else JN=tr_medium; fi
  K=0
  grep -v '^#' "$F" | while read -r RUN TASK EDIT SEED; do
    [ -n "${RUN:-}" ] || continue
    K=$((K + 1))
    O="$OUT_ROOT/$TASK"
    L="$O/training_log_$RUN.csv"
    EP=0; MIN="-"
    if [ -f "$L" ]; then
      EP=$(( $(wc -l < "$L") - 1 ))
      MIN=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="epoch_time_s") c=i} NR>1&&c{s+=$c;n++} END{if(n) printf "%.1f", s/n/60; else print "-"}' "$L")
    fi
    ET=""
    [ -f "$O/predictions_$RUN.jsonl" ] && ET="$ET teste"
    [ -f "$O/nbest_${RUN}_test.jsonl" ] && ET="$ET n-best"
    [ -f "$O/scores_${RUN}_test.jsonl" ] && ET="$ET score"
    if [ -n "$ET" ]; then SIT="treino ok"; elif [ "$EP" -gt 0 ]; then SIT="treinando"; else SIT="na fila"; fi
    # não terminou (sem n-best de teste) e não está na fila: falhou ou foi cancelado; reenviar com a mesma semente
    if [ ! -f "$O/nbest_${RUN}_test.jsonl" ] && ! grep -qx "$JN $K" <<< "$FILA"; then SIT="PARADO (fora da fila)"; fi
    # rodando: há quanto tempo o log do job não recebe nenhuma linha nova
    AID=$(awk -v j="$JN" -v k="$K" '$1==j && $3==k {print $2}' <<< "$RODANDO" | head -n 1)
    # tem épocas salvas, está na fila mas não está rodando: vai retomar do checkpoint
    if [ -z "$AID" ] && [ "$SIT" = "treinando" ] && grep -qx "$JN $K" <<< "$FILA"; then SIT="na fila (retoma)"; fi
    if [ -n "$AID" ] && [ -f "logs/${JN}_${AID}_${K}.out" ]; then
      IDADE=$(( (AGORA - $(stat -c %Y "logs/${JN}_${AID}_${K}.out")) / 60 ))
      if [ "$IDADE" -ge 45 ]; then SIT="TRAVADO? (${IDADE} min sem saída)"; else SIT="$SIT (saída há ${IDADE} min)"; fi
    fi
    printf "%-12s %-7s %-8s %-11s %s\n" "$RUN" "$EP" "$MIN" "$SIT" "${ET:- -}"
  done
done
