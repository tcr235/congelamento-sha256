#!/bin/bash
#SBATCH --job-name=analise
#SBATCH --partition=install
#SBATCH --qos=simple
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Análise confirmatória de uma tarefa, depois que TODOS os treinos e scores dela terminarem.
# Uso: sbatch analise_tarefa.sbatch small     (ou medium)
set -euo pipefail
TAREFA="${1:?informe small ou medium}"
source config.sh
ativar_ambiente
modo_offline
python -c "import matplotlib" 2>/dev/null || python -m pip install -q matplotlib
cd analise
sha256sum -c <(grep -v '^#' CONGELADO.sha256)
N=$(ls ../results/refine-$TAREFA/scores_*_test.jsonl 2>/dev/null | wc -l)
[ "$N" -eq 6 ] || { echo "ERRO: $N de 6 arquivos de score do $TAREFA; espere os scores terminarem"; exit 1; }
python confirmatorio.py --tarefa "$TAREFA" --pasta "../results/refine-$TAREFA" --saida "saida_$TAREFA" \
       --duplicatas "vazamento_$TAREFA.json"
python robustez.py --saida "saida_$TAREFA"
if [ "$TAREFA" = small ] && [ ! -f saida_small/qualitativa/anotacao.csv ]; then
  python amostra_qualitativa.py preparar --saida saida_small
fi
python figuras.py
echo "ANALISE $TAREFA OK"
