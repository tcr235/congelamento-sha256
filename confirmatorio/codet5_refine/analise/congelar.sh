#!/bin/bash
# Registra o hash SHA-256 de cada arquivo de análise. Rodado UMA vez, antes de existir qualquer resultado
# confirmatório; o confirmatorio.py confere esses hashes e diz no relatório se o código mudou depois.
# Qualquer mudança posterior no código de análise entra na seção 10 (Desvios) do protocolo.
set -euo pipefail
cd "$(dirname "$0")"
[ -f CONGELADO.sha256 ] && { echo "CONGELADO.sha256 já existe; não sobrescrevo"; exit 1; }
{
  echo "# Código de análise congelado em $(date '+%d/%m/%Y %H:%M %Z'), antes de qualquer resultado confirmatório"
  sha256sum comum.py estatistica.py reranqueamento.py h5_reranqueador.py confirmatorio.py robustez.py \
            vazamento.py amostra_qualitativa.py bleu_oficial.py
} > CONGELADO.sha256
cat CONGELADO.sha256
