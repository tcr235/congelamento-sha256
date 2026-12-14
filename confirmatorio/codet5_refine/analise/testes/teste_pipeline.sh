#!/bin/bash
# Testa a análise ponta a ponta com dados FALSOS (não lê nenhum resultado real). ~1 min na CPU.
# Uso (de dentro de analise/): bash testes/teste_pipeline.sh [caminho do codet5_refine.py]
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
echo "--- cópias literais e BLEU oficial"
python3 testes/conferir_copias.py "${1:-../codet5_refine.py}"
echo "--- cenário com efeito (small): H2, H3 e H5 devem ser suportadas"
python3 testes/gerar_dados_teste.py --pasta "$T/ef" --cenario efeito > /dev/null
python3 confirmatorio.py --tarefa small --pasta "$T/ef" --saida "$T/s_ef" --reamostragens 1000 > "$T/log_ef" 2>&1
for h in H2 H3 H5; do grep -q "^| $h .*\*\*suportada\*\*" "$T/s_ef/relatorio.md" || { echo "FALHOU: $h"; exit 1; }; done
echo "--- cenário nulo (small): H1, H2 e H4 não podem ser suportadas"
python3 testes/gerar_dados_teste.py --pasta "$T/nu" --cenario nulo > /dev/null
python3 confirmatorio.py --tarefa small --pasta "$T/nu" --saida "$T/s_nu" --reamostragens 1000 > "$T/log_nu" 2>&1
for h in H1 H2 H4; do grep -q "^| $h .*não suportada" "$T/s_nu/relatorio.md" || { echo "FALHOU: $h no nulo"; exit 1; }; done
echo "--- 2 sementes e família medium"
python3 confirmatorio.py --tarefa small --pasta "$T/ef" --saida "$T/s_2" --sementes 42 7 --reamostragens 500 > /dev/null 2>&1
grep -q "Só 2 sementes" "$T/s_2/relatorio.md"
python3 testes/gerar_dados_teste.py --pasta "$T/me" --cenario efeito --tarefa medium > /dev/null
python3 confirmatorio.py --tarefa medium --pasta "$T/me" --saida "$T/s_me" --reamostragens 500 > /dev/null 2>&1
grep -q "^| H3m" "$T/s_me/relatorio.md"
echo "--- robustez e amostra qualitativa"
python3 robustez.py --saida "$T/s_ef" --reamostragens 500 > /dev/null
grep -q "Igual na 2ª casa" "$T/s_ef/robustez.md"
python3 amostra_qualitativa.py preparar --saida "$T/s_ef" > /dev/null
test "$(($(wc -l < "$T/s_ef/qualitativa/anotacao.csv") - 1))" -eq 180
if python3 amostra_qualitativa.py revelar --saida "$T/s_ef" > /dev/null 2>&1; then
  echo "FALHOU: revelou a chave com a anotação vazia"; exit 1; fi
if python3 -c "import matplotlib" 2>/dev/null; then
  echo "--- figuras"
  python3 robustez.py --saida "$T/s_me" --reamostragens 300 > /dev/null
  python3 figuras.py --small "$T/s_ef" --medium "$T/s_me" --logs_small "$T/nenhum" --logs_medium "$T/nenhum" \
      --saida "$T/fig" > /dev/null
  for f in fig_hipoteses fig_sistemas fig_tipos; do test -s "$T/fig/$f.pdf" || { echo "FALHOU: $f"; exit 1; }; done
else
  echo "--- figuras: matplotlib ausente, pulando"
fi
echo "TESTES OK"
