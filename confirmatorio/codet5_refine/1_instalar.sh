#!/bin/bash
# Roda UMA vez, dentro de uma sessão interativa na partição "install" (precisa de internet):
#   srun -p install --qos=simple -c 8 --mem 32G --time 30:00 --pty bash
#   cd ~/codet5_refine && bash 1_instalar.sh
# Cria o ambiente virtual e baixa modelos e dados para o cache (~4 GB no total).
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

mkdir -p "$HF_HOME" "$OUT_ROOT" "$(dirname "$ENV_DIR")" logs
echo "nó: $(hostname)"
carregar_python
if [ ! -x "$ENV_DIR/bin/python" ]; then
    PY=$(command -v python3.10 || command -v python3 || true)
    if [ -n "$PY" ] && "$PY" -m venv "$ENV_DIR" 2>/dev/null; then
        echo "ambiente criado com $PY ($("$PY" --version))"
    elif [ -f /usr/local/anaconda3/etc/profile.d/conda.sh ]; then
        rm -rf "$ENV_DIR"
        . /usr/local/anaconda3/etc/profile.d/conda.sh
        conda create -y -p "$ENV_DIR" python=3.10
        echo "ambiente criado com conda"
    else
        echo "ERRO: não achei Python 3 com venv nem conda. Me mande a saída de: which python3; python3 --version"
        exit 1
    fi
fi
ativar_ambiente
python --version
python -m pip --version || { echo "ERRO: ambiente sem pip"; exit 1; }

# PyTorch >= 2.6 (o transformers atual recusa carregar pesos .bin com versões anteriores).
# A variante de CUDA segue o driver da GPU do nó: driver >= 525 -> cu124, senão cu118.
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | awk 'NR==1' | cut -d. -f1 || true)
if [ -n "$DRV" ] && [ "$DRV" -lt 525 ]; then CU=cu118; else CU=cu124; fi
echo "driver da GPU: ${DRV:-desconhecido} -> torch para $CU"
python -m pip install --upgrade pip
python -m pip install "torch==2.6.0" --index-url "https://download.pytorch.org/whl/$CU"
python -m pip install "transformers>=4.40,<5" "datasets>=2.19,<3" numpy scipy scikit-learn pandas

python - <<'PY'
import torch, transformers, datasets
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| transformers", transformers.__version__, "| datasets", datasets.__version__)
from transformers import AutoTokenizer, T5ForConditionalGeneration
from datasets import load_dataset
for m in ["Salesforce/codet5-base", "Salesforce/codet5-small"]:
    AutoTokenizer.from_pretrained(m); T5ForConditionalGeneration.from_pretrained(m); print("ok", m)
for cfg in ["small", "medium"]:
    d = load_dataset("google/code_x_glue_cc_code_refinement", cfg)
    print("ok", cfg, {k: len(v) for k, v in d.items()})
PY
echo "Instalação concluída. Checkpoints irão para $OUT_ROOT"
