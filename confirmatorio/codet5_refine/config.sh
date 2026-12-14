# Configuração comum a todos os scripts (carregada com "source config.sh").

export PROJ="$HOME/codet5_refine"            # esta pasta: código e resultados leves (tem backup)
export ENV_DIR="$HOME/envs/codet5"           # ambiente virtual Python (venv)
export HF_HOME="$HOME/hf_cache"              # modelos e dados baixados na instalação
export OUT_ROOT="${SCRATCH:-$HOME/scratch_local}/codet5_runs"   # checkpoints (no Apuana não há $SCRATCH: fica no home)

# Partições do Apuana (página de Instruções de Uso):
#   debug          interativa, nó completo, 30 min   -> teste rápido
#   install        interativa, meio nó, 30 min       -> instalação
#   short-simple   meio nó, até 2 dias, prioridade 100 -> treinos do small e scores
#   long-simple    meio nó, até 7 dias, prioridade 50  -> treinos do medium
export PART_SMALL="${PART_SMALL:-short-simple}"
export PART_MEDIUM="${PART_MEDIUM:-long-simple}"

export QOS="${QOS:-simple}"                  # install, short-simple e long-simple só aceitam a QoS simple

carregar_python() {
    if type module >/dev/null 2>&1; then
        module load Python/3.10 2>/dev/null || module load Python3.10 2>/dev/null || true
    fi
}

ativar_ambiente() {
    carregar_python
    export PATH="$ENV_DIR/bin:$PATH"
    export VIRTUAL_ENV="$ENV_DIR"
}

# Nos jobs os nós de computação podem não ter internet: tudo vem do cache.
modo_offline() {
    export HF_DATASETS_OFFLINE=1
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
}
