#!/bin/bash
#SBATCH --job-name=smoke_codet5
#SBATCH --partition=short-simple
#SBATCH --qos=simple
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Teste rápido (~10 min): GPU, ambiente, cache offline, treino com aquecimento em passos, pausa/retomada,
# recusa de retomada com outra configuração, recuperação de um salvamento interrompido, teste, n-best (com saída
# bruta) e score (log-probabilidade total, média e nº de tokens).
set -euo pipefail
source config.sh
ativar_ambiente
modo_offline
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "nó: $(hostname)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

O="$OUT_ROOT/smoke_$SLURM_JOB_ID"
C="--task refine-small --out_dir $O --limit 64 --val_n 32 --seed 42 --select em --epochs 2 --warmup_steps 2 --eval_batch_size 8 --grad_accum 4"  # micro-lote 8: cabe até numa fatia MIG de 10 GB
echo "--- 1) treino com pausa após a época 1"
python -u codet5_refine.py --mode train --run s_edit --edit_plan 1 $C --stop_after 1 --resume
echo "--- 1b) retomada com outra configuração: tem de ser recusada"
if python -u codet5_refine.py --mode train --run s_edit --edit_plan 1 $C --lr 1e-4 --resume; then
  echo "ERRO: a retomada com outra taxa de aprendizado deveria ter sido recusada"; exit 1
fi
echo "--- 1c) simula queda no meio do salvamento (só last_.old sobrou)"
mv "$O/last_s_edit" "$O/last_s_edit.old"
echo "--- 2) retomada: deve recuperar o .old, continuar da época 2 e terminar"
python -u codet5_refine.py --mode train --run s_edit --edit_plan 1 $C --resume
echo "--- 3) nova retomada: deve pular o treino e ir direto ao teste"
python -u codet5_refine.py --mode train --run s_edit --edit_plan 1 $C --resume
echo "--- 4) controle (saída normal)"
python -u codet5_refine.py --mode train --run s_full $C --resume
echo "--- 5) n-best e score"
for r in s_edit s_full; do
  python -u codet5_refine.py --mode nbest --run $r --ckpt $O/best_$r $C --k 4
done
for r in s_edit s_full; do
  python -u codet5_refine.py --mode score --run $r --ckpt $O/best_$r $C --cand_glob "$O/nbest_s_*_{split}.jsonl"
done
python - "$O" <<'PY'
import json, sys, glob, os, csv
o = sys.argv[1]
r = json.loads(open(f"{o}/nbest_s_edit_test.jsonl").readline())
assert "raw" in r and len(r["raw"]) == len(r["cands"]), "saída bruta ausente no n-best"
print("exemplo de saída bruta:", r["raw"][0][:150])
for run in ("s_edit", "s_full"):
    for line in open(f"{o}/scores_{run}_test.jsonl"):
        s = json.loads(line)
        n = len(s["cands"])
        for k in ("logp_total", "logp_mean", "ntok", "truncated", "scores"):
            assert len(s[k]) == n, f"{run}: campo {k} com tamanho errado"
        for t, m, k in zip(s["logp_total"], s["logp_mean"], s["ntok"]):
            assert k > 0 and t <= 0 and abs(t / k - m) < 1e-3, f"{run}: total/média/ntok inconsistentes"
        assert not any(s["truncated"]), f"{run}: alvo truncado ao pontuar"
print("score: logp_total, logp_mean, ntok e truncated ok")
log = list(csv.DictReader(open(f"{o}/training_log_s_edit.csv")))
assert [int(x["epoch"]) for x in log] == [1, 2], f"épocas no log: {[x['epoch'] for x in log]}"
assert not any(os.path.exists(f"{o}/last_s_edit{x}") for x in ("", ".old", ".tmp")), "sobrou checkpoint de retomada"
res = list(csv.DictReader(open(f"{o}/results_s_edit.csv")))[0]
assert res["warmup"] == "2", f"aquecimento registrado: {res['warmup']}"
print("retomada, limpeza e registro do aquecimento ok")
print("arquivos:", sorted(p.split("/")[-1] for p in glob.glob(o + "/*")))
print("SMOKE OK")
PY
