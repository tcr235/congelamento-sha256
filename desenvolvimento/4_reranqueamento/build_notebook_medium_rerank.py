#!/usr/bin/env python3
"""Gera rodar_kaggle_medium_rerank.ipynb: notas cruzadas E5m x E6m e reranqueamento no medium (~2 h)."""
import json
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
cells = [
    md("""
# Entrega 4 — reranqueamento no *medium* (~2 h)
**Configuração:** GPU **T4 x2**, Internet **On**.
**Add Input:** a saída do notebook do *medium* que terminou as 8 épocas (a 2ª sessão), que tem `best_e5m_edit`,
`best_e6m_full` e os arquivos `nbest_*`.
Cada modelo dá nota aos candidatos dos dois (uma GPU cada); depois o reranqueamento roda em CPU com:
(1) a configuração definida no *small*, fixa de antemão (soma das notas de E5m + E6m), e (2) a escolha na validação.
Saída: `resultados_medium_rerank.zip` (pequeno, me mande este).
"""),
    code("%%writefile entrega4_codet5.py\n" + open("entrega4_codet5.py").read()),
    code("%%writefile rerank2_entrega4.py\n" + open("rerank2_entrega4.py").read()),
    code("""
!pip install -q "transformers>=4.40,<5" datasets pandas
import glob, os, shutil, subprocess, threading, time, torch
OUT = '/kaggle/working/results'
os.makedirs(OUT, exist_ok=True)
d = sorted({os.path.dirname(f) for f in glob.glob('/kaggle/input/**/nbest_e5m_edit_test.jsonl', recursive=True)})
assert d, 'adicione a saída do notebook do medium (2ª sessão) em Add Input'
SRC = d[0]
for f in glob.glob(SRC + '/nbest_*.jsonl') + glob.glob(SRC + '/*.csv'):
    shutil.copy(f, OUT)
CK = {r: f'{SRC}/best_{r}' for r in ('e5m_edit', 'e6m_full')}
for r, c in CK.items():
    assert os.path.exists(c + '/config.json'), f'checkpoint {c} não encontrado'
print('entrada:', SRC); print(sorted(os.listdir(OUT)))
"""),
    code("""
T0 = time.time()
def job(run, gpu):
    cmd = (f'CUDA_VISIBLE_DEVICES={gpu} python -u entrega4_codet5.py --task refine-medium --out_dir {OUT} --mode score '
           f'--run {run} --ckpt {CK[run]} --val_n 1000 --eval_batch_size 8 --cand_glob "{OUT}/nbest_e*_{{split}}.jsonl" '
           f'>> /kaggle/working/log_score_{run}.txt 2>&1')
    r = subprocess.run(cmd, shell=True)
    print(f'{run}: código {r.returncode} ({(time.time() - T0) / 60:.0f} min)', flush=True)
ngpu = torch.cuda.device_count()
ths = [threading.Thread(target=job, args=(r, g if ngpu >= 2 else 0)) for g, r in enumerate(CK)]
if ngpu >= 2:
    [t.start() for t in ths]
else:
    for t in ths:
        t.start(); t.join()
while any(t.is_alive() for t in ths):
    time.sleep(600)
    print(f'--- {(time.time() - T0) / 3600:.1f} h ---', flush=True)
[t.join() for t in ths]
print(sorted(os.path.basename(f) for f in glob.glob(OUT + '/scores_*')))
"""),
    code("""
# Reranqueamento (CPU). (1) fixo: configuração definida no small; (2) escolhida na validação do medium.
common = f'--results {OUT} --edit_models e5m_edit --refs e5m_edit,e6m_full --max_plain 240 --max_edit 400'
!python rerank2_entrega4.py {common} --out {OUT}/rerank_fixo --judges e5m_edit,e6m_full --kind soma 2>&1 | tail -20
!python rerank2_entrega4.py {common} --out {OUT}/rerank_validacao 2>&1 | tail -20
"""),
    code("""
!cp /kaggle/working/log_*.txt results/ 2>/dev/null
!cd results && zip -qr /kaggle/working/resultados_medium_rerank.zip rerank_fixo rerank_validacao *.txt *.csv
!ls -lh /kaggle/working/resultados_medium_rerank.zip
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("rodar_kaggle_medium_rerank.ipynb", "w"), indent=1, ensure_ascii=False)
print("ok")
