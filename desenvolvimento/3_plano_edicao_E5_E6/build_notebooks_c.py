#!/usr/bin/env python3
"""Gera rodar_kaggle_cpu_rerank2.ipynb (CPU) e rodar_kaggle_medium.ipynb (GPU)."""
import json
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
nbmeta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}

cpu = [
    md("""
# Entrega 4 — reranqueamento v2 (só CPU, ~15 min)
**Configuração:** Accelerator **None** (sem GPU, não gasta cota), Internet **On**.
**Add Input:** a saída do notebook da **entrega 4b** (*Notebooks → Your Work*), que tem os arquivos `nbest_*` e `scores_*`.
Saída: `resultados_rerank2.zip` (pequeno, me mande este).
"""),
    code("%%writefile rerank2_entrega4.py\n" + open("rerank2_entrega4.py").read()),
    code("""
!pip install -q "transformers>=4.40,<5"
import glob, os
d = sorted({os.path.dirname(f) for f in glob.glob('/kaggle/input/**/scores_e5_edit_test.jsonl', recursive=True)})
assert d, 'adicione a saída do notebook da entrega 4b em Add Input'
print('pasta com candidatos e notas:', d[0])
print(sorted(os.path.basename(f) for f in glob.glob(d[0] + '/scores_*') + glob.glob(d[0] + '/nbest_*')))
!python rerank2_entrega4.py --results {d[0]} --out /kaggle/working/rerank2 --edit_models e5_edit
!cd /kaggle/working/rerank2 && zip -q /kaggle/working/resultados_rerank2.zip * && ls -lh /kaggle/working/resultados_rerank2.zip
"""),
]
json.dump({"cells": cpu, "metadata": nbmeta, "nbformat": 4, "nbformat_minor": 5},
          open("rodar_kaggle_cpu_rerank2.ipynb", "w"), indent=1, ensure_ascii=False)

med = [
    md("""
# Entrega 4 — segundo conjunto de dados: refinamento *medium* (retomável em várias sessões)
Métodos de 50 a 100 tokens (o *small* tem até 50). O artigo reporta CodeT5-base com EM 13,96 e BLEU-4 87,64; o baseline
de cópia tem BLEU-4 90,91. Duas execuções em paralelo, uma GPU cada, com o MESMO cronograma (8 épocas, lote 32,
escolha do checkpoint pela EM na validação):
  E5m  formato de edição  (alvo = plano de edição + <code> + método corrigido)
  E6m  saída normal (controle)

Cada sessão do Kaggle treina o que couber em ~9h30, salva o estado completo (pesos + otimizador + cronograma) e avalia
o melhor checkpoint até ali no teste. **O MESMO notebook continua de onde parou:**
- **1ª sessão:** sem Add Input.
- **Sessões seguintes:** *Add Input → Notebooks → Your Work →* este notebook (a versão anterior). Ele acha o estado
  salvo e retoma; o cronograma da taxa de aprendizado continua exatamente de onde estava.

**Configuração:** GPU **T4 x2**, Internet **On**. *Save Version → Save & Run All*.
Saída de cada sessão: `resultados_kaggle_medium.zip` (pequeno, me mande este).
"""),
    code("%%writefile entrega4_codet5.py\n" + open("entrega4_codet5.py").read()),
    code("""
!pip install -q "transformers>=4.40,<5" datasets pandas
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    code("""
# Retomada: copia o estado salvo pela sessão anterior (se houver) para a pasta de trabalho
import glob, os, shutil, subprocess, sys, torch
OUT = '/kaggle/working/results'
os.makedirs(OUT, exist_ok=True)
RUNS = {'e5m_edit': '--edit_plan 1', 'e6m_full': ''}
EPOCHS = 8
resume = {}
for run in RUNS:
    states = []
    for st in glob.glob(f'/kaggle/input/**/last_{run}/state.pt', recursive=True):
        states.append((torch.load(st, map_location='cpu', weights_only=False)['epoch'], os.path.dirname(os.path.dirname(st))))
    if states:
        ep, src = max(states)
        print(f'{run}: retomando da época {ep} salva em {src}', flush=True)
        for name in (f'last_{run}', f'best_{run}'):
            if os.path.isdir(f'{src}/{name}'):
                shutil.copytree(f'{src}/{name}', f'{OUT}/{name}', dirs_exist_ok=True)
        for f in glob.glob(f'{src}/*_{run}.*') + glob.glob(f'{src}/nbest_{run}_*.jsonl'):
            shutil.copy(f, OUT)
        resume[run] = ep
    else:
        print(f'{run}: começando do pré-treino', flush=True)
todo = [r for r in RUNS if resume.get(r, 0) < EPOCHS]
print('a treinar nesta sessão:', todo)
"""),
    code("""
# Teste rápido (~5 min), só na primeira sessão: se falhar, a versão para aqui; mande o log.
def sh(cmd):
    print('$', cmd, flush=True)
    if subprocess.run(cmd, shell=True).returncode:
        sys.exit(f'falhou: {cmd}')
if not resume:
    S = ('python -u entrega4_codet5.py --task refine-medium --out_dir smoke --limit 64 --val_n 32 --grad_accum 8 '
         '--eval_batch_size 8 --epochs 2 --stop_after 1 --save_last 1 --cleanup 0')
    sh(f'{S} --mode train --run sm_edit --edit_plan 1')
    sh(f'{S.replace("--stop_after 1", "")} --mode train --run sm_edit --edit_plan 1 --resume')  # testa a retomada
    sh(f'{S} --mode train --run sm_plain')
"""),
    code("""
# Cada GPU: termina o treino do seu modelo (se faltar) e depois gera os 10 melhores candidatos na validação (1.000)
# e no teste, para o reranqueamento. Os candidatos só começam se couberem na janela de ~6 h desta sessão
# (estimativa a partir do tempo do teste); senão ficam para a próxima sessão, que pula o que já existe.
import time, threading, csv
T0 = time.time()
LIMIT_H = 6.0
P = (f'python -u entrega4_codet5.py --task refine-medium --out_dir {OUT} --epochs {EPOCHS} --select em '
     f'--grad_accum 8 --eval_batch_size 8 --save_last 1 --cleanup 0 --resume --time_budget_min 560')
ngpu = torch.cuda.device_count()

def queue(run, gpu):
    log = f'/kaggle/working/log_medium_{run}.txt'
    env = f'CUDA_VISIBLE_DEVICES={gpu}'
    if run in todo:
        subprocess.run(f'{env} {P} --mode train --run {run} {RUNS[run]} >> {log} 2>&1', shell=True)
    st = f'{OUT}/last_{run}/state.pt'
    done = os.path.exists(st) and torch.load(st, map_location='cpu', weights_only=False)['epoch'] >= EPOCHS
    if not done:
        print(f'{run}: treino ainda incompleto; candidatos ficam para depois', flush=True)
        return
    if all(os.path.exists(f'{OUT}/nbest_{run}_{s}.jsonl') for s in ('valid', 'test')):
        print(f'{run}: candidatos já existem', flush=True)
        return
    gen = float(next(csv.DictReader(open(f'{OUT}/results_{run}.csv')))['gen_time_s'])
    est_h = gen * 1.6 * (6545 + 1000) / 6545 / 3600
    el = (time.time() - T0) / 3600
    if el + est_h > LIMIT_H:
        print(f'{run}: candidatos estimados em {est_h:.1f} h não cabem (já se passaram {el:.1f} h); ficam para a próxima sessão', flush=True)
        return
    print(f'{run}: gerando candidatos (~{est_h:.1f} h)', flush=True)
    subprocess.run(f'{env} python -u entrega4_codet5.py --task refine-medium --out_dir {OUT} --mode nbest --run {run} '
                   f'--ckpt {OUT}/best_{run} --val_n 1000 --k 10 --eval_batch_size 8 >> {log} 2>&1', shell=True)

ths = [threading.Thread(target=queue, args=(run, g if ngpu >= 2 else 0)) for g, run in enumerate(RUNS)]
if ngpu >= 2:
    [t.start() for t in ths]
else:
    for t in ths:
        t.start(); t.join()
while any(t.is_alive() for t in ths):
    time.sleep(600)
    print(f'--- {(time.time() - T0) / 3600:.1f} h ---', flush=True)
    for run in RUNS:
        log = f'/kaggle/working/log_medium_{run}.txt'
        if os.path.exists(log):
            ls = [l for l in open(log, errors='ignore').read().splitlines() if ('época' in l and 'passo' not in l) or 'teste' in l or 'nbest' in l or 'Error' in l]
            print(run, *ls[-2:], sep='\\n   ', flush=True)
[t.join() for t in ths]
for run in RUNS:
    st = f'{OUT}/last_{run}/state.pt'
    if os.path.exists(st):
        print(f'{run}: {torch.load(st, map_location="cpu", weights_only=False)["epoch"]} de {EPOCHS} épocas;',
              'candidatos:', sorted(os.path.basename(f) for f in glob.glob(f'{OUT}/nbest_{run}_*')))
"""),
    code("""
!cp /kaggle/working/log_medium_*.txt results/ 2>/dev/null
!cd results && zip -q /kaggle/working/resultados_kaggle_medium.zip *.csv *.json *.txt predictions_*.jsonl nbest_*.jsonl 2>/dev/null
!ls -lh /kaggle/working/resultados_kaggle_medium.zip; du -sh /kaggle/working/results
"""),
]
json.dump({"cells": med, "metadata": nbmeta, "nbformat": 4, "nbformat_minor": 5},
          open("rodar_kaggle_medium.ipynb", "w"), indent=1, ensure_ascii=False)
print("ok")
