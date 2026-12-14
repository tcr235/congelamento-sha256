#!/usr/bin/env python3
"""Gera rodar_kaggle_cpu_ablacao_rerank.ipynb (só CPU)."""
import json
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
cells = [
    md("""
# Entrega 4 — ablação do reranqueamento (só CPU, ~20 min)
**Configuração:** Accelerator **None**, Internet **On**.
**Add Input:** a saída do notebook da **entrega 4b** (a mesma usada no reranqueamento v2).
Pergunta: de onde vem o ganho do reranqueamento? Dos dois juízes (formato de edição + saída normal) ou dos
candidatos extras dos outros modelos? Saída: `resultados_ablacao_rerank.zip` (pequeno, me mande este).
"""),
    code("%%writefile rerank2_entrega4.py\n" + open("rerank2_entrega4.py").read()),
    code("""
!pip install -q "transformers>=4.40,<5"
import glob, os, subprocess, csv
d = sorted({os.path.dirname(f) for f in glob.glob('/kaggle/input/**/scores_e5_edit_test.jsonl', recursive=True)})
assert d, 'adicione a saída do notebook da entrega 4b em Add Input'
R = d[0]
E, N = 'e5_edit', 'e6_full'
CONFIGS = [  # nome, candidatos de, juízes (vazio = escolhidos na validação), forma
    ('A_todos_cand__juizes_escolhidos', '', '', 'soma'),
    ('B_cand_E5E6__juizes_E5E6_soma', f'{E},{N}', f'{E},{N}', 'soma'),
    ('C_cand_E5E6__juizes_escolhidos', f'{E},{N}', '', 'soma'),
    ('D_cand_E5__juizes_E5E6_soma', E, f'{E},{N}', 'soma'),
    ('E_cand_E6__juizes_E5E6_soma', N, f'{E},{N}', 'soma'),
    ('F_cand_E5E6__juiz_E5_media', f'{E},{N}', E, 'media'),
    ('G_cand_E5E6__juiz_E6_soma', f'{E},{N}', N, 'soma'),
]
resumo = []
for nome, cm, ju, kind in CONFIGS:
    out = f'/kaggle/working/ablacao/{nome}'
    cmd = f'python rerank2_entrega4.py --results {R} --out {out} --edit_models {E} --kind {kind}'
    cmd += f' --cand_models {cm}' if cm else ''
    cmd += f' --judges {ju}' if ju else ''
    print('$', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:] if r.returncode else '', flush=True)
    rows = list(csv.DictReader(open(f'{out}/tabela_rerank2.csv')))
    final = [x for x in rows if x['metodo'].startswith(('FIXO', 'ESCOLHIDO'))][0]
    orac = [x for x in rows if x['metodo'] == 'oráculo'][0]
    resumo.append({'config': nome, 'metodo': final['metodo'], 'val_EM': final['val_EM'], 'test_EM': final['test_EM'],
                   'ic95': final['ic95'], 'p_vs_e5_edit': final.get('p_vs_e5_edit'), 'p_vs_e6_full': final.get('p_vs_e6_full'),
                   'p_vs_e2_cont': final.get('p_vs_e2_cont'), 'oraculo_test': orac['test_EM']})
with open('/kaggle/working/ablacao/resumo_ablacao.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(resumo[0])); w.writeheader(); w.writerows(resumo)
for x in resumo:
    print(x)
"""),
    code("""
!cd /kaggle/working/ablacao && zip -qr /kaggle/working/resultados_ablacao_rerank.zip . && ls -lh /kaggle/working/resultados_ablacao_rerank.zip
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("rodar_kaggle_cpu_ablacao_rerank.ipynb", "w"), indent=1, ensure_ascii=False)
print("ok")
