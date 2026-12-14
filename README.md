# Planos de edição e reranqueamento por dois juízes no refinamento de código com CodeT5

Projeto da disciplina de Deep Learning (CIn/UFPE, prof. Cleber Zanchettin) · Thiago Conte Rocha (tcr2@cin.ufpe.br)

O trabalho replica o CodeT5-base na tarefa de refinamento de código do CodeXGLUE (conjuntos *small* e *medium*) e propõe
duas mudanças: o **plano de edição** (o modelo gera a lista de edições antes do código) e o **reranqueamento por dois
juízes** (soma das log-probabilidades de um modelo com plano e de um modelo de saída normal sobre a união dos seus
candidatos). A avaliação final seguiu um protocolo pré-registrado em 23/11/2026, com três sementes novas (42, 7 e 2026).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `relatorio/` | Relatório final em LaTeX (`entrega_final.tex`) e figuras em PDF |
| `confirmatorio/codet5_refine/` | Código da fase confirmatória: treino, geração de candidatos e pontuação (`codet5_refine.py`), scripts do cluster Apuana e análise pré-registrada (`analise/`) |
| `protocolo/` | Protocolo pré-registrado com o registro de desvios (`PROTOCOLO_PRE_REGISTRO.md`) e o registro de todas as execuções, inclusive as interrompidas (`registro_execucoes.csv`) |
| `resultados/analise/` | Saídas da análise confirmatória: hipóteses, robustez, vazamento, análise qualitativa revelada, predições de cada sistema e figuras |
| `resultados/treinos/` | Curvas de treino por época, métricas de teste e configuração de cada execução (E5 e E6, três sementes, *small* e *medium*) |
| `qualitativa/` | Planilhas da anotação cega preenchidas (*small* e *medium*) e planilhas de verificação do autor |
| `desenvolvimento/` | Fase de desenvolvimento (semente 1234): código da replicação E0–E4, da análise de erros, de E5/E6 e do reranqueamento, com resultados e predições. Ver `desenvolvimento/LEIA-ME.md` |
| `slides/` | Script que gera os gráficos da apresentação a partir de `resultados/analise/` |

As fases são separadas como no relatório. **Desenvolvimento:** experimentos com a semente 1234, que orientaram o método
e consultaram o conjunto de teste. **Confirmatório:** hipóteses H1–H5 (*small*) e H1m–H3m (*medium*), testadas com o
código de análise congelado antes dos resultados (`confirmatorio/codet5_refine/analise/CONGELADO.sha256`).

## Onde está cada resultado do relatório

| No relatório | Arquivo |
|---|---|
| Hipóteses H1–H5 e H1m–H3m (diferenças, IC 95%, p de Holm, regra do sinal) | `resultados/analise/saida_small/resultados.json` e `relatorio.md`; idem em `saida_medium/` |
| EM de cada sistema por semente | `resultados/analise/saida_*/metricas_por_semente.csv` |
| Robustez: avaliador oficial do CodeT5, EM por tipo de correção, sem duplicados | `resultados/analise/saida_*/robustez.json` e `robustez.md` |
| Duplicados treino → teste | `resultados/analise/vazamento_small.json`, `vazamento_medium.json` |
| Análise qualitativa cega | `resultados/analise/saida_*/qualitativa/qualitativa.json` e `qualitativa/*.xlsx` |
| Curvas de validação por época | `resultados/treinos/refine-*/training_log_*.csv` |
| Figuras | `resultados/analise/figuras/`, geradas por `confirmatorio/codet5_refine/analise/figuras.py` |
| Replicação e desenvolvimento (E0–E4, E5 e E6 com semente 1234) | `desenvolvimento/` e as linhas da fase de desenvolvimento em `protocolo/registro_execucoes.csv` |

## Como reproduzir a fase confirmatória

O passo a passo completo está em `confirmatorio/codet5_refine/LEIA-ME.md`. Em resumo, no cluster (Slurm):

```
bash 1_instalar.sh            # ambiente Python 3.10, CodeT5-base e dados do CodeXGLUE em cache local
sbatch 2_smoke.sbatch         # teste rápido; deve terminar em SMOKE OK
bash 5_submeter.sh small      # 6 treinos (E5 e E6 × sementes 42, 7, 2026) e os scores dos candidatos
bash 5_submeter.sh medium
sbatch analise_tarefa.sbatch small    # análise confirmatória, robustez e figuras
sbatch analise_tarefa.sbatch medium
```

A análise roda em CPU e tem um teste com dados sintéticos: `cd analise && bash testes/teste_pipeline.sh`
(deve terminar em `TESTES OK`). O `confirmatorio.py` confere os hashes de `CONGELADO.sha256` e informa no topo do
relatório gerado se o código é idêntico ao congelado.

Configuração: AdamW, taxa 5e-5 com aquecimento de 1.000 passos e decaimento linear, lote efetivo 32, até 50 épocas com
parada antecipada (paciência 5), bf16, *beam search* com 10 feixes e 10 candidatos por modelo.

Para rerodar só a análise, sem retreinar, são necessários os candidatos (`nbest_*.jsonl`) e as notas de cada modelo, gravados pelos scripts em `results/refine-*/`.

Os checkpoints dos modelos (vários GB) não estão incluídos: são regenerados pelos scripts. O dataset é baixado do
CodeXGLUE na instalação.
