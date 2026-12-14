# CodeT5 no cluster Apuana — passo a passo

## Atualização de 24/11/2026 (fazer antes de tudo)
O que mudou no código (registrado na seção 10 do protocolo):
- **Aquecimento de 1.000 passos** (`--warmup_steps 1000`), como no script oficial do CodeT5, no lugar de 10% do
  cronograma (que, com 50 épocas, daria ~5 épocas de aquecimento).
- **Score** grava `logp_total` (a nota da Eq. 2), `logp_mean`, `ntok` e `truncated`, e pontua sem truncar o alvo.
- **Retomada mais segura:** checkpoint gravado de forma atômica, estado dos geradores aleatórios salvo, e uma
  retomada com configuração diferente é recusada (em vez de misturar versões).
- **Código congelado por submissão:** o `5_submeter.sh` copia `codet5_refine.py` para `snapshots/` e os jobs usam
  essa cópia. Editar o código depois não afeta treinos na fila nem reenfileirados.
- **Teste rápido** cobre tudo isso.

Para aplicar (os treinos que já começaram usam o aquecimento antigo e precisam recomeçar):
```
# no notebook, com a VPN: envia a pasta nova (sobrescreve os scripts, não apaga resultados)
rsync --bwlimit=1000 -azP codet5_refine tcr2@172.21.6.31:~
# no nó de acesso
cd ~/codet5_refine
bash 7_recomecar.sh        # cancela tr_/sc_ e apaga as saídas parciais (pede SIM); logs antigos vão para logs/antigos/
bash 6_tudo.sh             # pula a instalação, roda o teste rápido novo e, se passar, põe tudo na fila
```
Confira no log do treino a linha `aquecimento=1000` e, no fim do teste rápido, `SMOKE OK`.

## Acompanhar e analisar
- `bash andamento.sh`: fila, épocas e etapas prontas de cada execução, sem mostrar nenhuma métrica.
- `sbatch analise_tarefa.sbatch small` (ou `medium`): quando os 6 scores da tarefa existirem, roda a análise
  confirmatória, a robustez, prepara a anotação cega (só no small) e gera as figuras.

## Análise (pasta `analise/`)
Scripts da análise confirmatória, congelados em 24/11/2026 antes dos resultados. Ver `analise/README.md`.
Primeiro passo: `cd analise && bash testes/teste_pipeline.sh` (1 min, CPU, dados falsos).

## 0. Enviar o código e conectar
1. Ligue a **VPN do CIn**.
2. No seu notebook, descompacte o zip e envie a pasta:
   ```
   rsync --bwlimit=1000 -azP codet5_refine tcr2@172.21.6.31:~
   ```
3. Entre no nó de acesso:
   ```
   ssh tcr2@172.21.6.31
   cd ~/codet5_refine
   ```

## Atalho: tudo de uma vez (vira job na hora)
Depois de enviar a pasta, no nó de acesso:
```
tmux new -s apuana
cd ~/codet5_refine
bash 6_tudo.sh
```
Instala, roda o teste rápido e põe na fila o small e o medium. Os treinos só começam se o teste passar.
Pode perder a conexão: tudo continua. Para voltar: `tmux attach -t apuana`. Registro em `logs/tudo.log`.
Se o teste falhar, os treinos ficam parados com o motivo `DependencyNeverSatisfied`: cancele com
`scancel -u $USER` e me mande o log do teste.

## 1. Diagnóstico (1 min, no nó de acesso)
```
bash 0_diagnostico.sh
```
Gera `diagnostico.txt` (GPUs de cada partição, limites e QoS da sua conta). Me mande esse arquivo.

## 2. Instalação (uma vez, ~15 min, na partição interativa `install`)
```
tmux new -s apuana
srun -p install --qos=simple -c 8 --mem 32G --time 30:00 --pty bash
cd ~/codet5_refine
bash 1_instalar.sh
exit
```
Cria o ambiente em `~/envs/codet5` (módulo Python 3.10 + venv) e baixa CodeT5-base, CodeT5-small e
os dados (small e medium) para `~/hf_cache`. Os jobs rodam **offline** a partir desse cache.
A sessão `install` dura no máximo 30 min; se cair antes do fim, rode de novo: o que já foi baixado fica.

## 3. Teste rápido (~10 min, partição `short-simple`)
```
sbatch 2_smoke.sbatch
squeue -u $USER
cat logs/smoke_codet5_*.out
```
Só siga se a última linha for `SMOKE OK`.

## 4. Fila de hoje
```
bash 5_submeter.sh small     # 6 treinos em short-simple (até 2 dias) + 6 scores
bash 5_submeter.sh medium    # 6 treinos em long-simple (até 6 dias) + 6 scores
```
Acompanhar: `squeue -u $USER`, `tail -f logs/tr_small_<job>_1.out`,
`cat ~/scratch_local/codet5_runs/refine-small/training_log_e5_s42.csv`.
Cancelar: `scancel <job>`.

## Onde ficam as coisas
| O quê | Onde |
|---|---|
| Código, logs, resultados leves (CSV, predições, n-best, scores) | `~/codet5_refine` |
| Checkpoints | `~/scratch_local/codet5_runs/` (o Apuana não tem `$SCRATCH`) |

## Interrupções
O estado é salvo a cada época. Se o job for preemptado, ou se faltarem 15 min para o limite de tempo,
ele volta sozinho para a fila e continua da última época concluída; um treino já terminado não é refeito.
Se um job falhar por erro, rode de novo só aquele índice, por exemplo:
`sbatch -p short-simple --qos=simple --array=3 3_treino.sbatch runs_small.txt`
(medium: `sbatch -p long-simple --qos=simple --time=6-00:00:00 --array=3 3_treino.sbatch runs_medium.txt`).

## Trazer os resultados para o notebook
```
rsync --bwlimit=1000 -azP tcr2@172.21.6.31:~/codet5_refine/results ~/codet5_resultados
```
