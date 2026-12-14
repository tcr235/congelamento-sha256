#!/bin/bash
# Roda no nó de acesso (slurm-client1). Gera diagnostico.txt com o que ainda não sabemos do cluster.
# Uso: bash 0_diagnostico.sh
cd "$(dirname "$0")"
OUT=diagnostico.txt
{
echo "=== data / usuário / host"; date; whoami; hostname
echo; echo "=== armazenamento"
echo "HOME=$HOME"; echo "SCRATCH=$SCRATCH"; df -h "$HOME" ${SCRATCH:+"$SCRATCH"} 2>&1
echo; echo "=== partições"; sinfo -s 2>&1
echo; echo "=== GPUs por nó"; sinfo -N -O "nodelist:20,partition:16,gres:40,features:30,statecompact:8,memory:10" 2>&1
echo; echo "=== limites das partições"
scontrol show partition 2>&1 | grep -E "PartitionName|MaxTime|PreemptMode|QoS|AllowQos|TRES"
echo; echo "=== minha conta / QoS"
sacctmgr -n -P show assoc user="$USER" format=account,partition,qos,maxtres,maxjobs,maxsubmit 2>&1
sacctmgr -n -P show qos format=name,priority,maxwall,maxtrespu,maxjobspu,preempt 2>&1 | head -20
echo; echo "=== fila agora"; squeue -h -o "%P %T %b" 2>&1 | sort | uniq -c | sort -rn | head -20
echo; echo "=== módulos Python"; module avail 2>&1 | grep -i python | head
} > "$OUT" 2>&1
echo "Pronto: $(pwd)/$OUT  (me mande esse arquivo)"
