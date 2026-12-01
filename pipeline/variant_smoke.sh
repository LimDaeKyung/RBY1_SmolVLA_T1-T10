#!/usr/bin/env bash
# Sim smoke test of the oracle variants, only while at most one baseline collector runs and GPU memory is free.
source ~/vla_env.sh; cd ~/lightwheel_rby1_transfer; D=~/datasets/vla_lab/_varsmoke; L=~/vla_lab_runs/logs/varsmoke; mkdir -p $L
free_ok() { [ "$(ps -eo args | grep -cE '^[^ ]*python .*collect_oracle.py --task')" -le 1 ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 3700 ] && ! ps -eo args | grep -qE '^[^ ]*python .*(train_smolvla|eval_smolvla)\.py'; }
run() { local V=$1 T=$2 N=$3; local out=$D/${T}_$V; for k in $(seq 1 720); do free_ok && break; sleep 30; done; free_ok || { echo "NOWINDOW $V $T"; return; }
  timeout 1200 ./vla_lab/collect_variant.sh --variant $V --task $T --num-demos $N --max-attempts $((N+2)) --seed-start 1000 --output $out > $L/${V}_$T.log 2>&1
  echo "$V $T: $(grep -aE '^\[T' $L/${V}_$T.log | cut -c1-110 | tr '\n' ';')"; grep -aE "Traceback|Error:" $L/${V}_$T.log | grep -v "omni\.\(ext\|graph\|kit.test\)" | tail -2; }
run B1 T3 2; run B2 T1 2; run B2 T3 2; run A T4 1; run A T2 1; run B1 T4 1; run B2 T10 1; run B1 T9 1
for X in T1_B2 T3_B1; do ./export_dataset.sh --output $D/$X --format rby1 --validate > $L/export_$X.log 2>&1; echo "export $X: $(grep -E 'numeric_arrays|episodes"' $L/export_$X.log | tr -d '\n')"; tail -1 $L/export_$X.log | cut -c1-160; done
echo SMOKE FINISHED
