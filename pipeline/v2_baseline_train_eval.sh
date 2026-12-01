#!/usr/bin/env bash
# After baseline data: short VRAM test -> baseline training -> public-seed eval (n=50) -> diag eval (n=50,10) -> failure tables.
set -uo pipefail
source ~/vla_env.sh; cd ~/lightwheel_rby1_transfer; R=~/vla_lab_runs; L=$R/logs
until grep -q "ALL DONE" $L/baseline_data.log; do
  pgrep -f baseline_data.sh >/dev/null || { echo "$(date +%F_%T) data pipeline stopped before ALL DONE"; exit 1; }; sleep 60; done
[ -d ~/datasets/vla_lab/merged/RBY1-T1-T10-Oracle ] && grep -q MERGED $L/merge.log || { echo "no merged dataset"; exit 1; }
OUT=$R/smolvla_t1_t10; CK=$OUT/checkpoints/last/pretrained_model
if [ ! -e $OUT/DONE ]; then
  [ -d $OUT ] && [ ! -e $OUT/checkpoints/last ] && { echo "$OUT exists without checkpoint, not overwriting"; exit 1; }
  # Baseline = batch 16 x 25,000 steps (400k samples). Fallbacks keep the sample count and learning rate.
  smoke() { rm -rf $R/_smoke_train; env $1 python vla_lab/scripts/vram_monitor.py --out $R/vram_smoke_$2.csv -- ./vla_lab/train_smolvla.sh --output_dir $R/_smoke_train --steps=200 --save_checkpoint=false --batch_size=$3 > $L/train_smoke_$2.log 2>&1
    rm -rf $R/_smoke_train; grep -aE "step:200|PEAK|VRAM \{|OutOfMemory" $L/train_smoke_$2.log | tail -4
    grep -qa "step:200" $L/train_smoke_$2.log && ! grep -qa "OutOfMemoryError" $L/train_smoke_$2.log; }
  if [ -f $R/.batch_choice ]; then read TAG BS ST AMP < $R/.batch_choice
  elif smoke X=1 b16 16; then TAG=b16 BS=16 ST=25000 AMP=no
  elif smoke PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True b16exp 16; then TAG=b16exp BS=16 ST=25000 AMP=exp
  elif smoke ACCELERATE_MIXED_PRECISION=bf16 b16bf16 16; then TAG=b16bf16 BS=16 ST=25000 AMP=bf16
  elif smoke X=1 b8 8; then TAG=b8 BS=8 ST=50000 AMP=no
  else echo "SMOKE TRAIN FAILED for every setting"; exit 1; fi
  echo "$TAG $BS $ST $AMP" > $R/.batch_choice
  EXTRA=X=1; [ $AMP = exp ] && EXTRA=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; [ $AMP = bf16 ] && EXTRA=ACCELERATE_MIXED_PRECISION=bf16
  echo "$(date +%F_%T) train start setting=$TAG batch=$BS steps=$ST"
  LAST=$(printf %06d $ST)
  W=./vla_lab/train_smolvla.sh
  # Resume must not pass --policy.path (LeRobot would load smolvla_base and no training state), so it skips the wrapper.
  RES() { echo "./run_python.sh vla_lab/scripts/train_smolvla.py --max-vram-gb 7.0 -- --config_path=$1/checkpoints/last/pretrained_model/train_config.json --resume=true"; }
  if [ ! -f $R/.resume_tested ]; then
    rm -rf $R/_resume_test
    env $EXTRA $W --output_dir $R/_resume_test --batch_size=$BS --steps=10 --save_freq=10 --log_freq=5 > $L/resume_test_1.log 2>&1
    env $EXTRA $(RES $R/_resume_test) --steps=20 --save_freq=20 --log_freq=5 > $L/resume_test_2.log 2>&1
    [ -e $R/_resume_test/checkpoints/000020 ] && echo "resume test ok" || echo "RESUME TEST FAILED (training continues)"
    touch $R/.resume_tested; rm -rf $R/_resume_test
  fi
  for try in 1 2 3 4; do
    if [ -e $OUT/checkpoints/last ]; then
      echo "$(date +%F_%T) train resume try $try from $(readlink $OUT/checkpoints/last)"
      env $EXTRA python vla_lab/scripts/vram_monitor.py --out $R/vram_train_$try.csv -- $(RES $OUT) > $L/train_baseline_$try.log 2>&1
    else
      rm -rf $OUT
      env $EXTRA python vla_lab/scripts/vram_monitor.py --out $R/vram_train_$try.csv -- $W --output_dir $OUT --batch_size=$BS --steps=$ST --policy.scheduler_decay_steps=$ST > $L/train_baseline_$try.log 2>&1
    fi
    grep -aE "PEAK|VRAM \{|OutOfMemoryError" $L/train_baseline_$try.log | tail -3
    [ -e $OUT/checkpoints/$LAST ] && { touch $OUT/DONE; break; }
  done
  [ -e $OUT/DONE ] || { echo "TRAIN FAILED"; exit 1; }
fi
[ -d $CK ] || { echo "no checkpoint"; exit 1; }
for N in 50 10; do
  echo "$(date +%F_%T) diag eval n=$N"
  ./vla_lab/eval_smolvla.sh --policy-path $CK --output $R/diag_base_n$N --seeds-dir $R/diag_seeds --episodes 20 --n-action-steps $N --no-video > $L/diag_base_n$N.log 2>&1
done
for E in diag_base_n50 diag_base_n10; do
  ./run_python.sh vla_lab/scripts/failure_analysis.py --eval $R/$E > $L/fail_$E.log 2>&1
  ./run_python.sh $R/analysis/policy_error.py $R/$E > $L/err_$E.log 2>&1
done
echo "$(date +%F_%T) DIAG DONE"
echo "$(date +%F_%T) eval public n=50"
./vla_lab/eval_smolvla.sh --policy-path $CK --output $R/eval_base_n50 > $L/eval_base_n50.log 2>&1
for E in eval_base_n50; do
  ./run_python.sh vla_lab/scripts/failure_analysis.py --eval $R/$E > $L/fail_$E.log 2>&1
  ./run_python.sh $R/analysis/policy_error.py $R/$E > $L/err_$E.log 2>&1
done
echo "$(date +%F_%T) BASELINE DONE"
