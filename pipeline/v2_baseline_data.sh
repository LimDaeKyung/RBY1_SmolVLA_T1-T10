#!/usr/bin/env bash
# Two collection lanes. Lane A: T5(already running),T6,T7,T8. Lane B: T10,T9. collect->export->validate->drop PNG.
set -uo pipefail
source ~/vla_env.sh; cd ~/lightwheel_rby1_transfer
D=~/datasets/vla_lab; L=~/vla_lab_runs/logs
now() { date +%F_%T; }
need() { local n=$1; for k in $(seq 1 180); do local f=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9); [ "$f" -ge "$n" ] && return 0; sleep 60; done; echo "STOP: disk below ${n}GB"; return 1; }
one() {
  local T=$1 gb=$2
  need $((gb+20)) || return 1
  echo "$(now) $T collect start (v2)"
  for try in 1 2 3; do
    while pgrep -f "collect_oracle.py --task $T " >/dev/null; do sleep 20; done
    grep -q '"saved": 50' $D/$T/oracle_raw/oracle_summary.json 2>/dev/null && break
    ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --seed-start 0 > $L/collect_${T}_v2_$try.log 2>&1
  done
  grep -q '"saved": 50' $D/$T/oracle_raw/oracle_summary.json || { echo "$(now) $T COLLECT FAILED"; return 1; }
  ./export_dataset.sh --output $D/$T/oracle --format rby1 --validate > $L/export_$T.log 2>&1
  if python3 -c "
import json,sys
v=json.load(open('$D/$T/validation.json'))
sys.exit(0 if v['episodes']==50 and v['numeric_arrays_exact_to_raw'] and v['all_video_frame_counts_match'] else 1)"
  then rm -rf $D/$T/oracle_raw/episode-*/first_person $D/$T/oracle_raw/episode-*/left_hand $D/$T/oracle_raw/episode-*/right_hand; echo "$(now) $T exported, PNG removed"
  else echo "$(now) $T EXPORT/VALIDATION FAILED (raw kept)"; return 1; fi
}
( one T5 20; one T6 11; one T7 32; one T8 15 ) & A=$!
( one T10 32; one T9 26 ) & B=$!
wait $A $B
while pgrep -f "export_dataset.py" >/dev/null; do sleep 30; done; sleep 60   # T4 export started by the old script
for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do [ -f $D/$T/validation.json ] || { echo "no validation $T, not merging"; exit 1; }; done
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $D/T{1,2,3,4,5,6,7,8,9,10}/oracle --output $D/merged/RBY1-T1-T10-Oracle > $L/merge.log 2>&1
grep -E "MERGED" $L/merge.log || { echo "MERGE FAILED"; exit 1; }
./run_python.sh vla_lab/scripts/summarize_dataset.py --root $D/merged/RBY1-T1-T10-Oracle > $L/summary.log 2>&1; tail -12 $L/summary.log
for T in T1 T4 T7 T9 T10; do timeout 1500 ./replay_dataset.sh --root $D/$T/oracle --episode 0 --mode action --headless > $L/replay_$T.log 2>&1; echo "replay $T: $(grep -ao 'replayed_success_original": [a-z]*' $L/replay_$T.log || echo NO_RESULT)"; done
./run_python.sh ~/vla_lab_runs/analysis/oracle_margin.py T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 > $L/oracle_margin.log 2>&1
echo "$(now) ALL DONE"
