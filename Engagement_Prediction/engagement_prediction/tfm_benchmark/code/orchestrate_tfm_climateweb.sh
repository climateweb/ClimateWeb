#!/bin/bash -l
# orchestrate_tfm_climateweb.sh — runs on the HoreKa LOGIN node under nohup
# (thesis CLAUDE.md: never build VPS-side wait-then-act pipelines; VPS only monitors).
#
# Phases:
#   0  wait for env + TabFM weights (.complete marker from fetch script)
#   0.5 GPU smoke on dev (ctx=1k, 1 seed, val 2k) — abort if it fails
#   1  TabFM 50k final: 5 × 1-seed dev jobs (ladder rule: split-to-fit-1h);
#      fallback accelerated-h100 -t 01:30:00 on TIMEOUT/FAIL or >90 min pending
#   2  TabFM importance (ctx=10k, Run-E protocol): resumable dev jobs until done
#   3  merge 50k seed slices → tabfm_final_test_50k_merged.csv + agg
#
# Run:  nohup bash $WS/code/orchestrate_tfm_climateweb.sh > $WS/orchestrator.log 2>&1 &
set -uo pipefail

WS=${WS:-/hkfs/work/workspace/scratch/${USER}-climateweb}
export WS
SB=$WS/code/run_tfm_horeka.sbatch
RES=$WS/results_h100
cd "$WS"
module load compiler/gnu/14 devel/cuda/12.9 2>/dev/null || true

log() { echo "[orch $(date +%H:%M:%S)] $*"; }

job_state() {  # terminal state or empty while running/pending
  sacct -j "$1" --format=State -n -X 2>/dev/null | awk '{print $1}' | head -1
}

submit_and_wait() {  # $1=extra sbatch args (string), rest = script args → echoes final state
  local extra="$1"; shift
  local jid
  jid=$(sbatch --parsable --export=ALL $extra "$SB" "$@") || { echo SUBMIT_FAIL; return; }
  log "submitted job $jid ($extra | $*)" >&2
  local t_sub=$(date +%s) state=""
  while true; do
    sleep 60
    state=$(job_state "$jid")
    case "$state" in
      COMPLETED|FAILED|TIMEOUT|CANCELLED|OUT_OF_ME*|NODE_FAIL) break ;;
    esac
    # dev-queue drain guard: pending >90 min → cancel, let caller fall back
    if [ $(( $(date +%s) - t_sub )) -gt 5400 ] && squeue -j "$jid" -h -t PD 2>/dev/null | grep -q .; then
      scancel "$jid"; state="PENDING_TOO_LONG"; break
    fi
  done
  log "job $jid → $state" >&2
  echo "$state"
}

# ── Phase 0: prerequisites ────────────────────────────────────────────────
log "waiting for env + weights"
until [ -x "$WS/env/bin/python" ] && grep -q "\[setup\].*done" "$WS/setup.log" 2>/dev/null; do sleep 60; done
log "env ready"
until [ -f "$WS/tabfm_weights/.complete" ]; do sleep 60; done
log "weights ready"

# ── Phase 0.5: GPU smoke ──────────────────────────────────────────────────
if [ ! -f "$RES/.smoke_ok" ]; then
  st=$(submit_and_wait "-t 00:20:00" --model tabfm --contexts 1000 --seeds 1 --eval val --eval-n 2000)
  if [ "$st" != "COMPLETED" ]; then
    st=$(submit_and_wait "-p accelerated-h100 -t 00:20:00" --model tabfm --contexts 1000 --seeds 1 --eval val --eval-n 2000)
    [ "$st" != "COMPLETED" ] && { log "SMOKE FAILED twice — aborting"; exit 1; }
  fi
  touch "$RES/.smoke_ok"
fi
log "smoke OK"

# ── Phase 1: 50k final, EVAL-SPLIT to fit the dev wall ───────────────────
# Measured 2026-07-19: a 50k seed over the full 316k test set needs ~76 min on
# H100 (predict is FLOP-bound per query; batch size doesn't help, jobs 4907125/
# 4907170 both hit the 1h wall) and the backfill lane drew an 8h Priority wait.
# Fix (thesis split-to-fit rule): score each seed's test set in 2 contiguous
# halves (~40 min each — under the dev wall, near-zero queue) and recombine
# losslessly via merge_slices.py. Seeds 0,1 already ran un-split (kept as-is);
# slice reconstruction is bit-identical to a full-eval run.
for s in 2 3 4; do
  f="$RES/tabfm_final_test_s${s}_raw.csv"
  if [ -f "$f" ]; then log "seed $s already reconstructed"; continue; fi
  for k in 0 1; do
    sf="$RES/tabfm_slice_s${s}_k${k}of2.csv"
    if [ -f "$sf" ]; then log "seed $s slice $k already done"; continue; fi
    st=$(submit_and_wait "" --model tabfm --contexts 50000 --seed-start "$s" --seeds 1 --final --eval-slice "$k/2")
    if [ "$st" != "COMPLETED" ]; then
      log "seed $s slice $k dev → $st; fallback accelerated-h100 1:00"
      st=$(submit_and_wait "-p accelerated-h100 -t 01:00:00" --model tabfm --contexts 50000 --seed-start "$s" --seeds 1 --final --eval-slice "$k/2")
      [ "$st" != "COMPLETED" ] && log "seed $s slice $k FAILED twice — seed will stay unmerged"
    fi
  done
  if [ -f "$RES/tabfm_slice_s${s}_k0of2.csv" ] && [ -f "$RES/tabfm_slice_s${s}_k1of2.csv" ]; then
    TFM_RESULTS="$RES" "$WS/env/bin/python" "$WS/code/merge_slices.py" "$s" && log "seed $s reconstructed"
  fi
done
log "phase 1 (50k) finished"

# ── Phase 2: importance, resumable until final json exists ───────────────
iter=0
while [ ! -f "$RES/tabfm_importance.json" ] && [ $iter -lt 12 ]; do
  iter=$((iter+1))
  log "importance iteration $iter"
  st=$(IMP_TIME_BUDGET=2700 submit_and_wait "" --model tabfm --context 10000 --importance --imp-eval-n 15000 --imp-repeats 3)
  if [ "$st" != "COMPLETED" ] && [ "$st" != "TIMEOUT" ]; then
    log "importance iter $iter → $st; one accelerated-h100 fallback"
    IMP_TIME_BUDGET=4800 submit_and_wait "-p accelerated-h100 -t 01:30:00" --model tabfm --context 10000 --importance --imp-eval-n 15000 --imp-repeats 3 >/dev/null
  fi
done
[ -f "$RES/tabfm_importance.json" ] && log "importance COMPLETE" || log "importance INCOMPLETE after $iter iterations"

# ── Phase 3: merge 50k slices ────────────────────────────────────────────
"$WS/env/bin/python" - <<'PY'
import glob, os, pandas as pd
res = os.path.join(os.environ["WS"], "results_h100")
fs = sorted(glob.glob(res + "/tabfm_final_test*_raw.csv"))
fs = [f for f in fs if "merged" not in f]
if fs:
    df = pd.concat([pd.read_csv(f) for f in fs]).query("context == 50000").sort_values("seed")
    df.to_csv(res + "/tabfm_final_test_50k_merged.csv", index=False)
    agg = df.groupby("context").agg(rmsle_mean=("rmsle","mean"), rmsle_std=("rmsle","std"),
                                    mae_mean=("mae","mean"), mae_std=("mae","std"), n_seeds=("seed","count"))
    agg.to_csv(res + "/tabfm_final_test_50k_agg.csv")
    print(agg.to_string())
PY
touch "$WS/ORCHESTRATION_DONE"
log "ALL DONE"
