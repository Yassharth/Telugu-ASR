#!/usr/bin/env bash
# Run Track M arms one after another on the one GPU: for each arm, train (unless zero-shot) and decode the test
# slice, then decode the dev slice. A failed arm is logged and the queue moves on.
#
#   bash tools/run_nemo_queue.sh zs r4 r16 ...                              # inside WSL
#   wsl -d Ubuntu-22.04 -- bash tools/run_nemo_queue.sh zs r4 r16 ...      # from Windows, in the repo directory
#
# Logs: runs/ablation/run_m_<arm>.log, runs/ablation/run_m_<arm>_dev.log, and runs/ablation/run_m_queue.log.
set -uo pipefail
cd "$(dirname "$0")/.."
Q=runs/ablation/run_m_queue.log
for arm in "$@"; do
  echo "[$(date '+%F %T')] $arm: test slice (train + decode)" | tee -a "$Q"
  if bash tools/run_nemo_wsl.sh "$arm" > "runs/ablation/run_m_${arm}.log" 2>&1; then
    echo "[$(date '+%F %T')] $arm: dev slice" | tee -a "$Q"
    bash tools/run_nemo_wsl.sh "$arm" --slice dev > "runs/ablation/run_m_${arm}_dev.log" 2>&1
    rc=$?   # capture first: the $(date) below would otherwise overwrite $? before it is printed
    echo "[$(date '+%F %T')] $arm: dev exit $rc" | tee -a "$Q"
  else
    rc=$?
    echo "[$(date '+%F %T')] $arm: FAILED (exit $rc), see runs/ablation/run_m_${arm}.log" | tee -a "$Q"
  fi
done
echo "[$(date '+%F %T')] queue finished" | tee -a "$Q"
