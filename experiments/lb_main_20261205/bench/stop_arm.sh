#!/usr/bin/env bash
# Stop the arm started by start_arm.sh and wait for device release.
set -euo pipefail
run_dir="${1:?run_dir}"
pid_file="$run_dir/server.pid"
if [ -f "$pid_file" ]; then
  pid="$(cat "$pid_file")"
  kill "$pid" 2>/dev/null || true
  # The exec'd vllm process group: kill children too, then wait.
  pkill -TERM -P "$pid" 2>/dev/null || true
  for i in $(seq 1 120); do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 5
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
    pkill -9 -f "vllm[ ]serve" 2>/dev/null || true
    pkill -9 -f 'VLLM[:]:' 2>/dev/null || true
  fi
fi
sleep 30
pgrep -f "vllm[ ]serve" >/dev/null && echo "WARN: vllm still running" || echo "STOPPED"
