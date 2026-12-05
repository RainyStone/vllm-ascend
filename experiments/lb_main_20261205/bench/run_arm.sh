#!/usr/bin/env bash
# Run one measurement arm (server + client) on the local node.
#
# Required environment:
#   BENCH    directory containing this script (launch_server.py, run_serving.py, configs)
#   RUNROOT  directory holding the generated datasets and arm outputs
# Optional:
#   PYTHON_BIN   python interpreter (default: python)
#   NODE_TAG     label used in the output directory (default: short hostname)
#
# Usage: run_arm.sh SCENARIO ARM POLICY
#   SCENARIO ∈ sh221k hq245k hq221k_i8 sh254k_bf16 sh254k_i8idx sh442k
#   ARM      arbitrary label, e.g. rr_a / lb_a / lb_b / rr_b
#   POLICY   round_robin | load_balance
set -uo pipefail
SC=${1:?scenario}; ARM=${2:?arm}; POL=${3:?policy}
BENCH=${BENCH:?set BENCH to the bench directory}
RUNROOT=${RUNROOT:?set RUNROOT to the run root holding datasets}
NODE_TAG=${NODE_TAG:-$(hostname -s)}
R=$RUNROOT/ablation_ladder/seven
D=$R/$SC/${ARM}_${NODE_TAG}
rm -rf "$D"; mkdir -p "$D"; cd "$D" || exit 1
case "$SC" in
  sh221k)      CFG=$BENCH/server_config_256k_kv97_out384.json;  PCP=8;  RPR=8; ML=262144; OUT=384; WARM=64; WIN=240; CASE=single_hot_221k;    DATA=$RUNROOT/data/sh221k;  H=256;;
  hq245k)      CFG=$BENCH/server_config_pcp16_320k_idxbf16.json; PCP=16; RPR=4; ML=274432; OUT=640; WARM=64; WIN=384; CASE=hot_quarter_245k;  DATA=$RUNROOT/data/hq245k;  H=512;;
  hq221k_i8)   CFG=$BENCH/server_config_221k_int8.json;          PCP=8;  RPR=4; ML=262144; OUT=640; WARM=64; WIN=384; CASE=hot_quarter_221k;  DATA=$RUNROOT/data/hq221k_i8; H=256;;
  sh254k_bf16) CFG=$BENCH/server_config_pcp16_320k_idxbf16.json; PCP=16; RPR=4; ML=274432; OUT=640; WARM=64; WIN=384; CASE=single_hot_254k;   DATA=$RUNROOT/data/sh254k_bf16; H=512;;
  sh254k_i8idx)CFG=$BENCH/server_config_pcp16_320k_idxfp8.json;  PCP=16; RPR=4; ML=274432; OUT=640; WARM=64; WIN=384; CASE=single_hot_254k;   DATA=$RUNROOT/data/sh254k_i8idx; H=512;;
  sh442k)      CFG=$BENCH/server_config_kv97_long452608_c8.json; PCP=8;  RPR=2; ML=462848; OUT=640; WARM=64; WIN=384; CASE=single_hot_442k;   DATA=$RUNROOT/data/sh442k;  H=256;;
  *) echo "unknown scenario $SC" >&2; exit 2;;
esac
export HCCL_BUFFSIZE=$H HCCL_BUFFSIZE_EP=$H BENCH_VLLM_VERSION=0.34.1
nohup bash "$BENCH/serve.sh" "$POL" perf --factor 1.5 --config "$CFG" --requests-per-rank "$RPR" --run-dir "$D" > "$D/server.log" 2>&1 < /dev/null &
echo $! > "$D/server.pid"
READY=0
for i in $(seq 1 360); do
  kill -0 "$(cat "$D/server.pid")" 2>/dev/null || { echo "SERVER_DIED" >> "$D/driver.err"; break; }
  if curl -fsS --max-time 5 http://127.0.0.1:50001/v1/models 2>/dev/null | grep -q '"id":"glm52"'; then READY=1; break; fi
  sleep 5
done
RC=1
if [ "$READY" -eq 1 ]; then
  ( cd "$BENCH" && "${PYTHON_BIN:-python}" run_serving.py --base-url http://127.0.0.1:50001 --model glm52 \
      --policy "$POL" --factor 1.5 --case "$CASE" --pcp "$PCP" --requests-per-rank "$RPR" \
      --max-model-len "$ML" --prefix-cache-hit-ratio 0.99 --prefix-cache-block-size 128 \
      --shared-long-prefix --dataset-dir "$DATA" --server-manifest "$D/launch.json" \
      --output-tokens "$OUT" --warmup-tokens "$WARM" --window-tokens "$WIN" \
      --warmup-rounds 1 --repeats 3 --out "$D/results/$CASE" > "$D/client.log" 2>&1 )
  RC=$?
fi
bash "$BENCH/stop_arm.sh" "$D" >/dev/null 2>&1 || true
echo "$RC" > "$D/RC"
touch "$D/DONE"