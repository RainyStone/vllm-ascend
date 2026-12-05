#!/usr/bin/env bash
# Drive the dual-node ABBA sequence: rr_a -> lb_a -> lb_b -> rr_b.
#
# Required environment:
#   NODES    space-separated SSH targets for two nodes that share BENCH/RUNROOT
#            (e.g. NODES="node-a node-b"); each node needs passwordless ssh
#   BENCH    bench directory (same path on both nodes)
#   RUNROOT  run root (same shared path on both nodes)
# Usage: run_abba.sh SCENARIO
# Both nodes run the same arm concurrently; the script waits for every node's
# DONE marker before starting the next arm.
set -uo pipefail
SC=${1:?scenario}
NODES=${NODES:?set NODES to two space-separated ssh targets}
BENCH=${BENCH:?set BENCH}
RUNROOT=${RUNROOT:?set RUNROOT}
R=$RUNROOT/ablation_ladder/seven
for ap in "rr_a round_robin" "lb_a load_balance" "lb_b load_balance" "rr_b round_robin"; do
  set -- $ap; arm=$1; pol=$2
  echo "=== $SC/$arm start $(date '+%F %T')"
  for node in $NODES; do
    ssh "$node" "BENCH='$BENCH' RUNROOT='$RUNROOT' NODE_TAG='$node' bash '$BENCH/run_arm.sh' '$SC' '$arm' '$pol'" \
      > "/tmp/worker_${SC}_${arm}_${node//[^A-Za-z0-9_.-]/_}.log" 2>&1 &
  done
  wait
  for node in $NODES; do
    rc=$(ssh "$node" "cat '$R/$SC/${arm}_$node/RC' 2>/dev/null || echo missing")
    echo "  $node rc=$rc"
  done
done
echo "=== $SC ABBA done $(date '+%F %T')"