#!/usr/bin/env bash
# The hold measured two ways on ONE card, to explain why SGLang runs showed about 30 W and the
# synthetic load about 17 W on different cards:
#   A. synthetic bursts, nothing else on the GPU               (hold_check.py)
#   B. synthetic bursts while an idle SGLang server is loaded  (hold_check.py, second process)
#   C. SGLang pause sweep, RAG-shaped requests, traced         (same as run_gaps.sh decay-rag)
#   D. the same sweep with CUDA_DISABLE_PERF_BOOST=1 on the server (shorter)
#   bash run_hold_same_card.sh > same_card.log 2>&1
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
PORT=30000
TRACE=0.02
SERVER_FLAGS="--model-path $MODEL --dtype bfloat16 --port $PORT --schedule-policy fcfs
              --page-size 1 --chunked-prefill-size 8192"
SERVER_PID=""
trap '[ -n "$SERVER_PID" ] && kill $SERVER_PID 2>/dev/null || true' EXIT

start_server() {
    python -m sglang.launch_server $SERVER_FLAGS > "server_$(date +%H%M%S).log" 2>&1 &
    SERVER_PID=$!
    until curl -sf "localhost:$PORT/health_generate" > /dev/null; do
        kill -0 $SERVER_PID 2>/dev/null || { echo "server died while loading, see server_*.log"; exit 1; }
        sleep 5
    done
    sleep 30
}
stop_server() { kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true; SERVER_PID=""; sleep 15; }
measure_idle() { local out; out=$(python harness.py idle); echo "$out" >&2; awk '/^idle:/ {print $2}' <<< "$out"; }
sweep() { python harness.py sweep --url "http://localhost:$PORT" "$@"; }

date
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit,memory.total --format=csv

echo "== A. synthetic bursts, GPU otherwise empty == $(date +%H:%M:%S)"
python hold_check.py --out hold_A_synthetic_alone.json | tail -3

echo "== server up == $(date +%H:%M:%S)"
start_server
python harness.py check --url "http://localhost:$PORT" --modes miss,hit --L 8192
W=$(measure_idle)
echo "idle with server loaded: $W W"
nvidia-smi --query-gpu=memory.used,clocks.sm,power.draw --format=csv,noheader

echo "== B. synthetic bursts with the idle server loaded == $(date +%H:%M:%S)"
python hold_check.py --out hold_B_synthetic_with_server.json | tail -3

echo "== C. SGLang pause sweep == $(date +%H:%M:%S)"
sweep --csv results_same_card.csv --modes hit --L 5440 --out 21 --think 0,0.1,0.25,0.5,1,2,5 --repeats 3 \
    --min-requests 10 --tag decay-rag --idle-watts "$W" --trace "$TRACE"
echo "C_DONE $(date +%H:%M:%S)"
stop_server

echo "== D. server with CUDA_DISABLE_PERF_BOOST=1 == $(date +%H:%M:%S)"
export CUDA_DISABLE_PERF_BOOST=1
start_server
W2=$(measure_idle)
echo "idle with server loaded, boost disabled: $W2 W"
nvidia-smi --query-gpu=memory.used,clocks.sm,power.draw --format=csv,noheader
sweep --csv results_same_card_noboost.csv --modes hit --L 5440 --out 21 --think 0,0.5,1,2,5 --repeats 3 \
    --min-requests 10 --tag decay-rag --idle-watts "$W2" --trace "$TRACE"
unset CUDA_DISABLE_PERF_BOOST
stop_server
echo "ALL_DONE $(date +%H:%M:%S)"
