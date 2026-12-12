#!/usr/bin/env bash
set -euo pipefail
cd /home/chris/Escritorio/ai/research/projects/ramem
run_dir=reports/metrics/e06-gpu
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/reports/metrics/e06-gpu/runtime:$PWD/reports/metrics/e06-gpu/score-runtime:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export RAMEM_RELEASE_CANDIDATE_FROZEN=yes
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_HOME="$PWD/.cache/huggingface"
config="$run_dir/frozen.yaml"
runner=scripts/evaluate/memory_benchmark.py
py=.venv/bin/python
cli=.venv/bin/ramem
status() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$run_dir/status.log"; }
trap 'status "FAILED line $LINENO exit $?"' ERR
status "GPU retrieval smoke"
"$py" "$run_dir/gpu_smoke.py" "$config" retrieval > "$run_dir/gpu-retrieval-smoke.log" 2>&1
for dataset in locomo longmemeval; do
    if [[ -f "$run_dir/$dataset-retrieval-scored.json" ]]; then
        status "reuse verified retrieval $dataset"
        continue
    fi
    status "retrieval $dataset"
    config="$run_dir/batch8.yaml"
    cases="data/interim/$dataset/cases.jsonl"
    "$cli" benchmark --config "$config" --dataset "$cases" --all-modes \
        --checkpoint "$run_dir/$dataset-retrieval.checkpoint.json" \
        --output "$run_dir/$dataset-retrieval.json" \
        --predictions "$run_dir/$dataset-retrieval.jsonl" > "$run_dir/$dataset-retrieval.log" 2>&1
    status "repeat hybrid $dataset"
    "$cli" benchmark --config "$config" --dataset "$cases" --mode hybrid \
        --checkpoint "$run_dir/$dataset-repeat.checkpoint.json" \
        --predictions "$run_dir/$dataset-repeat.jsonl" > "$run_dir/$dataset-repeat.log" 2>&1
    "$py" "$runner" score --cases "$cases" --retrieval "$run_dir/$dataset-retrieval.jsonl" \
        --repeat-retrieval "$run_dir/$dataset-repeat.jsonl" --output "$run_dir/$dataset-retrieval-scored.json"
done
status "GPU generation smoke"
config="$run_dir/batch8.yaml"
"$py" "$run_dir/gpu_smoke.py" "$config" > "$run_dir/gpu-generation-smoke.log" 2>&1
grep -E 'offloaded [1-9][0-9]*/[1-9][0-9]* layers' "$run_dir/gpu-generation-smoke.log"
for condition in none bm25 dense hybrid oracle; do
    status "generation locomo $condition"
    "$py" "$runner" answer data/interim/locomo/cases.jsonl --config "$config" \
        --condition "$condition" --output "$run_dir/locomo-answers-$condition.jsonl" \
        > "$run_dir/locomo-answers-$condition.log" 2>&1
done
status "score locomo"
"$py" "$runner" score --cases data/interim/locomo/cases.jsonl \
    --retrieval "$run_dir/locomo-retrieval.jsonl" --repeat-retrieval "$run_dir/locomo-repeat.jsonl" \
    --answers "$run_dir"/locomo-answers-*.jsonl --output "$run_dir/locomo-scored.json"
status "COMPLETE"
