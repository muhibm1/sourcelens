#!/usr/bin/env bash
# Reranker latency against quality, chunker `fixed`, dev gold set. Each run writes its own report.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { name="$1"; shift; echo "== $name"; marginalia eval --gold gold/dev.jsonl --strategy fixed "$@" 2>&1 | grep -v -i "warn\|%\|it/s" | grep -E "^(fixed|reranked|report)"; latest=$(ls -t reports/dev-*.json | head -1); cp "$latest" "reports/latency/$name.json"; }
run jina-turbo-k20 --rerank-model jinaai/jina-reranker-v1-turbo-en
run minilm-l12-k20 --rerank-model Xenova/ms-marco-MiniLM-L-12-v2
run bge-base-k20-600chars --rerank-chars 600
run bge-v2-m3-int8-k20 --rerank-model BAAI/bge-reranker-v2-m3-int8
run bge-v2-m3-int8-k10 --rerank-model BAAI/bge-reranker-v2-m3-int8 --rerank-k 10
