#!/bin/zsh
# Qualification checklist on a research server for one build (:18000, never :8000): OpenAI + Anthropic API, streaming,
# tool calling, MTP active, prefix cache hit, temperature-0 determinism, image input. Exit status 3 or 1 = a check failed.
#   benchmarks/qual/qualify.sh <label>        result: results/raw/<label>.checklist.jsonl
exec ${0:A:h}/../queue.sh ${1:?label} checklist
