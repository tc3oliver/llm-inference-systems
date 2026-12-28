# Server commands: v0.33.0 baseline and stack13

The commands behind F26, taken from the recorded start of each server. Changed for this page: the path of the checkpoint, the port, the container
name and the key file are placeholders, the kernel caches are one mount in place of four, and `FLYDSL_RUNTIME_CACHE_DIR` (a path inside that cache),
CPU pinning, group ids, the usage-statistics switch and the mounts of the measurement scripts, their data and output are left out. The shortened
commands themselves were not run.

Placeholders: `MODEL_DIR` is `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision `1589ebaa`. `GPU_DEVICES` is `--device /dev/kfd` and the
`--device /dev/dri/...` pair of each of four MI300X on one NUMA node. `CACHE_DIR` is an empty directory, one per image. `KEY_FILE` holds
`VLLM_API_KEY=...`. The commands are for bash; zsh does not split `$GPU_DEVICES`.

## v0.33.0 (start 20261224T025518Z, `concurrency.csv`)

Image digest: `vllm/vllm-openai-rocm@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba`

```
docker run -d --name v0330 --ipc host --memory 400g --ulimit memlock=-1 --security-opt seccomp=unconfined $GPU_DEVICES \
  -p 127.0.0.1:8000:8000 --env-file $KEY_FILE -v $MODEL_DIR:/model:ro -v $CACHE_DIR:/root/.cache \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e OMP_NUM_THREADS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e AITER_TRITON_LOG_LEVEL=ERROR -e HF_HUB_OFFLINE=1 \
  --entrypoint vllm vllm/vllm-openai-rocm:v0.33.0 serve /model --served-model-name dsv41 \
  --tensor-parallel-size 4 --gpu-memory-utilization 0.9 --max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --moe-backend aiter --language-model-only --engram-config '{"cpu_offload":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice
```

The first-token times of v0.33.0 (`latency.csv`) are from another start, 20261223T085936Z, without `OMP_NUM_THREADS=1` (column `omp1`). Its
full command is not included.

## stack13 (start `s13`, `steady-load.csv` and `lone-ttft.csv`)

The image is a local build and is not published: a vLLM nightly with the patches listed in [data/README.md](../data/README.md) and F22 to F24. So readers
can check the settings but cannot repeat this arm. The release image knows `--monokernel` and adaptive verification, but not
`VLLM_DSV41_GFX942_PREFILL_WS`; this command was not tried on it, and at TP4 on 192 GB
`--monokernel` does not fit without the patches named in the [README](../README.md).

```
docker run -d --name stack13 --ipc host --memory 400g --ulimit memlock=-1 --security-opt seccomp=unconfined $GPU_DEVICES \
  -p 127.0.0.1:8000:8000 --env-file $KEY_FILE -v $MODEL_DIR:/model:ro -v $CACHE_DIR:/root/.cache \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 -e OMP_NUM_THREADS=1 \
  -e VLLM_DSV41_GFX942_PREFILL_WS=1 -e VLLM_DSV41_GFX942_PREFILL_WS_MIN_ROWS=513 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e AITER_TRITON_LOG_LEVEL=ERROR -e HF_HUB_OFFLINE=1 \
  --entrypoint vllm $STACK13_IMAGE serve /model --served-model-name dsv41 \
  --tensor-parallel-size 4 --gpu-memory-utilization 0.9 --max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 128 \
  --moe-backend aiter --monokernel --mm-encoder-tp-mode data --engram-config '{"cpu_offload":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice
```

The second start, `fix2`, has the same flags; it runs the same code mounted over the stack11 image.

## Clients

Run with the server's `VLLM_API_KEY` set. The recorded runs were made inside the server container. `sweep7.py` is `sweep.py` with other default levels.

```
LEVELS=1,8,16,24,32,48,64 python3 scripts/sweep.py    # v0.33.0
python3 scripts/sweep7.py    # stack13
python3 scripts/ttft.py      # stack13, first token of one request
```
