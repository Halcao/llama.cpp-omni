# Duplex T2W Mac Performance Notes

Date: 2026-04-29

## Context

This session investigated T2W performance on macOS / Apple M5 for the `opt/perf-round3` branch. CUDA performance was good, CPU was acceptable, but Mac behavior looked inconsistent or regressed depending on the benchmark configuration.

The main focus became full-duplex end-to-end behavior, because standalone `token2wav-example` did not represent the real GPU contention pattern in duplex mode.

## Baselines and Harness

Worktrees were used for isolated A/B comparisons:

- `master`: `81100bf`
- `origin/opt/perf-round2`: `720fc14`
- `HEAD / opt/perf-round3`: `7ba25c7`

A local A/B helper was created outside the repo:

- `/Users/haocao/Projects/llama.cpp-omni-ab/run_ab_t2w_mac.sh`

The model directory used for T2W:

- `models/MiniCPM-o-4_5-gguf/token2wav-gguf/`

Later in the session, full model files became available:

- `MiniCPM-o-4_5-Q4_K_M.gguf`
- `audio/MiniCPM-o-4_5-audio-F16.gguf`
- `tts/MiniCPM-o-4_5-tts-F16.gguf`
- `tts/MiniCPM-o-4_5-projector-F16.gguf`
- `vision/MiniCPM-o-4_5-vision-F16.gguf`

## Important Corrections

The original `master` `token2wav-example.cpp` hardcoded:

```cpp
std::string device_token2mel = "gpu";
std::string device_vocoder   = "gpu";
```

So running pristine `master` on Mac attempts `vocoder=Metal`. This is not a valid performance baseline for the product path because `omni.cpp` intentionally uses CPU vocoder on non-CUDA backends.

The apples-to-apples T2W benchmark therefore used:

- `token2mel=Metal`
- `vocoder=CPU`

for comparing algorithm changes. Separately, `vocoder=Metal` was tested and confirmed to be extremely slow.

## Standalone T2W Results

### `origin/opt/perf-round2` vs `HEAD`

Configuration:

- `token2mel=Metal`
- `vocoder=CPU`
- `OMNI_T2W_REPEAT=1`
- 3 runs

Result:

- round2 `infer_ms`: `3325.8`, `2633.6`, `2247.2`
- HEAD `infer_ms`: `1835.1`, `1791.1`, `1833.4`
- p50 improvement: about `2633.6 ms -> 1833.4 ms`, around `30%`
- MD5 matched: `98dff235e937b86d2f00c437b7ffe3ba`

Report:

- `/Users/haocao/Projects/llama.cpp-omni-ab/ab_720fc14_vs_7ba25c7_2026-04-29_153028.tsv`

### Fused QKV Ablation

`HEAD default` vs `HEAD OMNI_T2W_FUSED_QKV=0` showed MD5 consistency and only small differences around noise level on Mac. Fused QKV was not the main Mac regression source.

## Mac Metal Vocoder Finding

`vocoder=Metal` is not usable for this workload.

Measured on HEAD with:

- `OMNI_T2W_DEVICE=gpu`
- `OMNI_T2W_VOCODER_DEVICE=gpu`

Result:

- `infer_ms`: `223389.638 ms`
- `chunk_total_p50_ms`: `57624.378 ms`
- `RTF`: `59.4121`
- MD5: `73b8a1fa49ed6a4e31165f548c9f13f2`

By contrast, `token2mel=Metal, vocoder=CPU` typically measured around:

- `infer_ms`: `~1.8s`
- `chunk_total_p50_ms`: `450-460ms`
- `RTF`: `~0.48`

Conclusion: Mac should keep vocoder on CPU unless the Metal vocoder graph is specifically optimized.

## Duplex End-to-End Results

### Initial Audio-Only Duplex, T2W CPU

Configuration:

- `llama-omni-test-duplex`
- LLM: `MiniCPM-o-4_5-Q4_K_M.gguf`
- audio-only duplex, 2 chunks
- TTS enabled
- `token2wav_device=cpu`

Result:

- total: `5.017s`
- avg prefill: `909.6ms`
- avg decode: `1598.7ms`
- avg/chunk: `2508.4ms`
- speak/listen: `1 / 1`
- first audio response: `4054ms`

T2W:

- `wav_0.wav`: `0.84s audio`, `3538.8ms inference`, `RTF=4.21`
- `wav_1.wav`: `0.32s audio`, `2954.9ms inference`, `RTF=9.23`

### T2W GPU in Duplex

Changing `token2wav_device` to `gpu` makes token2mel run on Metal while vocoder remains CPU via `omni.cpp`.

One-chunk audio-only runs completed and showed much faster T2W:

- T2W total usually around `724-741ms`
- `token2mel` around `315-410ms`
- `vocoder` around `314-411ms`

But two-chunk audio-only hit a separate LLM KV position error:

```text
last position X=54
batch starting position Y=45
expected Y=X+1
```

This was a duplex decode state issue, not a T2W issue.

### Four-Chunk Omni Duplex, T2W GPU

Using `duplex_omni_test_case` with 4 chunks did not hit the KV abort, but T2W became slow under multi-module Metal contention.

Typical repeated results:

- T2W total: `3.4-4.7s`
- `t2m.compute`: `2.5-4.0s`
- endpoint total: `12-15s`
- avg/chunk: `3.0-3.8s`

Example profile:

- `t2m.compute`: `2934.5ms`
- `token2mel`: `2991.6ms`
- `vocoder`: `397.5ms`
- `T2W total`: `3389.2ms`
- `RTF`: `4.03`

### Four-Chunk Omni Duplex, T2W CPU

Restoring `token2wav_device=cpu` on perf3:

- total: `7.191s`
- avg prefill: `1052.8ms`
- avg decode: `744.9ms`
- avg/chunk: `1797.8ms`
- speak/listen: `1 / 3`

T2W:

- first audio response: `2563ms`
- `wav_0.wav`: `0.84s audio`, `4517.6ms inference`, `RTF=5.38`
- `token2mel`: `4256.2ms`
- `vocoder`: `261.1ms`

Conclusion: CPU T2W is slower in isolation, but can improve end-to-end duplex throughput because it avoids contending with LLM/vision/audio work on Metal.

## `origin/opt/perf-round2` Duplex

`origin/opt/perf-round2` could not produce valid duplex end-to-end speed on current models/data.

Tried:

- 4-chunk omni + TTS
- 1-chunk audio-only + TTS
- 1-chunk audio-only `--no-tts`
- repeated `--no-tts` 5 times

All failed with segfault `139` after:

```text
get_logits_ith: invalid logits id -1, reason: corrupt output buffer
```

This happens before any valid chunk summary or T2W output, so round2 is not usable as a duplex runtime baseline.

## Implemented Code Changes

### `tools/omni/token2wav/token2wav-example.cpp`

- Added `OMNI_T2W_VOCODER_DEVICE`.
- macOS default vocoder is CPU.
- Non-macOS default vocoder follows token2mel device.
- `OMNI_T2W_OUT_CHUNK_DIR=` now truly disables chunk WAV output.

### `tools/omni/test/test-duplex.cpp`

- Added `--token2wav-device <dev>`.
- macOS default is `cpu`; other platforms default to `gpu`.

### `tools/server/server.cpp`

- Server duplex default on macOS is `token2wav_device=cpu` unless explicitly configured.

### `tools/omni/omni.h` and `tools/omni/omni.cpp`

Added instrumentation:

- `queue_wait`
- `schedule_wait`
- `active_prefill`
- `active_decode`
- `active_t2w_compute`

Added:

- `OMNI_T2W_DEVICE` override for token2mel.
- `OMNI_T2W_GPU_SCHEDULE=wait_idle` experiment mode.

### `ggml/src/ggml-metal/ggml-metal-context.m`

Added an experimental graph optimize cache:

- caches `ggml_graph_optimize()` by `ggml_cgraph*` and node signature
- can be disabled with `GGML_METAL_GRAPH_OPTIMIZE_CACHE_DISABLE=1`

This did not show useful speedup in duplex, suggesting graph reorder CPU overhead is not the bottleneck.

## Final Strategy Matrix

Four-chunk omni duplex, Q4 LLM, TTS enabled.

### CPU T2W

p50:

- total: `6.166s`
- avg/chunk: `1541.6ms`

### GPU T2W

p50:

- total: `14.444s`
- avg/chunk: `3610.9ms`

### GPU T2W + `wait_idle` mutex

p50:

- total: `11.593s`
- avg/chunk: `2898.2ms`

Conclusion: mutex scheduling improves over unconstrained GPU, but macOS duplex still performs best with T2W on CPU.

## Root Cause Analysis

The issue is not Metal memory exhaustion.

Evidence:

- No OOM or allocation failure was observed.
- Metal had free memory in logs.
- T2W GPU is fast in isolation / 1-chunk.
- Multi-chunk duplex slowdowns fluctuate heavily, which points to scheduling/queue contention rather than fixed compute cost.

The problem is also not simply “GPU unused”.

Evidence:

```text
flowGGUFModelLoader: init_backend device=gpu, gpu_idx=0, backend=Metal
voc_hg2_model: CPU backend using 8 threads
```

So token2mel does run on Metal and vocoder runs on CPU.

The real issue is multi-user Metal contention:

- LLM decode
- vision prefill
- audio encoder prefill
- TTS decode
- T2W token2mel

all share the same Apple GPU / Metal command queue behavior. T2W’s `t2m.compute` includes `ggml_backend_graph_compute()` plus `ggml_backend_synchronize()`, so it includes queue wait and synchronization delay, not just kernel math.

## Upstream ggml / llama.cpp Findings

Relevant upstream directions:

- `metal : reduce command encoding overhead` / PR #9698:
  - submit first nodes immediately
  - encode rest asynchronously
  - reduce command encoding overhead
- `metal : improve concurrency` / PR #19555:
  - improve graph reorder/concurrency
  - reported 1-11% speedups on some models
- `metal : make the backend async v2`:
  - discusses global command queue, shared/private/mapped buffers, and `waitUntilCompleted` overhead
- graceful Metal error handling:
  - convert fatal synchronize abort into error state and return

The local graph optimize cache experiment did not help. More promising upstream work would be:

- align command encoding code with newer upstream
- import graph reorder/concurrency improvements
- tune `n_cb` for T2W graphs specifically
- use Metal GPU traces to locate queue gaps or specific slow kernels

## Recommendations

Short-term:

1. Keep macOS duplex T2W default on CPU.
2. Keep `--token2wav-device gpu` and `OMNI_T2W_DEVICE=gpu` as explicit experiment knobs.
3. Keep vocoder CPU on non-CUDA.
4. Do not rely on graph optimize cache for performance claims.

Next experiments:

1. Test `n_timesteps=5 -> 4 -> 3` with audio quality review.
2. Try T2W window strategy changes:
   - preserve first-window latency
   - avoid very small final windows
   - batch later audio tokens more aggressively
3. Capture Metal trace for T2W `gf_nonlast` / `gf_last`.
4. Compare `GGML_METAL_CONCURRENCY_DISABLE=1`.
5. Manually align local `ggml-metal` with upstream PR #9698 and #19555, then rerun the same matrix.

## Key Takeaway

For Mac duplex, the winning approach is not “put all T2W on GPU”. In end-to-end duplex, GPU T2W competes with the main LLM/vision/audio pipeline and can make the whole system slower. The best current product default is:

- LLM / vision / audio on Metal as usual
- T2W token2mel on CPU for duplex
- vocoder on CPU
- GPU T2W reserved for standalone benchmarks or explicitly controlled experiments
