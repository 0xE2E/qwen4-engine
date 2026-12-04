# qwen4-engine

**An inference engine specialized for [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-Q4_K_XL) on
one 16 GB consumer GPU.**

RTX 5080 Laptop GPU (16 GB), 128k context window, same model file for every row. Means over five replayed coding-agent
sessions (tool calls and reasoning included), greedy decoding, 400 generated tokens per request.

| | Prefill, ~42k prompt | Decode at ~42k | Prefill, 42k→87k | Decode at ~87k |
|---|---:|---:|---:|---:|
| Unsloth llama.cpp b12966, default (`--fit`, `--moe-cache-mib auto`) | 444 | 57.3 | 479 | 58.4 |
| Unsloth llama.cpp b12966, tuned flags + MTP (2 draft tokens) | 1,705 | 93.9 | 1,599 | 90.5 |
| **qwen4-engine, exact profile (no drafter)** | **4,859** | **104.7** | **4,409** | **100.8** |
| **qwen4-engine, MTP only (`-NoCopy`, 2 draft tokens)** | **4,505** | **138.7** | **4,054** | **128.2** |
| **qwen4-engine, default profile (copy drafting + MTP)** | **4,510** | **163.8** | **4,047** | **139.2** |

tok/s. Against the default: prefill **11x**, decode **2.9x**. A 119,901-token prompt at the 128k window runs at
4,058 tok/s prefill and 153 tok/s decode (default profile).

Copy drafting pays off where the output repeats the context (code being edited, paths, tool arguments, earlier
output): per session the default profile ranges from -6% to +36% against MTP only, about +2% on the sessions with the
most varied output.

Built on [Unsloth's llama.cpp](https://github.com/unslothai/llama.cpp) with the method from
[The Art of Moving Bytes](https://0xe2e.github.io/qwen-next-blog/), also used in
[qwen-next](https://github.com/0xE2E/qwen-next) and [inkling](https://github.com/0xE2E/inkling).

## Quick start (Windows)

1. Download both parts of `UD-Q4_K_XL` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
   into one folder.
2. Unzip the [release](https://github.com/0xE2E/qwen4-engine/releases) into `.\bin` (RTX 50-series, CUDA 13 runtime
   included), or build `engine\` yourself (below).
3. Start the server:

```powershell
.\start-qwen4.ps1 -Model <folder>\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

It listens on `http://127.0.0.1:8080` (llama.cpp / OpenAI-compatible API). Options: `-Context 90000`, `-Port 8081`,
`-Exact` (no drafter), `-NoCopy` (MTP only), `-Stock` (no engine switches), `-DryRun`.

Needs about 26 GB of free system RAM: all routed experts (20.9 GB) live in pinned host memory and the GPU keeps the
hot ones in a cache.

## What it changes

Every change is a default-off `AMB_*` switch; `start-qwen4.ps1` turns on the measured set. Decode is bound by bytes: the
dense weights (1.7 GB) are read every token from VRAM, and expert cache misses cross PCIe at ~35 GB/s against ~750 GB/s
VRAM. So the work is about which bytes sit in VRAM and when the rest move.

- **Expert cache in VRAM, experts in pinned host memory.** Misses are filled by batched copies; large prefill batches
  upload whole expert tensors ahead of compute into a ring borrowed from the cache.
- **Zero-copy uploads** (`AMB_H2D_ZC`): small host-to-device copies are done by a kernel that reads pinned memory,
  avoiding the fixed DMA latency per copy.
- **Sparse attention without a mask** (`AMB_QSA_DIRECT`): the top-k selection of the sparse-attention layers is
  handed to flash attention as index lists instead of a dense f16 mask. Compute buffer 2,271 → 1,492 MiB at 128k; the
  freed VRAM goes to the expert cache.
- **Compute buffer lent to the cache** (`AMB_ELASTIC_COMPUTE`): while only small decode graphs run, 1.38 GB of the
  compute buffer is mapped into the expert cache (CUDA virtual memory) and taken back before any large batch.
- **Idle KV lent to the cache** (`AMB_ELASTIC_KV`): the KV and indexer caches sit on virtual memory in 8 MiB spans;
  while decoding, the spans above the cells in use (plus a 2,048-cell margin) are mapped into the expert cache too, and
  come back zero filled before any cell past that limit is written or read. At ~42k tokens of a 128k window that is
  about 2 GB more cache: hit rate 87.9% -> 91.4%.
- **MTP drafting that stays cheap**: the built-in MTP head runs only on the rows it needs (`AMB_MTP_CROP`), with a small
  draft micro-batch (`AMB_MTP_UBATCH`), and reads its experts through the main expert cache (`AMB_MTP_SHARED_CACHE`).
- **Expert ids published to host memory** (`AMB_MOE_PUBLISH`): in decode, each MoE layer's selected experts are copied
  by the graph into mapped pinned host memory and the host waits on that memory, instead of a full stream
  synchronization plus a device-to-host copy (~40 us -> a few us per layer, ~40 layers per token).
- **Small-K matvec** (`AMB_MMVQ_F32_SMALLK`): narrower thread groups for the Q8_0 projections with short rows.
- **Copy drafting with a self-scoring gate** (`AMB_NGRAM_GATE`): a 3-token match in the context proposes the next 3
  tokens for free; MTP drafts when there is no match. Every proposal is scored against the tokens that actually
  followed, used or not, and proposals are drafted only while that running accuracy stays at or above 0.5, so varied
  text falls back to MTP. Two engine fixes make it work on this hybrid model: a rejected draft restores only the
  recurrent state and no longer takes the lent KV memory back, and the recurrent snapshots are sized for the longest
  drafter, so a partly accepted copy draft rolls back without replaying tokens.
- **Fused hyper-connection gate** (`AMB_HC_POST_SIG`): the sigmoid and scale of each hyper-connection merge run inside
  its combine kernel (160 fewer kernels per token, bit-identical).

The exact profile produces bit-identical tokens to the engine with every switch off. With a drafter, accepted tokens
follow the target model; the batched verify can change near-tie tokens, as in stock llama.cpp, and a run repeats token
for token.

## Build

Visual Studio 2022, CUDA 13.3, CMake + Ninja:

```powershell
cmake -S engine -B engine\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF
cmake --build engine\build --target llama-server
```

## Licence

MIT, as llama.cpp. Model weights: see the model card.
