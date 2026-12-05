<div align="center">

# qwen4-engine

**Qwen4-35B-A3B at 164 tok/s on a 16 GB laptop GPU.**

An inference engine specialized for one model on one consumer GPU: the experts live in system RAM,<br>
the hot ones are cached in VRAM, and every byte that moves is accounted for.

[![Release](https://img.shields.io/github/v/release/0xE2E/qwen4-engine?style=flat-square&color=257de0)](https://github.com/0xE2E/qwen4-engine/releases)
[![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B%20UD--Q4__K__XL-555?style=flat-square)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[![GPU](https://img.shields.io/badge/GPU-RTX%2050%20series%20(sm__120)-76b900?style=flat-square)](#requirements)
[![Context](https://img.shields.io/badge/context-128k-555?style=flat-square)](#results)
[![License](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/headline-dark.svg">
  <img alt="Decode and prefill at a 42k-token context: Unsloth llama.cpp default 57.3 and 444 tok/s, tuned with MTP 93.9 and 1,705, qwen4-engine exact 104.7 and 4,859, qwen4-engine default profile 163.8 and 4,510" src="assets/headline-light.svg" width="900">
</picture>

**2.9x decode · 11x prefill · same model file · same laptop**

</div>

---

## Contents

- [Highlights](#highlights)
- [Quick start](#quick-start)
- [Results](#results)
- [How it works](#how-it-works)
- [Profiles and switches](#profiles-and-switches)
- [Correctness](#correctness)
- [Release history](#release-history)
- [Build from source](#build-from-source)
- [Acknowledgements](#acknowledgements)

## Highlights

- **163.8 tok/s decode** at a 42k-token context, **153 tok/s** with a 120k-token prompt, on an RTX 5080 Laptop GPU (16 GB).
- **~4,800 tok/s prefill**, about 11x the stock default with the same model file.
- **Full 128k context window** on 16 GB of VRAM, with all 10,496 routed experts (20.9 GB) in pinned system RAM.
- **Copy drafting that checks itself**: next tokens are copied from the context when the context predicts them, the
  built-in MTP head drafts otherwise, and copying switches off whenever its own measured accuracy drops.
- **An exact profile** whose output is bit-identical to the engine with every optimization off.
- **Image input at no cost to text**: the vision encoder holds no VRAM between images. Each image borrows the idle
  compute buffer of the text model for the encode, so the expert cache and text speed stay as they are without vision.
- **Drop-in server**: llama.cpp / OpenAI-compatible HTTP API, one PowerShell launcher, prebuilt Windows binaries.

## Quick start

**1. Download the model.** Both parts of `UD-Q4_K_XL` from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), into one folder.

**2. Get the engine.** Unzip the [latest release](https://github.com/0xE2E/qwen4-engine/releases/latest) into `.\bin`
next to `start-qwen4.ps1`. The CUDA 13 runtime is included.

**3. Start the server.**

```powershell
.\start-qwen4.ps1 -Model D:\models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

It listens on `http://127.0.0.1:8080`. Point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

**4. Optional: image input.** Download `mmproj-F16.gguf` from the same model repository and pass it:

```powershell
.\start-qwen4.ps1 -Model D:\models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -Mmproj D:\models\mmproj-F16.gguf
```

Images go in as `image_url` content parts (PNG, JPEG, WebP, BMP). See [Vision](#vision-an-encoder-that-holds-no-vram).

### Requirements

| | |
|---|---|
| GPU | NVIDIA RTX 50 series (Blackwell, sm_120), 16 GB VRAM |
| System RAM | about 26 GB free (the routed experts live in pinned host memory); about 1 GB more with `-Mmproj` |
| OS | Windows 10/11 x64 for the prebuilt release; the source builds wherever llama.cpp's CUDA backend builds |
| Model | `Qwen4-35B-A3B-UD-Q4_K_XL` (2 GGUF parts) |

## Results

RTX 5080 Laptop GPU (16 GB), Core Ultra 9 275HX, 128 GB RAM, Windows 11. Same model file for every row, 128k context
window, greedy decoding, 400 generated tokens per request. Each cell is the mean over **five replayed coding-agent
sessions** (real prompts with tool calls and reasoning), cut at the stated context fill.

| Configuration | Prefill at ~42k | Decode at ~42k | Prefill 42k→87k | Decode at ~87k |
|---|---:|---:|---:|---:|
| Unsloth llama.cpp b12966, default flags | 444 | 57.3 | 479 | 58.4 |
| Unsloth llama.cpp b12966, tuned flags + MTP | 1,705 | 93.9 | 1,599 | 90.5 |
| qwen4-engine, exact (`-Exact`) | **4,859** | 104.7 | **4,409** | 100.8 |
| qwen4-engine, MTP only (`-NoCopy`) | 4,505 | 138.7 | 4,054 | 128.2 |
| **qwen4-engine, default profile** | 4,510 | **163.8** | 4,047 | **139.2** |

<sub>tok/s. Prefill 42k→87k is the speed of extending a cached 42k prompt to 87k.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode-by-context-dark.svg">
  <img alt="Decode speed by context fill. Default profile: 159.5 at 3k, 163.8 at 42k, 139.2 at 87k, 153.3 at 120k. MTP only: 146.3, 138.7, 128.2. Exact: 104.7 at 42k, 100.8 at 87k, 93.1 at 120k. Unsloth default: 57.3 at 42k, 58.4 at 87k." src="assets/decode-by-context-light.svg" width="900">
</picture>

| Decode, tok/s | ~3k | ~42k | ~87k | 120k prompt |
|---|---:|---:|---:|---:|
| Default profile | 159.5 | 163.8 | 139.2 | 153.3 |
| MTP only | 146.3 | 138.7 | 128.2 | — |
| Exact | 111.3 | 104.7 | 100.8 | 93.1 |

**Reading these numbers**

- One model, one quantization, one machine. This is not a general benchmark.
- Copy drafting helps most when the output repeats the context: code being edited, file paths, tool arguments, earlier
  output. Per session, the default profile ranges from **−6% to +36%** against MTP only, and averages about +2% on the
  sessions with the most varied output.
- Runs of the same configuration drift by 5–10% across sessions on this laptop. Every comparison above comes from
  interleaved A/B runs in one session (two passes for each release decision).

## How it works

A decode step is bound by bytes, not math: about 1.7 GB of dense weights is read from VRAM for every token, and an
expert that is not in VRAM has to cross PCIe, roughly 17x slower per byte. The engine is a sequence of measured changes
to where bytes live and when they move.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/memory-dark.svg">
  <img alt="Where the bytes live: all routed experts (20.9 GB) and the n-gram table in pinned system RAM; only cache misses cross PCIe through a zero-copy kernel at about 49 GB/s into the expert cache in VRAM, which also receives idle KV spans and the compute buffer on loan while decoding; the dense weights (about 1.7 GB) are read from VRAM every token" src="assets/memory-light.svg" width="900">
</picture>

### Memory: make the expert cache as large as possible

| Change | Switch | Effect |
|---|---|---|
| Experts in pinned host RAM, hot ones cached in VRAM | `--moe-cache-mib auto` | the 16 GB card holds a 128k context and a large expert cache |
| Sparse attention without a dense mask | `AMB_QSA_DIRECT` | the top-k selection goes to flash attention as index lists; compute buffer 2,271 → 1,492 MiB at 128k |
| Compute buffer lent to the cache | `AMB_ELASTIC_COMPUTE` | 1.38 GB of compute buffer joins the expert cache while only small decode graphs run |
| Idle KV lent to the cache | `AMB_ELASTIC_KV` | KV spans above the cells in use join the expert cache, about 2 GB at 42k of 128k; hit rate 87.9% → 91.4% |

The lent memory sits on CUDA virtual memory in 8 MiB spans and comes back zero-filled before any large batch or any
KV cell past the limit is touched.

### Vision: an encoder that holds no VRAM

A vision encoder kept in VRAM takes about 1.1 GB from the expert cache for every token of text, whether or not an image
ever arrives (measured: cache 7,029 → 5,923 MiB, decode about 4.5% slower). The encoder and the text model never compute
at the same time, so they do not need separate memory.

| Change | Switch | Effect |
|---|---|---|
| Encoder weights in pinned host RAM, memory borrowed per image | `AMB_VIS_SWAP` | the encoder's device buffers are address space only; an encode remaps the idle compute buffer of the text model under them, uploads the 858 MiB of weights in one copy, and hands the memory back. Remap about 5 ms, upload about 20 ms, return about 12 ms per image. Expert cache with vision loaded: 7,029 MiB, the same as without |
| Image and its surrounding text in one batch | `AMB_VIS_ONE_BATCH` | an image that fits in a batch is decoded together with the text around it, so the experts are streamed once instead of twice: about 0.5 s less per image request |

A 1920×1080 screenshot (2,071 prompt tokens) is in context in about 1.2 s and a 2560×1440 one (3,631 tokens) in about
2.2 s, encode included. Text requests decode at the same speed and produce the same tokens as without `-Mmproj`.

Images of any size are accepted. One above the model's limit of 4,096 image tokens (about 4.2 megapixels) is scaled down
with its aspect ratio kept before encoding; images from 1×1 to 16,000×9,000 and shapes as extreme as 12,000×300 are part
of the release gate. The borrowed memory is sized by the compute buffer, so a smaller context window lowers the largest
image automatically (4,096 tokens at 128k, 3,584 at 64k to 90k, 2,744 at 32k, 1,607 at 16k); the server prints the limit
at load.

### Data movement: no idle GPU while bytes travel

| Change | Switch | Effect |
|---|---|---|
| Zero-copy uploads | `AMB_H2D_ZC` | small host-to-device copies run as a kernel reading pinned memory, without the fixed DMA latency per copy |
| Batched miss fills | `AMB_MOE_BATCH_COPY` | all missing experts of a layer go up in one call |
| Prefill overlap ring | `AMB_PF_OVERLAP` | large prompt batches upload whole expert tensors ahead of compute, into a ring borrowed from the cache |
| Expert ids published to host memory | `AMB_MOE_PUBLISH` | each MoE layer writes its selected experts into mapped host memory; the host waits on that memory instead of a stream sync plus a copy (~40 µs → a few µs, ~40 layers per token) |

### Speculative decoding: more tokens per weight read

Decode reads every weight once per step, so verifying several guessed tokens in one step costs little more than one.

| Change | Switch | Effect |
|---|---|---|
| Cheap MTP drafting | `AMB_MTP_CROP`, `AMB_MTP_UBATCH`, `AMB_MTP_SHARED_CACHE` | the built-in MTP head runs only the rows it needs and reads experts through the main cache |
| Copy drafting with a self-scoring gate | `AMB_NGRAM_GATE` | a 3-token match in the context proposes the next 3 tokens for free; every proposal is scored against what actually followed, and copying is used only while that running accuracy stays at or above 0.5 |
| Rollback without replay | (always on) | a rejected draft restores only the recurrent state and leaves lent memory alone; recurrent snapshots are sized for the longest drafter, so partly accepted drafts roll back without recomputing tokens |

Long drafts lose on this model: each extra verified token routes to its own experts, so a 10-token draft turns into
expert misses. Three tokens is the measured sweet spot.

### Kernels

| Change | Switch | Effect |
|---|---|---|
| Fused hyper-connection gate | `AMB_HC_POST_SIG` | sigmoid and scale run inside the combine kernel, 160 fewer kernels per token |
| Small-K matvec | `AMB_MMVQ_F32_SMALLK` | narrower thread groups for the Q8_0 projections with short rows |
| Small-K matvec at 2–4 tokens | `AMB_MMVQ_SMALLK_MC` | the same short-row projections in a verify batch run one warp per block instead of leaving 3 of 4 warps idle; each row sum is bit-identical |
| Threaded pool-mask fill | `AMB_KPOOL_MASK_THREADS` | the sparse-attention pool mask of a large prompt batch (~94 MB at 42k) is filled on 8 host threads: 4.2 → 2.1 ms per batch with the GPU idle |

### Where it stands against the hardware

Measured on this GPU: 826 GB/s VRAM read, 75 TFLOP/s BF16 and 248 TOP/s INT8 compute. Single-stream decode does
2–4 FLOPs per byte read, far left of the ridge (91–301), so its ceiling is memory bandwidth, not compute.

| Part of a decode step | Measured | Reference |
|---|---|---|
| Large dense Q8_0 matvecs | 610–640 GB/s | 600–615 GB/s for an ideal streaming read of the same bytes in one launch |
| Expert miss upload | 42 GB/s for one expert, ~49 GB/s batched | the PCIe link |
| Expert cache policy | 95.3% hits | 96.9% for the Belady oracle on the same trace and size |
| GPU busy during a token | 98.5% | — |

Prefill is compute-bound and already runs on the INT8 tensor-core path: dense Q8_0 matmuls reach 84–97 TOP/s, expert
matmuls 40–57, which is their bound once the weight bytes they must read are counted; kernels are busy 90.6% of the
time. What is left for exact changes is about 1% per item. The next real step would be fewer weight bytes per token,
which is a quantization change and not an engine one.

## Profiles and switches

Every change is a default-off `AMB_*` environment switch, so each one can be measured on its own. `start-qwen4.ps1` turns
on the measured set.

| Launcher option | What runs |
|---|---|
| *(none)* | default profile: copy drafting + MTP fallback, all engine switches |
| `-NoCopy` | MTP drafting only |
| `-Exact` | no drafter; output bit-identical to the engine with every switch off |
| `-Mmproj <file>` | image input with the swapped encoder; combines with every profile (with `-Stock` the encoder stays in VRAM) |
| `-Stock` | stock flags, no engine switches, for comparison |
| `-Context 90000`, `-Port 8081` | context window and port |
| `-DryRun` | print the command line and environment instead of starting |

Anything after the named options is passed to `llama-server` unchanged.

## Correctness

- **Exact profile:** output tokens are bit-identical to the engine with every switch off, checked on every release with
  greedy decoding across the five sessions at several context fills, plus 120k-token prompts.
- **Drafting profiles:** every emitted token is the target model's own choice. A multi-token verify batch rounds
  differently from a single-token step, so where two candidate tokens are nearly tied the text can take another path,
  as in stock llama.cpp. Runs repeat token for token.
- **Memory lending:** debug switches verify every slot map (`AMB_ELASTIC_CHECK=1`) and poison every lent span
  (`AMB_ELASTIC_POISON=1`); both run clean with unchanged output in each release gate.
- **Vision:** with `-Mmproj`, text requests produce the same tokens and the same draft counts as without it, in the
  default and exact profiles. The swapped encoder gives the same image outputs as the encoder kept in VRAM; putting the
  image and the text in one batch changes float rounding, as any change of batch shape does. A stress
  set (image sizes from 1×1 to 16,000×9,000, extreme shapes, five file formats, several images per request, images inside
  long prompts, multi-turn with a cached image, invalid image data) passes at context windows from 16k to 128k and with
  the memory checks on.
- **No change was kept on one run:** each was A/B tested against the build before it, interleaved, in one session.

## Release history

| Version | What changed | Decode at ~42k |
|---|---|---:|
| [v1.5](https://github.com/0xE2E/qwen4-engine/releases/tag/v1.5) | image input with a vision encoder that holds no VRAM, image and text in one batch, fix for a crash on images above 2,116 tokens with the encoder in VRAM | same as v1.4 |
| [v1.4](https://github.com/0xE2E/qwen4-engine/releases/tag/v1.4) | two small exact changes (short-row matvec at 2–4 tokens, threaded pool-mask fill), roofline placement of decode and prefill | same as v1.3 within noise |
| [v1.3](https://github.com/0xE2E/qwen4-engine/releases/tag/v1.3) | copy drafting with a self-scoring gate, rollback fixes, fused hyper-connection gate | 163.8 |
| [v1.2](https://github.com/0xE2E/qwen4-engine/releases/tag/v1.2) | expert ids published to mapped host memory | 136.4 |
| [v1.1](https://github.com/0xE2E/qwen4-engine/releases/tag/v1.1) | idle KV lent to the expert cache | 127.1 |
| [v1.0](https://github.com/0xE2E/qwen4-engine/releases/tag/v1.0) | expert cache, zero-copy uploads, mask-free sparse attention, compute lending, cheap MTP | 123.1 |

<sub>Default profile of each release. The stock default is 57.3 tok/s.</sub>

## Build from source

Visual Studio 2022, CUDA 13.3, CMake and Ninja:

```powershell
cmake -S engine -B engine\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON `
      -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF
cmake --build engine\build --target llama-server
.\start-qwen4.ps1 -Bin engine\build\bin -Model <path to part 1>
```

## Acknowledgements

- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [Unsloth](https://github.com/unslothai/llama.cpp) for the llama.cpp source this engine starts from and the
  UD-Q4_K_XL quantization.
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), whose MIT licence this project keeps.
- The method: [The Art of Moving Bytes](https://0xe2e.github.io/qwen-next-blog/), first applied in
  [qwen-next](https://github.com/0xE2E/qwen-next) and [inkling](https://github.com/0xE2E/inkling).

<div align="center"><sub>MIT licence. Model weights: see the model card.</sub></div>
