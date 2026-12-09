# Architecture

How the engine is built and why. The numbers are measured on an RTX 5090 at a 400 W power limit
([benchmarks.md](benchmarks.md)); the options that were tried and dropped, with their measurements, are in
[decisions.md](decisions.md), whose task IDs (such as `P6-10`) also appear in code comments.

Contents:

1. [Goals](#1-goals)
2. [The model and the GPU](#2-the-model-and-the-gpu)
3. [Processes](#3-processes)
4. [Weights](#4-weights)
5. [Memory plan](#5-memory-plan)
6. [A decode step](#6-a-decode-step)
7. [Speculative decoding](#7-speculative-decoding)
8. [Prefill](#8-prefill)
9. [Prefix cache](#9-prefix-cache)
10. [Scheduler and concurrency](#10-scheduler-and-concurrency)
11. [Vision tower](#11-vision-tower)
12. [API server](#12-api-server)
13. [Correctness](#13-correctness)
14. [Qwen4-35B-A3B](#14-qwen4-35b-a3b)

## 1. Goals

- Run Qwen3.8-27B (from NVFP4 checkpoints or GGUF files) and Qwen4-35B-A3B (from GGUF files) on one RTX 5090 with
  prefill and decode close to the hardware's limits (memory bandwidth for decode, tensor-core throughput at the
  power limit for prefill). Sections 2 to 13 describe Qwen3.8-27B; [§14](#14-qwen4-35b-a3b) what differs for
  Qwen4-35B-A3B.
- Waste no VRAM, so that one request can use the model's full 262,144-token context and several requests can run
  at once.
- Serve one person's coding agents: a main agent and a few sub-agents, long contexts that grow turn by turn,
  thinking, tool calls. Batch work (up to eight independent requests) is second.
- Make every setting that trades quality for speed or capacity an option, and make it the default only after it
  passes the same quality tests as the checkpoint ([§13](#13-correctness), [benchmarks.md](benchmarks.md)).

Out of scope: other GPUs, models other than these two (a new one gets its own forward pass, [§3](#3-processes)), more than one GPU, KV cache on disk, more than eight concurrent requests.

## 2. The model and the GPU

**Qwen3.8-27B** has 64 layers: 48 Gated DeltaNet (GDN, linear attention with a recurrent state) and 16 gated full
attention layers (every fourth layer). Hidden size 5120, MLP 17408, vocabulary 248,320.

- Attention: 24 query heads, 4 KV heads, head dimension 256, an output gate, partial RoPE (64 of 256 dimensions),
  q / k norms. KV cache per token: 64 KiB in BF16, 32 KiB in FP8, 25 KiB in FP8 K + NVFP4 V, 18 KiB in NVFP4.
  One 262K-token request needs 16 / 8 / 6.25 / 4.5 GiB.
- GDN: 16 key heads and 48 value heads of 128, a short convolution (kernel 4), a gated RMSNorm. Its state is
  48 x 128 x 128 per layer and sequence, fixed in size: 144 MiB per sequence in FP32 for all 48 layers.
- Because only 16 layers keep a KV cache, the full context fits in 32 GB with an 8-bit or 4-bit KV cache.

**The RTX 5090** (SM120): 170 SMs, 32 GB of GDDR7. Measured: 1.70 TB/s for streaming reads, and register-only MMA
loops at 2,014 TFLOPS (NVFP4), 1,007 TFLOPS (FP8 as block-scaled `mxf8f6f4`; the plain FP8 MMA with FP32
accumulation runs at half that rate) and 253 TFLOPS (BF16) (`micro/`). SM120 has the warp-level `mma.sync`
instructions with block scales, but not the `tcgen05` / TMEM / `wgmma` of data-center Blackwell and Hopper, so
kernels written for those GPUs do not run; the engine's kernels, prefill GEMMs included, are its own (no CUTLASS
since P5-12).

At 400 W, compute-bound work runs at the power limit: an FP4 GEMM holds the SM clock at about 1.8 GHz. Prefill
speed is therefore set by energy per FLOP, which favors the FP4 and FP8 tensor cores over BF16. Decode is
memory-bound and is not affected by the limit.

Under WSL2, the GPU driver does not fail an allocation when VRAM runs out: it silently moves memory to system RAM
and everything becomes several times slower. Measured: process allocations up to 30.75 GiB stay in VRAM, at
31.0 GiB they spill, and `cudaMemGetInfo` already reports 0 free before that. The engine therefore plans its memory
against an explicit budget instead of relying on allocation failures ([§5](#5-memory-plan)). Pinned host memory
counts toward Windows' "shared GPU memory" without slowing anything down.

## 3. Processes

```
 clients (Claude Code, Codex, OpenAI / Anthropic SDKs)
    |  HTTP 127.0.0.1:8000
    v
 frontend/server.py   API server (asyncio): chat template, tokenizer, reasoning and tool-call parsing,
    |                 image preprocessing, streaming, metrics, admin API
    |  multiprocessing pipe
    v
 frontend/worker.py   engine process: the scheduler (Python) and the engine library
    |  ctypes (engine/python/q27lib.py, C API in engine/src/common/capi.cc + models/<model>/capi.cc)
    v
 libq27.so            C++20 / CUDA, no PyTorch: weights, memory plan, kernels, speculative decoding,
 (libqwen4.so)        prefix cache, vision tower; one library per model
```

- **Two processes.** A CUDA error kills only the engine process: the server answers 503, starts a new engine and
  keeps its settings. The server never touches CUDA, so it takes nothing from the VRAM budget, and tokenization
  does not compete with the scheduler for the GIL.
- **No PyTorch in the engine.** The CUDA context and libraries stay small, nothing allocates while serving, and the
  memory plan does not depend on a profiling run. (In the vLLM setup this replaced, the KV cache size varied
  between 4.3 and 6.5 GiB from one start to the next.) PyTorch is used only by the reference model and the tests.
  The server does not use it either, nor transformers: the tokenizer is `tokenizers` on the checkpoint's
  `tokenizer.json`, the chat template renders with jinja2 as transformers sets it up, images are
  resized with PIL and normalized on the GPU, and videos are read and decoded by the engine library itself
  (NVDEC; `frontend/requirements.txt`; `frontend/tests/test_tokenizer.py` and `test_videoproc.py` compare prompts,
  ids, image grids and video frames with transformers). The serving image (`Dockerfile`) is therefore about 280 MB (an
  80 MB download): a distroless base (glibc and libstdc++), the CUDA runtime library, `libq27.so` and `libqwen4.so`,
  Python and those packages (1.21 GB on the nvidia/cuda base image, 456 MB of it the forward-compatibility driver package, which
  GeForce GPUs do not use; 350 MB on ubuntu:24.04).
- **The scheduler is Python.** A speculative step takes 12 to 25 ms; the scheduler's decisions take microseconds by
  comparison, and the engine queues the next step before the host reads the previous one ([§6](#6-a-decode-step)).
- **One library per model architecture.** `engine/src/common/` holds what every model shares: the kernels (GEMMs,
  quantization, GDN, attention, sampling), the loaders of safetensors and GGUF files, the memory pools, video
  decoding and the model-independent part of the C API. `engine/src/models/<model>/` holds a model's forward pass,
  weight loader, drafts and the rest of its C API, and is built into its own library (Qwen3.8-27B: `libq27.so`,
  `q27.dll`; Qwen4-35B-A3B: `libqwen4.so`, `qwen4.dll`) with the common code linked in. A model's dimensions are a type (`struct Qwen38_27B` of static constexpr
  members) that the shared kernels take as a template argument, so each library's kernels are compiled for its sizes;
  those kernels are headers (`common/*.cuh`) that the model's directory instantiates. The forward pass is written per
  model, with no generic layer graph, so a model's fusions stay its own. The frontend loads the library of the
  checkpoint's `config.json` `model_type`, or of a GGUF file's `general.architecture` (`engine/python/q27lib.py`);
  one server process runs one model.

## 4. Weights

| Part | Format in `gdnfp4` (default) | GiB on the GPU | Read every decode step |
| --- | --- | ---: | :---: |
| MLP (gate, up, down) | NVFP4, W4A4 (16-element blocks, FP8 block scales) | 8.96 | yes |
| GDN projections (qkv, z, out; a and b) | NVFP4, W4A4 (a and b: BF16) | 2.94 | yes |
| Attention projections (q, k, v, o) | FP8, W8A8 (per-tensor scales) | 1.56 | yes |
| lm_head | NVFP4, W4A4x2 (the activations in two NVFP4 terms) | 0.67 | yes |
| Embedding | BF16, in pinned host memory | 0 | one row per token |
| Vision tower | BF16, in pinned host memory (`VISION=host`) | 0 | only for images |
| Draft (DSpine; DFlash2) | NVFP4, quantized at load time (DSpine's code bridge BF16, its codebook in pinned host memory) | about 1.2 | yes |

- **The checkpoint is read as it is**: NVIDIA's NVFP4 checkpoint, or `gdnfp4`, which replaces its GDN projections
  (FP8 in NVIDIA's) with NVFP4 ones quantized by GPTQ from the BF16 original. The loader rearranges the tensors on
  the GPU into the kernels' layouts; there is no converted copy on disk. The attention projections stay FP8
  because quantizing them costs parallel tool calls; [decisions.md](decisions.md#weights) has the measurements.
  `scripts/build-gdnfp4.sh` rebuilds it (it needs the BF16 original and a few hours).
- **The lm_head's activations take two terms** (`engine/src/common/skinny_a4x2.cu`): q0 is the usual NVFP4 quantization of
  the normalized activations x, q1 that of x - q0 with the same global scale. The kernel reads the weights once and
  runs an FP4 MMA on each term: the input's error drops from 9.3% to 0.9% and the logits are as good as with BF16
  activations, at the one-term kernel's speed, since reading the weights bounds the step. An FP8 lm_head is not
  affected. `Q27_LM_HEAD_A4X2=0` gives one term.
- **Fused projections.** GDN's `qkv | z`, attention's `q (+gate) | k | v` and the MLP's `gate | up` each run as one
  GEMM. Their activation scales are equal in every layer of the checkpoint, so fusing does not change the
  activation quantization.
- **Embedding in host memory.** A decode step reads one 10 KB row per token over PCIe by UVA (a kernel reads pinned
  host memory directly); a prefill chunk reads 2,048 rows. This frees 2.37 GiB of VRAM, about 138K tokens of NVFP4
  KV cache.
- **The draft model** (DFlash2, BF16 on disk) is quantized to NVFP4 while loading, with per-row scales and
  per-token dynamic activation scales ([§7](#7-speculative-decoding)).
- **GGUF weights (`WEIGHTS=ORG/NAME:QUANT` or a `.gguf` file).** The text model can come from a llama.cpp GGUF of Qwen3.8-27B
  (unsloth's `UD-Q4_K_XL`: Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL and IQ4_XS mixed per layer, 5.1 bits per weight on
  average; the smaller files add Q2_K and the i-quants IQ1_S to IQ3_S, all of them run) without requantizing: the loader (`Q27_GGUF`) copies the blocks bit for bit into tiles of 16 rows x 256
  values (`gg_tile`), undoes llama.cpp's reordering of the value heads by permuting rows (for `ssm_out`, whose input
  columns stay in llama.cpp's order, the activations are permuted instead), and expands `ssm_alpha` / `ssm_beta` and
  the embedding to BF16. Activations are quantized to q8_1 as in llama.cpp (int8 per 32 values with a scale). Decode
  and verify (1 to 64 rows) run an int8 `mma.sync` skinny GEMM that unpacks 32 weights at a time (1 to 2 rows: a
  dp4a kernel with the same results bit for bit); its split-K depends only on the matrix, so outputs do not change
  with the row count. Prefill runs `gemm_gg`, 128 x 128 tiles without split-K. Every block type goes through the
  same kernels with its own unpacking: the i-quants look their groups of 8 values up in llama.cpp's codebooks
  (`engine/src/common/gg_grids.cuh`, generated by `tools/gen_gg_grids.py`) and apply the sign bits; IQ1's offset of +-1/8
  becomes part of the codes (8 x grid +- 1, exact in int8, with the scale divided by 8); Q2_K's minimum per 16 values
  takes the tokens' sums of codes per 16 from one more int8 MMA against ones. The tokenizer and chat
  template come from the GGUF's header, the vision tower from the mmproj GGUF (`common/mmproj.cc`, shared with
  Qwen4-35B-A3B); for the draft, an NVFP4 copy of the Q6_K `lm_head` is made at
  load time. The weights take about 15.4 GiB on the GPU (14.1 for `gdnfp4`), so the KV pool holds 521,600 tokens.
  Golden KL to the BF16 original is 0.0071 (0.043 for `gdnfp4`); prefill is about 0.35 times and decode about 0.85
  times `gdnfp4`'s, because int8 tensor cores run at half the FP4 rate and every 32 values need a scale
  multiply-add ([decisions.md](decisions.md#weights)).

## 5. Memory plan

At startup the engine computes a plan, allocates each pool once and never calls `cudaMalloc` while serving.

- **Budget**: the free VRAM at startup (with other programs counted: the server passes what NVML sees, since
  `cudaMemGetInfo` does not count them, on WSL2 or on Windows) minus `WDDM_MARGIN_GIB` (0.6 GiB), at most 30.3 GiB. If a configuration
  does not fit, the engine stops with the breakdown in the log; the server's `MAX_TOKENS_FIT=1` instead lowers
  `MAX_TOKENS` to what fits.
- **Pools** (separate, no padding to a common page size):
  1. Weights.
  2. Activations: one arena laid out from the largest prefill chunk (2,048 tokens) and the largest batched step
     (64 rows), shared in time by the prefill, the vision tower and its weight staging.
  3. The running sequence's state: GDN states (FP32), convolution states, the draft's context ring.
  4. Per-lane buffers of batched steps ([§10](#10-scheduler-and-concurrency)), about 0.25 GiB for eight lanes.
  5. **The KV pool**: everything left, in pages of 64 tokens. With the defaults (`gdnfp4`, NVFP4 KV,
     `MAX_SEQS=8`, `VISION=host`, DSpine) it holds 601,856 tokens (605,504 with DFlash2).
- **Parking areas live inside the KV pool.** Each request that is not running keeps its GDN, convolution and
  draft state (189.9 MiB) in a parking area; there are `MAX_SEQS - 1` of them. While an area is unused, its pages
  hold KV cache like any other page. The KV pool is laid out page-major in blocks (a block holds all 32 slices,
  16 layers x K / V, of G consecutive pages, with G = 57 for NVFP4 so that a slice is at least 2 MiB; with FP8 K +
  NVFP4 V a slice is a layer's K and V, 16 slices), so a run of
  consecutive pages is also contiguous memory and a parking area is simply the top N pages of the pool
  (171 pages for NVFP4). Parking a request moves the KV pages that occupy the area elsewhere (one 2D copy per
  page, then the page references are rewritten); if there is no room, it evicts prefix-cache checkpoints, and
  failing that it raises `KvFull` without changing anything. The kernels see only page numbers: the page table
  holds `(p / G) * 32G + p % G`. As a result, starting with `MAX_SEQS=8` costs only the lanes' buffers, and one
  request still gets the full 262K context.
- **Video decoding borrows from the KV pool.** NVDEC's decode surfaces are allocated by the driver when a decoder is
  created, outside the pools: about 0.4 GiB per decoder for 4K 10-bit (0.8 GiB with the two decoders of one
  video), 0.05 to 0.1 GiB below 1080p. Reserving that at startup would cost every user about 47K tokens of KV
  cache for a feature few use, and leaving it out of the plan pushes a full process past the point where WDDM
  starts moving memory to the host. So the KV pool is mapped through CUDA's virtual memory management (32 MiB
  chunks, the same addresses for its whole life) and, before a video is decoded, the server lends the memory the
  decode will take: `q27_video_memory` reads the stream's first sequence header with NVDEC's parser alone (on the
  CPU) and sizes the surfaces, `kv_lend` empties whole blocks just below the parking areas as parking does (pages
  moved, checkpoints evicted if it must) and unmaps their chunks, and `kv_unlend` maps them again when the decode
  is done (tens of milliseconds each way; running kernels are not waited for). If the pool cannot spare it, the
  video is decoded with one decoder and the memory is taken beyond the budget. Without VMM (`QJET_KV_VMM=0`) the
  pool is one allocation and nothing is lent.
- **Host memory** (pinned): the embedding table (2.4 GiB), the prefix-cache checkpoints (`STATE_HOST_CACHE`,
  4 GiB), the vision tower (0.9 GiB) and the image embeddings.

`tools/model_budget.py` computes the plan for other settings without a GPU (and the decode roofline).

## 6. A decode step

Decode reads all the weights once per step, so the step time is set by bandwidth: 14.1 GiB of weights in `gdnfp4`
(15.2 GB, 8.9 ms at the measured 1.70 TB/s), plus the GDN state and the KV cache. Without speculative decoding one
request decodes at 96.6 tok/s at a short context.

- **Skinny GEMMs** (`skinny.cu`): the decode and verify GEMMs have 1 to 64 rows. They use `mma.sync` with the
  weights as the A operand (16 output channels per fragment) and the activations as B (8 tokens per fragment),
  a cp.async ring of 3 stages per warp with `ldmatrix`, and split-K so that 170 SMs stay busy. At 1 to 8 rows the
  loads of the activations are 4-byte, at 16 to 32 rows 16-byte with a transpose in registers (P6-11), and at
  64 rows the activations are staged once per CTA in shared memory (P7-4). When the outputs are split along K,
  a separate kernel sums the partials (P7-4) from two rows up. The split does not depend on the number of rows,
  so a token's row is bit-identical whether it is computed alone (decode) or among verify or batched rows
  (before v0.6.2 one-row calls split more finely, and plain decode differed from verify). CUTLASS's 128 x 128 tiles reached 0.08 to
  0.9 TB/s on these shapes; the skinny GEMMs reach 1.3 to 1.67 TB/s.
- **One CUDA graph per step, chained with PDL.** Every kernel triggers its dependents first and then waits for its
  predecessor (`griddepcontrol`), so the next GEMM is resident and prefetches its weights into L2 while the
  previous kernel finishes. Loads that do not depend on the previous kernel (weights, the GDN state, positions,
  RoPE tables) are issued before the wait. Positions and the sampling inputs live on the device, so the graph does
  not change between steps.
- **Fused small kernels**: RMSNorm with the activation quantization, residual adds in GEMM epilogues, q / k norm
  with RoPE and the KV quantization and page write, the attention gate with quantization, GDN's convolution, gates
  and recurrent update in one kernel.
- **Decode / verify attention** (`attention.cu`): split-KV over fixed 32-key chunks (42 splits, one wave), so
  every query row (all tokens of a step x 6 query heads per KV head) reads the KV once. Producer warps copy chunks
  with cp.async and convert FP8 / NVFP4 to the MMA type in shared memory; compute warps pack the (token, head)
  columns into n8 tiles (P4-13, P4-14). With the NVFP4 KV cache the MMAs are block-scaled FP8 (P7-7): the verify
  step is no longer MMA-bound, and a 131K-token verify layer takes 130 instead of 200 us. Because the split of the
  keys does not depend on the number of rows, a token's row is bit-identical whether it is decoded alone or
  verified with seven others.
- **GDN decode and verify** share one kernel (a cluster of 4 CTAs per head). The verify step does not write the
  state; see [§7](#7-speculative-decoding).
- **Host interaction**: the inputs and outputs of a step (token ids, random numbers, accepted tokens) are in mapped
  pinned memory. The engine queues the next speculative step before the host has read the current one
  (`Q27_SPEC_PIPELINE`); if the host decides not to continue, the queued step is discarded at the cost of at most
  one step.

## 7. Speculative decoding

The default draft is [DSpine](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16): DFlash2's backbone without the
convolutions, block-causal, trained with an 8,192-token window (served with 2,048, `Q27_DRAFT_WINDOW`: no fewer accepted
tokens at a 32K context, shorter steps), and after every layer a code bridge that writes each position's
predecessor into it. A step drafts up to 15 tokens; the top-16 candidates of each position are scored again with the
last layer's write redone for every candidate of the predecessor (a 16 x 16 table per position), and the selector
below walks that table. A sequence verifies 16 rows while its tokens per step stay high and 8 otherwise
(`Q27_SPEC_ADAPT`). In batched steps each sequence verifies 4, 8, 12 or 16 rows of its own (`Q27_SPEC_ADAPT_BATCH`):
the rows are packed, the kernels take each lane's first row and count, and every few steps (8) the engine moves one
lane's rows at a time while that raises the step's expected tokens per ms, from each lane's tokens per step at
the widths it ran (moving averages; untried widths extrapolated) and a model of the step time (about 11 + 0.18 per lane + 1.1 per 16 rows begun + 0.11 per row ms; the GEMMs step up
every 16 rows). The kernels read the split from device memory (`Q27_BATCH_DEV_ROWS`): the step's graph copies it
from a host buffer the engine fills before each launch, and is cached per shape (requests, total rows, longest
request's rows), so a new split runs in the same graph. After the draft, each lane may verify
fewer rows than it drafted (`Q27_SPEC_CUT`): a small kernel turns each lane's table into its expected tokens at every
width (a logistic accept model per position, on the largest probability and the entropy of the row, carried through
the walk's distribution), the host picks the prefixes that maximize the expected tokens minus the recent tokens per ms
times the verify's time (a DP over the total rows), and the verify runs on those rows. The draft and the verify are two
CUDA graphs. `SPEC=dflash2` selects DFlash2, described next.

The DFlash2 draft is [DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2): five non-causal "block diffusion"
layers that read the target's hidden states from five layers, attend to the last 2,048 tokens and propose 7 tokens
in one pass; a low-rank selector chooses among the top-16 candidates at each position. One step drafts 7 tokens
from an anchor and verifies all 8 rows in one forward of the target.

- **Draft in NVFP4.** Its 36 linear layers are quantized at load time (1.2 GiB instead of 3.6). Acceptance is the
  same as with BF16 or FP8 weights and the step is 0.35 ms faster.
- **Draft vocabulary.** The selector's codebook and the draft's lm_head are restricted to 128K token ids
  (`bench/draft-vocab/vocab-128k.txt`), counted from the model's own outputs in Japanese, English and code
  (`tools/draft_vocab.py`). A token outside it can never be proposed, which only lowers acceptance; the output
  distribution is unchanged.
- **Chain, not tree.** Trees of 2 or 4 paths accept 4 to 23% more tokens per step but make the step that much
  longer; lookup drafting (copying from the prompt) adds nothing to an 8-row chain. Both exist behind switches
  (`Q27_SPEC_PATHS`, `Q27_LOOKUP`); see [decisions.md](decisions.md#speculative-decoding).
- **GDN without state copies.** Verifying 8 rows of a recurrent layer usually needs the state after each row
  (8 state copies per request, 0.9 GiB with DFlash2 in other engines). Here the verify step reads the committed
  state and writes nothing. It saves the small per-token inputs of the recurrence (k, v, beta, g; a few KB per
  token and layer), and the next step's GDN kernel first replays the accepted tokens onto the state, in the same
  kernel and before its PDL wait. One state slot per request is enough.
- **Position-keyed sampling.** A sampled token is a race keyed by the request's seed and the token's position in the
  sequence: each candidate of the row (after temperature, penalties, top-k, min-p and top-p) gets an exponential
  variate from a hash of (seed, position, token id), and the largest probability / variate wins, which is an exact
  draw from the row's distribution. A draft token is accepted when it equals the target's own draw at its position,
  so the output has the target's distribution exactly (chi-square tests in `scripts/spec_sampling_test.py`) and, for
  a seed, is the same tokens as plain decoding, whatever the drafter, the draft depth, the batch or a preemption
  ([decisions.md](decisions.md#sampling)). With greedy decoding, speculative and plain decoding give identical tokens
  (`scripts/bench_spec.py --check-greedy`), with the default settings since v0.6.2 (the skinny GEMMs' split above).
- **Penalties on the device.** Presence and frequency penalties count each sequence's output tokens in a
  vocabulary-sized array on the device (1 MiB per sequence), updated by the accept step itself, so pipelined
  steps need no host round trip. A verify row also counts the draft tokens on its own path, so every row sees the
  history plain decoding would have had, and acceptance stays lossless. The draft's candidate selector takes the
  same penalties on its proposals (the counts plus the tokens already chosen on the walk), so the drafts follow
  the penalized target instead of the repetitions the penalties suppress. The penalties are applied to the 64
  highest logits of a row (one small kernel that re-sorts them), and top-k is taken from those. Requests without
  penalties run the same kernels and graphs as before (`scripts/penalty_test.py` checks the tokens against a host
  implementation and speculative against plain decoding).
- **Logprobs from the verify rows.** With `logprobs` the step also writes, for each token it outputs, the raw
  log-softmax of the row the token came from (before the temperature, penalties and cuts, as vLLM's default) and
  that row's top entries (up to 20). A small kernel after the accept step computes the log-sum-exp of the accepted
  rows only; the top entries come from the sorted lists the sampler takes anyway (a longer list when more are asked
  for, or a copy made before the penalties re-sort them). The results go to mapped host memory by step parity like
  the tokens, so pipelined steps do not overwrite them. Requests without logprobs run the same kernels and graphs
  (`scripts/logprobs_test.py` checks the values against the decode path's log-softmax and speculative against plain
  decoding, `scripts/batch_test.py check --logprobs` batched lanes against each alone).
- **Logit bias and `min_tokens` on the device.** A sequence's `logit_bias` is a list of up to 300 (token, value)
  pairs in device memory (kept with the sequence when it is parked), added to its rows' logits by one small kernel
  before the grammar mask, top-k and penalties; the whole vocabulary is open to it, so a positive bias can raise a
  token from anywhere. The same list carries `min_tokens` as a position: a verify row whose token would come before
  it gets -inf at the end-of-sequence ids, so the ban ends exactly at the right token within a step. The draft's
  selector adds the bias to its candidates, so banned tokens are not proposed. Requests without them run the same
  kernels and graphs as before (`scripts/bias_test.py` checks the tokens against a host implementation, speculative
  against plain decoding, batched lanes against each alone, and `min_tokens` at the exact token).
- **Stops at EOS and `max_tokens`.** A step never commits tokens past them, so the end of a generation is a clean
  prefix of the next turn's prompt ([§9](#9-prefix-cache)). With `ignore_eos` the end-of-sequence ids are ordinary
  tokens of the step.

Acceptance depends on the text: about 6 tokens per step on JSON, 4.5 to 5 on code, 3.5 on English prose and less
on Japanese prose (a property of the draft model, also seen in other engines).

## 8. Prefill

Prefill runs in chunks of 2,048 tokens through the same weights.

- **GEMMs** (`gemm_mma.cu`, P5-12): the engine's own kernels on `mma.sync` with 128 x 128 tiles, TMA loads into a
  ring of shared-memory stages filled by a producer warp, 8 MMA warps and TMA stores (or TMA reduce-adds for the
  residual) in the epilogue. NVFP4 reads the swizzled block scales in place; E4M3 runs the block-scaled MXFP8 MMA
  with unit scales (P5-11: bit-identical to the plain FP8 MMA and twice as fast on this GPU); BF16 (draft context,
  vision) any N and K. The MLP's gate | up GEMM writes silu(gate) * up NVFP4-quantized from its epilogue. FP8
  layers with per-output-channel weight scales and per-token activation scales (unsloth's and Red Hat's
  checkpoints) take their own instantiation of the fp32 epilogue (acc * weight scale * activation scale), so the
  other instantiations compile to the same code as before. Results
  are bit-identical to those of CUTLASS's SM120 kernels, which they replaced: at 400 W they were 2.5-7% faster on
  most prefill shapes (gdn z 1.8-2.7% and BF16 0.5-1% slower) and the prefill 0.6% / 0.0% faster at 19K / 73K. The K
  loop keeps its stage arithmetic on the uniform datapath, the producer warp issues its loads from one elected lane
  without a branch, and the tiles go N fastest unless the weights exceed L2. The GEMMs run at the power limit (P5-3), so instructions and bytes, not stalls, set their speed.
- **Attention** (`attention.cu`, flash attention on tensor cores, `QJET_ATTN_FP8`):
  - FP8 KV cache (mode 2): Q K^T and P V on FP8 MMAs; K and V as stored, Q with a per-row scale, P scaled by 256
    into E4M3. Exponentials in f16x2 with base 2, masking only on the diagonal chunk (P5-10).
  - NVFP4 KV cache (mode 3, default): Q K^T on the native FP4 MMA with K as stored and Q quantized to NVFP4, and
    P V in FP8. V is converted from NVFP4 to E4M3 once per layer and call into a staging buffer (1 KiB per token
    of context), instead of once per CTA (P7-8).
  - FP8 K + NVFP4 V (PK-7): mode 2 with K as stored and V from the same staging buffer.
  - Tiles follow absolute positions (64-token blocks, blocks ending past 1,024 split their keys in two), so a row's
    result does not depend on where a chunk starts.
- **GDN**: a chunked delta rule with chunks of 64 (WY representation: (I + L)^-1 per chunk in FP32 by forward
  substitution, the inter-chunk state update on BF16 MMAs and delta from (I + L)^-1 on F16 MMAs; P5-2, P5-14). Chunk boundaries are fixed at multiples of 64
  absolute positions, and so are the prefill chunk boundaries and the checkpoints. A prefill resumed from a
  checkpoint is therefore bit-identical to one that ran through.
- **Draft context**: only the last 2,048 tokens of a prompt go through the draft.
- **Logits** only for the last token.

At 19K tokens prefill runs at 11,295 tok/s; at 194K, 5,875 tok/s, where attention takes most of the time.

## 9. Prefix cache

In a hybrid model, attention's KV cache can be reused from any position, but the GDN state exists only where it
was saved. The cache is therefore a list of **checkpoints**: a token sequence `[0, pos)`, the KV pages that cover
it (reference-counted, shared between checkpoints of the same conversation) and a copy of the state (GDN in FP32,
convolution, the draft's context ring: 189.9 MiB).

- **Where checkpoints are taken**: at message boundaries the server marks (the end of the first message, which
  holds the system prompt and tools; the starts of the last message and of the generation prompt), after the last
  blank line of a final user message (a document followed by a question: a second question about the same document
  reuses all of it; without this the generation prompt's checkpoint, rounded down to 64, often fell just past the
  document and the next question resumed from the last interval checkpoint, up to 8,192 tokens back), where the prompt diverges from the previous
  one, every `CHECKPOINT_INTERVAL` (8,192) tokens inside a long prompt (the last four), and at the end of each
  generation. Positions are rounded down to multiples of 64 ([§8](#8-prefill)).
- **Where they are kept**: in pinned host memory (`STATE_HOST_CACHE`, 4 GiB = 21 checkpoints). Saving copies the
  state to one staging buffer on the GPU and then to the host on a copy stream; restoring copies from the host
  (4 to 6 ms). Eviction is LRU, and the KV pool also reclaims pages from the least recently used checkpoints.
- **Lookup** is a linear scan with `memcmp` over the token sequences; there are at most a few dozen checkpoints.
- **Exactness**: the state is kept in FP32 and the boundaries follow the GDN chunks, so a request resumed from a
  checkpoint produces exactly the tokens it would produce without the cache (`scripts/prefix_cache_test.py`).

An agent's turn after a 20K-token conversation reaches its first token in about 0.2 s: everything but the new tool
output and user message comes from the cache.

## 10. Scheduler and concurrency

Up to `MAX_SEQS` (8) requests are in the engine at once. One of them owns the "running" state buffers; the others
are parked ([§5](#5-memory-plan)). KV pages stay where they are; only the state moves, by an in-place swap with a
parking area (about 1 ms).

- **Batched decode** (P6-10): all requests in decode advance in one speculative step. Request z is lane z: its
  8 verify rows are rows 8z to 8z + 7 of every row buffer, so the GEMMs have up to 64 rows and read the weights
  once. Attention, GDN, the draft and the acceptance run as kernels with the lane as a grid dimension; each lane's
  state is passed by pointer (the running buffers or a parking area), so nothing is copied. Each request's tokens
  are bit-identical to running it alone (`scripts/batch_test.py check`), and the kernels of a single request are
  unchanged down to the SASS.
- **Prefill and decode interleave by time**: prefills go first, shortest remaining first (so an agent's short warm
  turn is not stuck behind a long cold prompt), one chunk at a time, and every second of prefill gives the decoding
  requests `DECODE_SHARE` (0.5) seconds.
- **Admission** (P7-14): a waiting request starts only if fewer than `target_seqs` requests run (settable through
  `/admin/concurrency`), the KV pool has room for every running prompt plus `KV_RESERVE_TOKENS` (4,096) of output
  each and one more parking area (`ADMIT_KV`), and, if `MIN_SEQ_TPS` is set, one more request would not slow each
  below it (measured per number of requests). Requests start in arrival order.
- **When the KV pool runs out anyway**, the most recent request is suspended: its state becomes a checkpoint, its
  pages go back, and it returns to the head of the queue to resume from the checkpoint once there is room.
- **Requests sharing a prefix** that arrive together: the later one waits until the first has passed the shared
  part, then hits the cache.

A step takes 12.4 / 13.8 / 16.4 / 22.0 ms for 1 / 2 / 4 / 8 requests at short contexts, which is why eight
requests decode about 4.5 times as many tokens per second as one.

## 11. Vision tower

`VISION=host` (the default) keeps the vision tower's BF16 weights (0.86 GB) in pinned host memory. The ViT runs
stage by stage (patch embedding, 27 blocks, the merger), with each stage's weight matrices copied into one of two
staging buffers on a second stream while the previous stage computes. The staging buffers and the ViT's
activations reuse the prefill arena, so images cost almost no VRAM (192 tokens of KV pool). A 1024 x 1024 image
takes 47 ms (43 ms with the weights in VRAM, `VISION=bf16`); outputs are bit-identical between the two.
`VISION=fp8` keeps E4M3 weights (per-row scales) in VRAM: 0.43 GiB, slightly less accurate, faster only for small
images.

- The image processor is the checkpoint's own, so the inputs match the reference. The server reads only each
  image's size from its header (enough for the grid and the token ids) and passes the encoded image on; the engine
  process decodes and resizes (PIL bicubic, as transformers' PIL backend, on 8 threads with the same pixels as one
  call) only the images it has to encode, starting while the request waits. A chat client resends the whole
  history every turn: the images in a cached prefix cost nothing then (a follow-up turn with three 12 MP photos in
  its history: 1.2 s before, 55 ms). The engine normalizes the resized uint8 RGB ((x - mean) / std in
  fp32) and arranges the patches (2x2 merge blocks, repeated over the temporal patch) on the GPU, bit-identical to
  the processor's fp32 `pixel_values` rounded to BF16. A 2048 x 2048 image is 12 MB to send instead of 100 MB of
  fp32 patches, and the 0.3 s that numpy took for those on the CPU is gone.
- Image tokens enter the prompt as out-of-vocabulary ids derived from the image's content. The prefix cache, which
  compares token ids, therefore distinguishes images without any change and skips encoding images that are already
  in a cached prefix. The embeddings are written to a pinned host table (`IMAGE_TOKENS` rows of 10 KiB) that the
  embedding gather reads. The table holds only the images near the prefill call about to run: before each call the
  engine process encodes the images and video pairs it may reach (under two prefill chunks) into rows of images the
  prompt has already passed, so a request may hold any number of images, as an agent's history of screenshots
  grows. An image the prompt runs again (its cached prefix was evicted) is encoded again.
- M-RoPE: rows of an image get (t, h, w) positions; after the last image, positions continue as position + delta
  (one device integer), so decode and the speculative graphs are unchanged, and text-only requests are
  bit-identical to the text path.

**Videos.** The checkpoint's video processor samples 2 frames per second (4 to 768, an even count), resizes all of
them to one size and caps the pixels per frame as qwen-vl-utils does (at most 768 tokens per pair of frames, 12,288
per video; transformers' default from v5.22; `VIDEO_MAX_TOKENS` and `VIDEO_MAX_FRAMES` raise the bounds of a video).
Each pair of frames (the temporal patch) is, to the language model,
an image of its own after its time as text, `<1.3 seconds><|vision_start|>...<|vision_end|>`, with the M-RoPE
positions of an image (transformers' `get_rope_index` splits a video the same way), so the engine's image path
takes it unchanged. In the vision tower a pair differs from an image only in that its patches take the two frames
over the temporal patch instead of one image twice; attention, position embeddings and RoPE stay within the pair.

- The vision tower encodes many pairs of one grid in one pass (attention over each pair's patches: the third
  grid dimension of the attention kernel): the pairs one prefill call reaches, as many as `IMAGE_MAX_PIXELS`
  holds, so a 5-minute video's 300 pairs take a few weight streams (about 20 ms each with `VISION=host`) instead of
  300. The result is bit-identical to one pair per call. The frames are decoded once and kept until the prompt
  has passed the video.
- The engine library reads the container itself (`engine/src/common/video_mp4.cc`: MP4 / MOV, fragmented files and edit
  lists included; every offset and count checked against the file; `engine/src/common/video_mkv.cc`: Matroska / WebM on
  libwebm's `mkvparser`, the frame rate from `DefaultDuration` as libavformat rounds it, else from the frames'
  timestamps; compressed frames (`ContentEncoding`) are refused) and decodes on NVDEC through the driver's
  `libnvcuvid` with its bitstream parser (H.264, HEVC, AV1, VP9; 8 or 10 bits; 4:2:0, and 4:2:2 / 4:4:4 where NVDEC
  decodes them: H.264 and HEVC 4:2:2, HEVC 4:4:4 on an RTX 5090; `engine/src/common/video_nvdec.cu`). A rotation in the
  container (an MP4 track's display matrix, Matroska's `ProjectionPoseRoll`, in quarter turns) is applied as FFmpeg
  applies it: the frames are resized to the turned size and then turned, so a portrait phone video comes upright. No
  FFmpeg: PyAV's wheel doubled the serving image. The server reads the frame count, rate and size from the header
  (`q27_video_probe`, no GPU), enough for the plan (the frames, the size, the token ids and the times); the engine
  process decodes the videos it has to encode while the request waits. Pairs in a cached prefix are not encoded
  again, nor decoded: the decode starts at the closed key frame before the first pair past the prefix (asking a
  4K, 60-second video again with a new question decodes 0.24 s instead of 2.5 s).
- Only the sampled frames leave the decoder: the parser queues four pictures ahead, so decoding overlaps the
  mapping of a wanted one, which is converted to RGB (BT.601 / 709 / 2020 per the stream, each pixel taking its
  2x2 block's chroma as FFmpeg's default conversion does, which is what the reference readers give the model) and
  resized on the GPU in one pass per axis, PIL's bicubic bit for bit (fixed-point weights computed as
  `libImaging/Resample.c` does). Only the resized frames (at most 75 MB for a video) go to host memory, for the
  vision tower's input path.
- Under WSL2 a decode first wakes the GPU (`wake_gpu`): a CUDA context created and destroyed at once raises it to
  P1 for about 6 s, without a clock or power setting. It costs about 0.1 s and, for that long, 0.5 GiB of device
  memory, at most once in 2 s (`QJET_NVDEC_WAKE`; not part of the decode times below). Without it a decode starting
  in P8 could hang until Windows reset the engine (TDR), and the process lost its CUDA context. A decode that loses
  the context all the same returns -4 (`videoproc.DeviceLost`): the engine process exits, the request gets HTTP 503
  (not the 400 of a broken video) and the server starts a new engine.
- One decoding session keeps one NVDEC engine busy (the RTX 5090 has two): a video of 256 frames or more is cut at
  closed key frames (IDR / BLA, not CRA) into one part per engine, decoded at once; a part that shows another number
  of frames than its samples (an open GOP after all) makes the video decode again in one part. 60 s at 30 fps,
  120 frames sampled: 4K AV1 10-bit in 2.65 s (CPU time 1.3 s; FFmpeg on 24 CPU threads: 8.98 s, 43 s of CPU time),
  4K HEVC 10-bit 2.01 s (6.61 s), 1080p H.264 at 20 Mbit/s 1.01 s (1.28 s). Through the API, the 4K AV1 video
  (11,954 prompt tokens) answers in 5.7 s.

## 12. API server

`frontend/server.py` (asyncio, standard library HTTP) implements OpenAI chat completions, completions and the
Responses API (for Codex), and Anthropic messages and count_tokens (for Claude Code), all with streaming.

- The chat template is the checkpoint's Jinja template; reasoning (`<think>`) and tool calls (Qwen's XML format)
  are parsed by one state machine for streaming and non-streaming responses, and tool calls stream one by one.
  The state machine splits only at the marker tokens (the detokenizer writes them as private-use characters):
  the same strings written as ordinary tokens, as the model quotes them in code or in a log it repeats, stay text.
- Special tokens' strings in what a client writes (system, user and tool messages, tool definitions) stay text:
  they are marked before the template renders and encoded without the added tokens, so only the template opens
  and ends turns and places images (`Tokenizer.prompt_ids`; assistant turns, the model's own output, keep theirs).
- **Forced tool calls** (`tool_choice` naming a tool, or requiring any): the request carries tokens the output must
  continue with, `<tool_call>\n<function=name>\n` (for any tool, up to `<function`, as `=name` is often one token).
  Without thinking they follow the prompt at once. With thinking they follow the reasoning: when `</think>` comes
  out, the scheduler drops the step's tokens after it, turns the sequence's state into a prefix cache checkpoint (as
  a preemption does) and runs the prompt, the output and the forced tokens as a new prompt. The checkpoint matches
  when the tokens the step committed past `</think>` were the forced ones (the model was about to call a tool);
  otherwise the reasoning is computed again from an earlier checkpoint (about 0.1 s per 1,000 tokens). The forced
  tokens are output tokens (usage, logprobs with logprob 0) and go through the same parser.
- **Structured output** (`response_format`, Responses `text.format`, vLLM `structured_outputs`, Anthropic
  `output_config.format`): the server compiles the format to an llguidance grammar (a JSON schema, any JSON object,
  a regex, a choice or a Lark / GBNF grammar; with tools and `tool_choice: auto`, also tool calls) and the scheduler
  matches every output token against it, from the start or, with thinking, after `</think>`. A masked sequence's
  speculative step runs in two parts: the draft (a graph of its own), then the host writes one bitmask per verify row
  (row i: what the grammar allows after the row's path, the drafted tokens it does not allow leave later rows open),
  and the verify graph copies them to the device and sets the disallowed logits to -inf before the top-k. The target
  distribution is the masked one (as vLLM: mask, then temperature, penalties and cuts) and the draft's proposals stay
  as they were, so the accept step stays lossless; a disallowed draft token is always rejected. No step is launched
  ahead while masked (that saves 0.07 ms per step); the masks cost about 0.07 ms of CPU per step, and the step about
  0.35 ms more in all. Sequences without a format run the graphs they ran before; in a batched step only the masked
  lanes' rows are masked. When the reasoning ends, the step's tokens after `</think>` were sampled without the masks:
  they stay if the grammar allows them (the engine masks from the next step on), else the sequence restarts from the
  prefix cache before the first one it does not allow. Logprobs are those of the masked logits.
- Anthropic `thinking` is honored; with `display: omitted`, the reasoning travels in the signature so that the next
  turn's prompt (and the prefix cache) still has it.
- The server marks message boundaries for the prefix cache and reports, per request, how many tokens came from it.
- OpenAI chat completions and completions also return llama.cpp's `timings` object (`cache_n`, `prompt_n`, `prompt_ms`,
  `predicted_n`, `predicted_ms` and the rates), on the response or the last streamed chunk, which front-ends such as
  llama-swap read (`prompt_ms` includes the vision tower for the images it encodes). With a draft, `draft_n` is 7 per verify step and `draft_n_accepted` the step's tokens minus the
  bonus token, as llama.cpp counts them; they are left out without a draft and with `Q27_SPEC_PATHS` above 1.
- `/metrics` exposes Prometheus metrics; `/admin/concurrency` reads and sets the admission settings. There is no
  authentication: the server is meant to listen on 127.0.0.1 for one user.
- `/ui` is a stats page (`frontend/stats.py`, `frontend/ui/index.html`): the engine process sends a snapshot of its
  requests, KV pool and device memory every 0.5 s while it works and its memory plan once at startup
  (`q27_memory_report`); the server adds NVML samples and a log of requests and engine events, and streams them to
  the page as server-sent events. The page (and `POST /admin/engine`) also stops, starts and restarts the engine
  process: it holds all the VRAM, the server none.
- `/chat` is a chat page (`frontend/ui/chat.html`, one file with no external resources) that calls
  `/v1/chat/completions` from the same origin and keeps conversations in the browser's `localStorage`.
- Start settings (`frontend/launch.py`): an engine can start with other weights, KV type, draft, vision tower,
  `MAX_SEQS`, `MAX_TOKENS` or VRAM budget. What each leaves for the context comes from the engine's own memory
  planner: `q27_plan` runs the constructor's planning (the pools, `MAX_TOKENS_FIT`, the KV pool) for a given free
  and total device memory and stops before the first CUDA call, so the prediction is the startup log's numbers
  exactly. A helper process runs the plans, since each sets the environment the engine reads.
- Loading (`engine/src/common/prefetch.cc`): the loaders plan the byte ranges they read, `QJET_LOAD_THREADS` threads read
  them ahead into pinned slots (the embedding straight into its pinned table), and the loaders upload them in plan
  order as before. The prefix cache's pinned state slots (4 GiB) are allocated after startup, one by one while the
  engine is idle (`q27_cache_grow`) or when a checkpoint needs one.

## 13. Correctness

The engine is checked against `reference/`, a PyTorch implementation of the model that dequantizes the checkpoint
and computes plainly.

- **Kernels.** Unit tests (`engine/tests/`) compare every kernel with PyTorch, including boundary cases of pool
  sizes and offsets. The reference model's numerics follow transformers' implementation of the architecture, and
  its activation quantization can be switched off (`golden.py --no-act-quant`) to separate logic errors from
  rounding.
- **W4A4 logits are not reproducible bit for bit across implementations.** A different summation order flips the
  rounding of an FP4 or FP8 activation, and 64 layers amplify it. The reference model itself, run with an FP8
  instead of a BF16 KV cache, differs from itself by a mean KL of 0.036 and 89% top-1 agreement over the golden
  positions. The engine is accepted when its distance to the reference is of the same size: mean KL <= 0.05, top-1
  >= 88%, positions with KL > 0.5 <= 1% (`reference/golden.py`, [benchmarks.md](benchmarks.md)).
  Engine and reference must run the same number of lm_head terms: both take two by default (KL 0.028 between them),
  while the published recordings of NVIDIA's checkpoint have one, as do the floor and the limits above
  (`Q27_LM_HEAD_A4X2=0`, `golden ref --lm-head-terms 1`).
- **Invariants that are tested bit for bit** (they keep the tests simple and catch logic errors that the noise
  above would hide):
  - a verify row equals the decode of the same token (speculative and plain greedy decoding agree),
  - a request in a batch equals the request alone,
  - a prefill resumed from a checkpoint equals the prefill that ran through, at any 64-aligned boundary,
  - parking, swapping and moving KV pages change nothing, nor does lending KV pool memory for a video decode
    (`scripts/lend_test.py`) or mapping the pool through VMM (golden identical with `QJET_KV_VMM=0`),
  - `VISION=host` equals `VISION=bf16`.

  One caveat: the skinny GEMM splits K differently for one row than for several (it is faster), so a decode row
  and a verify row of the same token can differ in the last bit. Tests that compare across row counts set
  `QJET_SKINNY_EXACT=1`; the verify rows of a step and the rows of a batch always use the same split. Likewise tree
  verification (`Q27_SPEC_PATHS` > 1) runs its attention on CUDA cores while decode and chains use tensor cores, so
  the tests set `QJET_ATTN_TC=0` for trees; with it, greedy trees match plain decoding and the chi-square tests pass.
- **Speculative sampling** (`scripts/spec_sampling_test.py`): for each of many seeds, speculative and plain decoding
  must give the same tokens, and the first token's frequencies over the seeds must match draws from the row's own
  probabilities (chi-square test).
- **Quality options** (weights, KV cache type, attention numerics) are judged on the BF16 original's distributions
  (golden), GSM8K, BFCL, needle retrieval, a Japanese set and images ([benchmarks.md](benchmarks.md#quality)).

## 14. Qwen4-35B-A3B

`engine/src/models/qwen4/` (`libqwen4.so`) runs Qwen4-35B-A3B from unsloth's GGUF files. It shares the server, the
scheduler, the memory budget, the GGUF block kernels, GDN, sampling, the grammar masks, the vision tower's loader
(`common/mmproj.cc`) and video decoding with Qwen3.8-27B; the forward pass, the KV layout, the prefix cache and the
drafters are its own.

**The model.** Hidden size 2048, 40 layers: three GDN layers and one Qwen Sparse Attention (QSA) layer, ten times.
QSA has 16 query and 2 KV heads of 256; an indexer (4 heads of 128) scores the context in groups of four tokens and
each query attends to the best 2,048 tokens only. Every layer's MLP is a mixture of 256 experts of which 8 run per
token, plus a shared expert. The residual stream is four streams of 2048 mixed by learned hyper-connections around
every attention and MLP. An n-gram embedding table (bigrams and trigrams, 10 million rows) adds to the token
embedding. The BF16 checkpoint is 113.6 GB.

**Where it lives.**

| Part | Format | Where |
| --- | --- | --- |
| Experts and the other projections | the GGUF's blocks as they are (`UD-Q4_K_XL`: experts Q4_K to Q6_K, the other projections Q8_0), int8 tensor cores with q8_1 activations as for Qwen3.8-27B's GGUF | 24.7 GB of VRAM |
| n-gram embedding table | IQ4_NL, 11.5 GB | pinned host memory; the GPU reads the 16 rows a token needs (72 bytes each) over PCIe, inside the CUDA graph, on a side stream during prefill |
| KV cache | `KV_DTYPE` (FP8 by default) for K and V, FP8 indexer keys (`QWEN4_IDX_DTYPE`) | 10 layers, 12,160 bytes per token with FP8: 262,144 tokens with four requests |
| Recurrent state | GDN and the convolutions of the 30 GDN layers | 88 MiB per request, parked as with Qwen3.8-27B |
| Drafter | DFlash 2 (RadixArk) or the MTP layer of llama.cpp's MTP GGUF (`QWEN4_SPEC`), one of them loaded | 0.8 GB or 2 GB |

The table is the reason this model fits on a 32 GB card: in VRAM it would leave no room for a KV cache. A token
reads only 16 of its rows, so PCIe carries little, and reading it from the GPU with no round trip keeps decode in
one CUDA graph.

**A 1M-token context: the KV cache in host RAM** (`QWEN4_KV_RAM_GIB`). The model's native context is 1,048,576
tokens; its KV cache would take 12 GB. The KV pool is a set of CUDA virtual-memory arrays (a K, V, raw-key and
pooled-key array per attention layer, indexed by page): when the VRAM pages run out it maps the next range of every
K, V and raw-key array to pinned host memory (`cuMemCreate` with a host location, 65,536 tokens at a time, one
allocation per array since WSL2 allows a process about a thousand), while the pooled keys of those pages stay in VRAM.
The page tables and the kernels are unchanged: the selection reads the pooled keys of every group in VRAM, and the
attention reads the 512 groups it picks wherever their pages are, over PCIe for host pages (scattered 2 KiB reads run
at 27–29 GB/s). Decode selections change a lot from one token to the next (50–74% of the groups stay, and only
10–19% are among the last 4K tokens), so caching recent or recently selected groups in VRAM would save little; reading
host pages directly costs about 7% of decode at 146K tokens with three quarters in RAM. Prefill is different: each
of a chunk's rows picks its own 512 groups and together they read nearly every page many times. A prefill layer
therefore copies the sequence's host pages into a VRAM staging range first (one allocation mapped into every layer's K
and V arrays, as many pages as one request may have in RAM: about 1 GB at 1M tokens) and its attention reads them
through a page table that points there; the pages written before the chunk are copied on a side stream while the
three GDN layers before the attention layer run. A smaller range (`QWEN4_KV_STAGE_MIB`, the most-read pages staged and
the rest read over PCIe) was 6–16 times slower at prefill. The pool takes host pages only after the VRAM, and returns
them when a reset leaves them free (checkpoint pages move down into VRAM first).

**Steps.** Decode and speculative verify run batched steps over the requests in decode, as with Qwen3.8-27B (each
request's tokens and logprobs are the same as alone). The experts each request routes to differ, so a step's MoE
reads grow with the requests: a step of four takes about 2.3 times one request's. Prefill runs in chunks; at 16K
tokens about half of its time is the dense and grouped MoE GEMMs (power-bound at 400 W), the rest the norms and
hyper-connections, QSA, GDN and the table reads.

**Prefix cache.** As Qwen3.8-27B's ([§9](#9-prefix-cache)): a checkpoint is the sequence's state regions (the
parking area's layout, 88 MiB: GDN and convolution state, the drafters' rows) copied to a pinned host slot, plus
references to its KV pages, which are reference-counted and shared with the sequences that resume from it. The
prefill ends a chunk at each planned position (the server's message boundaries, `CHECKPOINT_INTERVAL` multiples) and
saves one there; a finished request and a suspended one are saved too. A restore copies only the pages the sequence
will write: the partial last page, and with MTP the pages from its first pending row on (the MTP writes those cells
once the next token is known, which differs between sequences). Pages only checkpoints hold count as free for
admission and are evicted oldest checkpoint first.

**Correctness.** There is no reference recording of the BF16 model; the engine is compared with llama.cpp on the same
GGUF (next-token distributions of a prefill and of decoding: KL 0.053 and 0.034 with the FP8 KV cache, where
llama.cpp's own prefill and decode differ by 0.027) and each part with a reference written from the model's
definition. The bit-for-bit invariants of [§13](#13-correctness) (speculative and plain decoding, a request in a
batch and alone, parking) are tested by `scripts/qwen4_test.py`.
