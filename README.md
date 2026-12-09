<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/qjet-logo-dark.svg">
  <img alt="QJet" src="docs/images/qjet-logo-light.svg" width="340">
</picture>
</h1>

**Qwen on one RTX 5090.** QJet is an inference engine for one NVIDIA RTX 5090 (32 GB, SM120) and nothing else,
written from scratch in C++ / CUDA with a small Python server in front. It serves OpenAI- and Anthropic-compatible
APIs with images and videos, so coding agents such as Claude Code and Codex can use it as their backend. It runs
three models, chosen with one setting, `WEIGHTS`:

| Model | `WEIGHTS` | Download | Context | Decode, one request: code / JSON / prose (tok/s) | Prefill of a 152K-token prompt (time to first token) |
| --- | --- | ---: | --- | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), NVFP4 (default) | `gdnfp4` | 23 GB | 262,144 tokens, KV cache for 601,856 | 407 / 742 / 250 | 6,852 (22.2 s) |
| Qwen3.8-27B, GGUF | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` (or another quantization) | 22.7 GB | 262,144 tokens, KV cache for 521,600 | 380 / 552 / 213 | 3,203 (47.4 s) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), GGUF | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | 37.9 GB | 262,144 tokens with 4 requests at once; **1,048,576** with the KV cache in host RAM | 669 / 729 / 411 | 14,097 (10.8 s) |

All three serve up to eight requests at once (four by default for Qwen4-35B-A3B), speculative decoding (each model's
draft is downloaded with it), a prefix cache for agents' growing conversations, images, videos, tool calls,
structured output and the full 262K context, with the same API and the same settings; Qwen4-35B-A3B also its native
**1M-token context** on the one card, its KV cache going on into host RAM ([below](#a-1m-token-context-qwen4-35b-a3b)).

- **Qwen3.8-27B in NVFP4** (`gdnfp4`, the default) is the fastest way to run the 27B model:
  [juzbox/Qwen3.8-27B-NVFP4-GDN](https://huggingface.co/juzbox/Qwen3.8-27B-NVFP4-GDN), NVIDIA's NVFP4 checkpoint with
  its Gated DeltaNet projections quantized to NVFP4 as well. Quantization costs a little: golden KL 0.043 to the BF16
  original.
- **Qwen3.8-27B from a GGUF** is the closest to the BF16 original (golden KL 0.0071 for unsloth's `UD-Q4_K_XL`, the
  same as llama.cpp on the same file), at about 0.85 times the decode and 0.35–0.5 times the prefill of `gdnfp4`. Fine-tunes
  published as GGUF load the same way, and smaller files leave more room for the KV cache.
- **Qwen4-35B-A3B** is a mixture of experts with 3B active parameters: the fastest of the three, 2.1x `gdnfp4`'s prefill at
  152K tokens and 1.6x its decode on code and prose (level on JSON).
  Its 11.5 GB n-gram embedding table is read from the SSD as tokens need it (`QWEN4_PLE_IO=ram` pins it in host RAM
  instead, with 32 GB of RAM: decode 2–3% faster on Windows, 5–9% under WSL2); it is a little weaker
  than Qwen3.8-27B at parallel tool calls and Japanese ([Quality](docs/benchmarks.md#qwen4-35b-a3b-quality)).

It is not a general engine: the kernels, the memory plan and the scheduler are written for these models on this one
GPU, and each model has its own engine library over the shared kernels. That buys two things:

- **Speed.** With Qwen3.8-27B, faster than the latest [vLLM](https://github.com/vllm-project/vllm) (v0.34.0),
  [SGLang](https://github.com/sgl-project/sglang) (v0.5.23) and [NInfer](https://github.com/Neroued/ninfer)
  (`ebdc67e`, 2026-11-16) on the same card in every scenario measured: 1.2–4.0x the single-request decode,
  1.07–1.6x the throughput of eight concurrent requests, and a 152K-token prompt answered in 22 s instead of 31–51 s.
- **The full 262K context with room to spare.** With Qwen3.8-27B, a 602K-token KV cache on a 32 GB card, 2.7–6.1x what
  the other engines fit in the settings measured, with up to eight requests, images and speculative decoding all
  enabled at once; Qwen4-35B-A3B keeps 24.7 GB of weights on the card and still fits 262K tokens for four requests,
  or a 1,048,576-token request with 12 GB of host RAM.

All numbers are measured at a **400 W power limit** (the card's default is 575 W) with the same scripts:
[docs/benchmarks.md](docs/benchmarks.md) has the conditions, the dates and versions, each engine's settings and the
commands that reproduce them. At 575 W (measured 2026-10-27) the engine is only 1–2% faster for one request and
9–26% faster for prefill and eight concurrent requests, while 400 W gives 8–29% more tokens per joule
([Power limit and energy](docs/benchmarks.md#power-limit-and-energy)).

## Qwen3.8-27B against other engines

| On one RTX 5090 at 400 W | QJet (v0.7.0) | NInfer (`ebdc67e`) | SGLang (v0.5.23) | vLLM (v0.34.0) |
| --- | ---: | ---: | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s) | **407 / 742 / 250** | 295 / 385 / 202 | 242 / 309 / 176 | 164 / 185 / 131 |
| Eight concurrent requests, total (tok/s) | **1,339–1,399** (1,364–1,368 with `SPEC=dflash2`) | 1,272–1,296 | 861–869 | 901–906 |
| Prefill of a 152K-token document: tok/s (time to first token) | **6,852** (22.2 s) | 4,853 (31.3 s) | 3,004 (50.6 s) | 3,154 (48.2 s) |
| Time to first token, agent turn after a 20K-token history | **0.21 s** | 0.27 s | 0.39 s | 0.41 s |
| Follow-up question on a 73K-token document | **0.17 s** | 1.55 s | 0.51 s | 0.43 s |

Measured on the same day (2026-11-23), QJet at v0.7.0 with `gdnfp4` and its default draft (DSpine); the numbers with
`SPEC=dflash2` are in the benchmarks too.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-dark.svg">
  <img alt="Decode speed of one request (code, JSON, prose) and the total of 1, 4 and 8 concurrent requests for QJet, NInfer, vLLM and SGLang" src="docs/images/decode-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefill-depth-dark.svg">
  <img alt="Prefill speed against the position in the prompt for QJet, NInfer, vLLM and SGLang" src="docs/images/prefill-depth-light.svg">
</picture>

In prefill, the deeper into the prompt, the wider the gap: every engine's time per prompt token grows in a straight line with
the position, and attention, the growing part, costs QJet 0.91 µs per 1K tokens of position against 1.42
(NInfer), 3.0 (vLLM) and 3.1 (SGLang). Between 73K and 152K tokens of a prompt QJet prefills 5,579 tok/s,
1.4–2.5x the others' 3,907 (NInfer `ebdc67e`), 2,346 (vLLM v0.34.0) and 2,239 (SGLang v0.5.23).

- **Speculative decoding** with the [DSpine](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) block drafter (blocks of up to
  16 tokens, the verify width adapting to the acceptance; [DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) with
  `SPEC=dflash2`), batched across concurrent requests; each request's tokens are bit-identical to running it alone.
  DSpine is faster for one request on structured text (JSON 1.53x, code 1.12x; prose 0.92x). In a batch each DSpine
  request verifies 4 to 16 rows of its own, chosen from its recent acceptance; on long reasoning DFlash2 is still 3–6%
  faster with four requests at once and level with eight, so a server that mostly runs many such requests may prefer
  `SPEC=dflash2`.
- **NVFP4 weights including the Gated DeltaNet projections**
  ([juzbox/Qwen3.8-27B-NVFP4-GDN](https://huggingface.co/juzbox/Qwen3.8-27B-NVFP4-GDN), GPTQ from the BF16 original;
  the attention projections stay FP8 because quantizing them cost parallel tool calls): decode reads 14 GiB of
  weights per step, and the GEMMs and attention run on FP4 / FP8 tensor-core MMAs.
- **GGUF weights as llama.cpp stores them**: the blocks are copied bit for bit and run on int8 tensor cores, with the
  tokenizer and chat template from the file's header ([GGUF files](docs/configuration.md#gguf-files)).
- **Prefix cache** of the recurrent (GDN) state in host memory, so an agent's growing conversation and repeated
  questions on a long document are prefilled once.

## Long context on a 32 GB card

| Qwen3.8-27B | QJet (v0.7.0) | NInfer (`ebdc67e`) | SGLang (v0.5.23) | vLLM (v0.34.0) |
| --- | ---: | ---: | ---: | ---: |
| KV cache (tokens) | **601,856** | about 220,000 | 214,219 | 169,491 |
| Longest context of one request | **262,144** (the model's limit) | 131,072 | 196,608 | 160,000 |
| ... at the same time as | 8 concurrent requests, images, DSpine | 8 requests, DFlash2 | 4 requests, MTP | 8 requests, MTP |

The other engines' columns are the settings measured here with concurrency and speculative decoding, not the
largest each could start; SGLang needs other configurations for other scenarios (one request at 90K for its DFlash2
mode, 160K for eight requests). Here one configuration serves everything: the defaults.

Where the memory comes from: the weights and the draft take about 15 GiB, and the engine plans the rest once at
startup against an explicit budget (no allocator slack, no profiling run). One GiB holds about 58K tokens of NVFP4
KV cache, so every GiB not spent elsewhere becomes context:

| Choice | VRAM it saves | About this many tokens of KV cache |
| --- | ---: | ---: |
| **KV cache in NVFP4** (4-bit values, an FP8 scale per 16), with prefill attention's QK^T on native FP4 MMAs: prefill is as fast as with FP8 KV or faster | 42% of the KV cache | 1.7x the tokens of FP8 (590K against 340K) |
| **Vision tower streamed from pinned host memory**, one layer ahead of the computation (47 ms for a 1024x1024 image, output identical to keeping it in VRAM) | 0.86 GiB of weights | 40K (measured against keeping it in VRAM) |
| **Embedding table in pinned host memory**, read over PCIe one row per token | 2.37 GiB | 138K |
| **Draft model quantized to NVFP4** at load time (same acceptance as BF16) | 2.4 GiB | 140K |
| **No per-row GDN state copies** for speculative verification (the next step replays the accepted tokens instead) | 0.9 GiB per request | 52K per request |
| **Idle requests' state lent to the KV cache**: the 189.6 MiB parking area of each waiting request holds KV pages until it is needed | 1.3 GiB with `MAX_SEQS=8` | 72K (measured) |

Long prompts stay fast and accurate:

| Context | Prefill | Decode, no speculation |
| ---: | ---: | ---: |
| 73K tokens | 9,272 tok/s (7.9 s) | 87 tok/s |
| 194K tokens | 6,149 tok/s (32 s) | 77 tok/s |

Needle retrieval finds 16 of 16 facts at 190K tokens and 58 of 64 at 256K.

## Qwen4-35B-A3B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) runs from unsloth's GGUF with an engine of its own
(`libqwen4.so`) behind the same server: 40 layers of Gated DeltaNet and Qwen Sparse Attention (an indexer picks the
2,048 tokens each query reads), 256 experts of which 8 run per token, and a 10-million-row n-gram embedding table.

| On one RTX 5090 at 400 W, through the server | Qwen4-35B-A3B | Qwen3.8-27B (`gdnfp4`) |
| --- | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s) | **669 / 729 / 411** | 407 / 742 / 250 |
| Concurrent requests, total: 1 / 4 (tok/s) | **632 / 1,275–1,277** | 318 / 872–899 |
| Prefill of 19K / 73K / 152K tokens (tok/s) | **15,868 / 15,012 / 14,097** | 11,669 / 9,135 / 6,852 |
| Time to first token for a 152K-token prompt | **10.8 s** | 22.2 s |
| Requests at once, at the full 262,144-token context | 4 by default (8: 243,712 tokens) | 8 |

Measured on 2026-12-08 (Qwen4-35B-A3B on `c3c1c3c`, its defaults; Qwen3.8-27B: the 2026-11-23 runs above), the same
scripts and settings ([benchmarks](docs/benchmarks.md#qwen4-35b-a3b)).

- **Weights.** 24.7 GB on the GPU as unsloth's `UD-Q4_K_XL` stores them (the experts in Q4_K to Q6_K, the other
  projections in Q8_0), run on int8 tensor cores without requantizing.
- **The n-gram table stays on the SSD.** Of its 11.5 GB (IQ4_NL) a token needs 16 rows: a kernel hands the row ids to
  a host thread that reads them with direct I/O (kernel AIO on Linux, IoRing on Windows) behind the first layer, with a
  row cache and read-ahead of the prompt. With `QWEN4_PLE_IO=ram` the table is pinned in RAM instead and the GPU reads
  the rows over PCIe itself, inside the CUDA graph (the same outputs, a few percent faster;
  [configuration](docs/configuration.md)). Host RAM is better spent on experts moved out of VRAM
  (`QWEN4_EXPERTS_RAM_GIB`).
- **A small KV cache.** Only the 10 attention layers keep one, in FP8 with FP8 indexer keys: 12,160 bytes per token,
  so the full 262K context fits next to the weights with four requests, the vision tower and the drafter.
- **Speculative decoding** with RadixArk's [DFlash 2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter
  (`QWEN4_SPEC=mtp:2`: the model's own MTP layer, better on prose), batched across requests like Qwen3.8-27B's.
- **The same prefix cache** as Qwen3.8-27B's, with checkpoints inside a prompt (the end of the system prompt, of a
  document) as well as after each request: a later agent turn starts in 0.52 s (four agents at once: 0.21 s), and a
  new question on a 73K-token document in 0.10 s instead of 4.8 s.
- **A 1M-token context.** See [below](#a-1m-token-context-qwen4-35b-a3b).
- **What it does not do as well.** The model is weaker than Qwen3.8-27B at parallel tool calls
  (BFCL 81.5% against 90.1%, the same as llama.cpp's 80.8% on the same file) and a little at Japanese
  ([Quality](docs/benchmarks.md#qwen4-35b-a3b-quality)).

### A 1M-token context (Qwen4-35B-A3B)

Qwen4-35B-A3B's native context is 1,048,576 tokens. Its sparse attention reads only 2,048 cells of the context per
token and layer, so the KV cache does not have to be on the card: with the shipped profile `qwen4-35b-1m`
(`scripts/serve.sh up --profile qwen4-35b-1m`, or `profile = "qwen4-35b-1m"` in `config/qjet.toml`), which sets

```toml
[engine]
max_tokens = 1048576
kv_ram_gib = 12        # QWEN4_KV_RAM_GIB
experts_ram_gib = 3    # QWEN4_EXPERTS_RAM_GIB
```

the KV pool fills the free VRAM first (about 110K tokens next to all the weights) and then goes on into 12 GB of pinned
host RAM (1.11M tokens at 12,160 bytes a token). Pages in RAM are mapped into the same arrays as the VRAM ones (CUDA
virtual memory with host-located memory, under WSL2 and on Windows), so the same kernels read them over PCIe and the
outputs are the same as with everything in VRAM; only the indexer's pooled keys, which every token reads in full,
and a staging range for prefill (about 1 GB at 1M tokens) take VRAM.

| One RTX 5090 at 400 W, through the server | 1,002,176-token prompt |
| --- | ---: |
| Time to first token | 148 s |
| Decode (DFlash 2) | 154 tok/s |
| Needles found (`scripts/needle_test.py --tokens 1000000`) | 7 of 8 |

Measured on 2026-12-09 with 3 GiB of experts in RAM as well (`QWEN4_EXPERTS_RAM_GIB=3`, 339K tokens of the KV in VRAM);
the missed code is a close call of the model's ([benchmarks](docs/benchmarks.md#a-1m-token-context)).
A 146K-token prompt with 111K of it in RAM: outputs identical, prefill 10.5 s against 10.1 s, decode 7% slower (f16 KV).
On native Windows, 100K tokens with 70K in RAM: outputs identical, prefill and decode 7% slower. Shorter requests
use VRAM pages first and run as before. Details: [configuration](docs/configuration.md) (`QWEN4_KV_RAM_GIB`).

The full measurements, each engine's settings and the caveats (NInfer's memory sizing under WSL2, for one) are in
[docs/benchmarks.md](docs/benchmarks.md); [docs/architecture.md](docs/architecture.md) explains the
design and [docs/decisions.md](docs/decisions.md) lists the measured reasons behind each choice, including the
options that were tried and dropped. Task IDs in code comments (such as `P7-8`) refer to entries there.

## Requirements

- An RTX 5090 (other GPUs are not supported: the kernels use SM120 block-scaled MMAs and are tuned for its 32 GB).
- A recent NVIDIA driver for CUDA 13 (tested with 617.42), and one of:
  - **Linux or WSL2** with Docker and the NVIDIA Container Toolkit, or
  - **Windows** (64-bit, native): nothing else, the [Windows package](#windows-native) brings its own Python.
- Host RAM: at least 16 GB for Qwen3.8-27B (the engine pins about 8 GB: the embedding table, the prefix cache, the
  vision tower); 16 GB for Qwen4-35B-A3B (its n-gram table stays on the SSD, about 0.7 GB of RAM;
  `QWEN4_PLE_IO=ram` pins 11.5 GB more, `QWEN4_EXPERTS_RAM_GIB` pins what it moves out of VRAM, and a 1M context
  pins about 12 GB more for its KV cache, `QWEN4_KV_RAM_GIB`: 32 GB in all).
- Disk: the weights of the models you use (23 GB for the default, [Models and downloads](#models-and-downloads)); 280 MB
  for the serving image (an 80 MB download) or 60 MB for the Windows package (the development image, for the tests
  and benchmarks, is 20 GB).
- To download the weights on Linux: Python 3.10+ (standard library only) or [uv](https://docs.astral.sh/uv/) for
  `scripts/download-weights.sh`.

## Quick start

```bash
scripts/download-weights.sh                 # Qwen3.8-27B in NVFP4 (gdnfp4) and its draft into ./hf (23 GB)
docker compose pull serve                   # the serving image from ghcr.io (80 MB download)
docker compose up -d serve                  # serves 127.0.0.1:8000
docker compose logs -f serve                # wait for "engine ready"; the log shows the memory plan
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Another model: [Models and downloads](#models-and-downloads). A newer version: [Updating](#updating). The Windows
package needs no Docker: [Windows (native)](#windows-native).

The serving image ([Dockerfile](Dockerfile), published by [a workflow](.github/workflows/image.yml)) compiles the
engine libraries in the CUDA devel image and keeps only the result on a distroless base (glibc and libstdc++): the CUDA runtime library (the driver comes
from the NVIDIA Container Toolkit), `libq27.so` and `libqwen4.so`, Python and the server's three packages (`frontend/requirements.txt`:
tokenizers, jinja2, pillow). No compiler, PyTorch or transformers. `docker compose up -d --build serve` builds it from the checkout instead (a few minutes the first
time, then only the engine sources that changed), e.g. after changing the code.

`scripts/serve.sh up` does the same and waits until the server answers (`up --idle`: the server only, no VRAM until
the engine is started at `/ui`; `up --build`; `update`: pull first; `down`, `status`). From Windows, double-click
`\\wsl.localhost\<distro>\<path to the checkout>\scripts\windows\serve.cmd`, or put a shortcut to it on the desktop
or in `shell:startup` (`serve.cmd idle` there, to start with the logon without taking the GPU). It starts the
container in the WSL distro the checkout is in, opens the stats page, and keeps the distro running while the
container runs (WSL shuts an idle distro down, and Docker with it).

## Models and downloads

`WEIGHTS` names the weights for both the download and the server. Put it in `.env` next to `compose.yaml` so that
every later command uses it, or choose a [profile](docs/configuration.md#settings-files-and-profiles) that has them (the
Windows package: `profile` in `qjet.toml`, or **Settings** in the tray menu):

| Model | `WEIGHTS` | Downloads (into `./hf`) | Size |
| --- | --- | --- | ---: |
| Qwen3.8-27B, NVFP4 | `gdnfp4` (the default) | the gdnfp4 checkpoint (19.5 GB) and the DSpine draft (4.1 GB) | 23 GB |
| Qwen3.8-27B, GGUF | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` | the one GGUF file (17.7 GB), `mmproj-BF16.gguf` (the vision tower, 0.9 GB) and the DSpine draft | 22.7 GB |
| Qwen4-35B-A3B, GGUF | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | the two GGUF files (24.7 GB and the 11.5 GB n-gram table), `mmproj-BF16.gguf` and RadixArk's DFlash 2 drafter (0.8 GB) | 37.9 GB |

```bash
scripts/download-weights.sh --profile qwen4-35b     # its weights and drafter into ./hf
scripts/serve.sh up --profile qwen4-35b             # or profile = "qwen4-35b" in config/qjet.toml, kept for later starts
# the same with a variable: WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL in .env, then
# scripts/download-weights.sh and docker compose up -d serve (which recreates the container with it)
```

Without `--profile` or `--weights`, `scripts/download-weights.sh` downloads what the server would start with: the
profile of `config/qjet.toml` (or `QJET_PROFILE`), with `WEIGHTS` and `SPEC` of the environment or `.env` over it.

- **Resuming and checking.** An interrupted download resumes when the command is run again; every file is checked
  against its SHA-256 before it takes its final name, and files already there are not downloaded again. Before it
  downloads anything, the script reads the checkpoint's headers (a few MB) and refuses weights the engine cannot run,
  so a wrong name fails in seconds rather than after 20 GB. `--dry-run` lists the files without downloading them.
- **Where the weights go.** `./hf` is a Hugging Face cache (`hub/models--<org>--<name>/`), so it can be shared with
  other tools; make it a symlink first to keep the weights on another disk. Several models can be there at once: the
  stats page switches among the downloaded weights of the model the server started with, and to another model with
  its profile (an engine restart).
- **Other GGUF files.** A GGUF is named as llama.cpp's `-hf` names it: `ORG/NAME:QUANT`, `ORG/NAME@REVISION:QUANT`, or
  a path to a `.gguf` file. Every unsloth quantization of Qwen3.8-27B runs except `UD-Q8_K_XL`, and fine-tunes of it
  as GGUF too; of Qwen4-35B-A3B, `UD-IQ1_S` to `UD-Q4_K_XL`
  ([GGUF files](docs/configuration.md#gguf-files), [Qwen4-35B-A3B](docs/configuration.md#qwen4-35b-a3b)).
- **Other NVFP4 checkpoints** of Qwen3.8-27B, such as fine-tunes: [Other checkpoints](#other-checkpoints).
- **No draft.** `SPEC=none` downloads and loads no draft model (slower decode, a little more KV cache).
- **Removing weights.** Delete the model's folder `hf/hub/models--<org>--<name>`.
- **A repository that changes.** A name without `@REVISION` stays at the commit downloaded first, so a newer upload
  to the repository is never downloaded by itself (unsloth updated the MTP layer of the Qwen4-35B-A3B GGUF on
  2026-12-07, after these measurements). `--update` on
  `scripts/download-weights.sh` or `scripts/download_weights.py` moves to the newest commit.

The Windows package downloads the weights of its `WEIGHTS` at the start, with the progress in the tray
([Windows (native)](#windows-native)).

## Updating

Updating never downloads the weights again: they stay in `./hf` (or the Windows package's folder). Replacing the
server ends the requests in progress and reloads the engine.

### Docker

Docker keeps using the image it already has until you ask for a newer one: `docker compose up -d serve` or
`docker compose restart serve` alone does not update anything. Run these in the folder of the checkout:

```bash
git pull                      # the newest compose.yaml and scripts
docker compose pull serve     # download the newest image (80 MB at most)
docker compose up -d serve    # replace the running container with one from the new image
docker compose logs -f serve  # wait for "engine ready", then Ctrl+C (the server keeps running)
```

`scripts/serve.sh update` does the last three steps in one and returns once the server answers; the engine may still be
loading then (`/health` turns 200 when it is ready). From Windows, run `serve.cmd update` the same way. Run `git pull`
first in either case.

- **Which version is running:** this prints the commit of the image you have, to compare with the
  [commits](https://github.com/mkyt/qjet/commits/main). (The output is empty for an image built here with
  `--build`.)

  ```bash
  docker image inspect ghcr.io/mkyt/qjet:latest --format '{{index .Config.Labels "org.opencontainers.image.revision"}}'
  ```

- **Where the image comes from:** every image that GitHub Actions publishes carries a signed build provenance
  attestation, which the [GitHub CLI](https://cli.github.com/) checks against this repository (it prints the workflow
  and commit that built it):

  ```bash
  gh attestation verify oci://ghcr.io/mkyt/qjet:latest --repo mkyt/qjet
  ```

- **Going back to another version:** set `SERVE_TAG` to a release version or `sha-<commit>` (the
  [package](https://github.com/mkyt/qjet/pkgs/container/qjet) lists them) on both commands. It only
  applies to the command it is on, so a later `docker compose up -d serve` without it uses `latest` again.
  Versions before v0.10.0 are under the old image name: `docker compose` from a checkout of that version
  (`git checkout v0.9.0`) finds them.

  ```bash
  SERVE_TAG=0.10.0 docker compose pull serve
  SERVE_TAG=0.10.0 docker compose up -d serve
  ```

- **Freeing disk space:** each update leaves the previous image behind, without a name.
  `docker image prune` deletes such images, including those of other projects, and asks first.

### Windows package

Run `update.cmd` in the package's folder (from v0.3.1): it downloads the latest
[release](https://github.com/mkyt/qjet/releases), checks its SHA-256, quits the tray app, replaces the program and
starts the tray app again. `qjet.toml`, the weights and the log stay ([docs/configuration.md](docs/configuration.md#updating):
other versions, and by hand).

### From a version before v0.10.0

The project was called qwen3-27b-5090 before v0.10.0. The repository, the image, the container and the Windows
package now have the name QJet; the old names keep working for a while, but the update needs one step more.

- **Docker:** GitHub forwards the repository's old URL, so `git pull` works in the old checkout. The container is now
  called `qjet` and the image `ghcr.io/mkyt/qjet` (the old image name still gets the same images for now). Remove the
  old container once, before the commands of [Docker](#docker) above, or the new one cannot take the port:

  ```bash
  docker rm -f qwen3-27b-5090
  git remote set-url origin https://github.com/mkyt/qjet  # optional: GitHub forwards the old URL
  ```

  `.env` and `./hf` stay as they are. Switches of the shared engine code were renamed from `Q27_*` to `QJET_*`
  (such as `QJET_LOAD_THREADS`, `QJET_LIB`); the old names still work, with a warning in the log.
- **Windows package:** `update.cmd` of v0.3.1 and later updates to it like to any release. The zip is now
  `qjet-<version>-windows-x64.zip` and the tray app `qjet-tray.exe`; the folder keeps its name, the old
  `qwen3-27b-tray.exe` is moved away, and a ticked **Start at logon** moves to the new name at the first start.
- **Draft model:** updating from a version before DSpine became the default draft (v0.5.0), run
  `scripts/download-weights.sh` to add it (4.1 GB); until then the server keeps using DFlash2 and says so in its log.
  The Windows package downloads it at its next start.
- **Qwen3.8-27B GGUF:** before v0.10.0 a GGUF also needed the gdnfp4 checkpoint (for the tokenizer and the vision
  tower). It now takes both from the GGUF and its `mmproj-BF16.gguf`: run the download of the GGUF once more to add
  the mmproj file (0.9 GB); gdnfp4 can then be deleted if you only serve the GGUF.

## Windows (native)

The same engine and server also run on Windows itself, without WSL2 or Docker, and as fast: decode measured
326.6 / 1,393 tok/s (one / eight requests) natively against 325.4 / 1,386 under WSL2 on the same day, and the output
is bit-identical to Linux on the golden set. The package, `qjet-<version>-windows-x64.zip` (60 MB,
attached to the [releases](https://github.com/mkyt/qjet/releases);
`scripts/windows/package.ps1` builds it from a checkout), holds the engine libraries `q27.dll` (Qwen3.8-27B) and
`qwen4.dll` (Qwen4-35B-A3B), the embeddable Python from python.org with the server's packages, and
the tray app `qjet-tray.exe`, `start.cmd` and `update.cmd`. It needs no VC++ redistributable, CUDA toolkit or administrator rights.

Unzip it anywhere and run `qjet-tray.exe`: an icon appears in the notification area, its color and tooltip show
the state, and its menu starts and stops the server, changes its settings, opens the stats page and the log, and sets
the start at logon. The
server then takes no VRAM until the first request and frees it after 30 minutes without one
([docs/configuration.md](docs/configuration.md#tray-app)). The program is not signed, so Windows may warn about it at the
first start. To check the download, compare the zip's SHA-256 with the release's, or check its signed
build provenance with the [GitHub CLI](https://cli.github.com/): `gh attestation verify
qjet-v0.11.0-windows-x64.zip --repo mkyt/qjet` (also for `qjet-tray.exe` and
`app\engine\build\q27.dll` and `qwen4.dll` in it).

Or run `start.cmd`, which keeps the server in a console window and loads the engine at once. The first start downloads
the weights (23 GB for the default, into the folder; an interrupted download resumes), then the server listens on
http://127.0.0.1:8000 and the browser opens its stats page. For another model, choose its profile (`profile =
"qwen4-35b"` in `qjet.toml`, copied from `qjet.example.toml`, or **Settings** in the tray menu) before the start; its
weights are downloaded then. The `settings.ini` of an older package becomes `qjet.toml` at the first start.

The package is portable: its settings (`qjet.toml`), weights and log stay in its folder, so
it needs one you can write to. Versions before the tray app downloaded the weights to
`%USERPROFILE%\.cache\huggingface`: set `hf_home` there under `[server]` in `qjet.toml` to use them instead of downloading again
([docs/configuration.md](docs/configuration.md#windows-package)). Reading the weights from a Windows disk is also
faster natively (about 5.8 GB/s against 2.6–2.8 GB/s from WSL2's `/mnt`).

## Stats page

http://127.0.0.1:8000/ui shows the server live: GPU utilization and power, VRAM by owner (weights, KV cache, state,
activations, CUDA runtime), each running request's context and prefill / decode speed, and a log of the requests
with their prefix-cache hits. The page also stops the engine to free the VRAM (the server stays up) and starts or
restarts it with other settings (weights, KV cache type, speculative decoding, vision tower, requests at once,
context limit, VRAM budget), showing for every choice the context it leaves before anything is loaded
([docs/configuration.md](docs/configuration.md#start-settings)).

## Chat page

http://127.0.0.1:8000/chat is a simple chat page to try the model without installing a client: streaming, the
reasoning folded away, Markdown and code, images and videos (attach, paste or drop), thinking off or at a chosen
effort, and each reply's speed. Conversations stay in the browser. For more, use a full client such as Open WebUI
([docs/configuration.md](docs/configuration.md#chat-page)).

## Clients

- **OpenAI-compatible** (chat completions, completions, Responses): base URL `http://127.0.0.1:8000/v1`, any API key,
  model `qwen3.8-27b` (`qwen4-35b-a3b` for Qwen4-35B-A3B; the server takes any model name and answers with the one
  it runs). Reasoning comes back in both `reasoning_content` and `reasoning`; `reasoning_effort` and
  `chat_template_kwargs.enable_thinking` are honored.
- **Anthropic-compatible** (messages, count_tokens), e.g. Claude Code:
  `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`, `ANTHROPIC_MODEL=qwen3.8-27b` (or `qwen4-35b-a3b`; the same for the small / fast model),
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144`.
- **Codex** (Responses API): a provider with `base_url = "http://127.0.0.1:8000/v1"` and `wire_api = "responses"`.
- Send the previous turns' reasoning back: the chat template renders it, and the prefix cache only hits when it is there.
- Images and videos as data URLs or http(s) URLs: `image_url` parts, and `video_url` parts as vLLM takes them
  (`{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`; up to 256 MB): MP4 / MOV or Matroska / WebM
  with H.264, HEVC, AV1 or VP9 (4:2:0; H.264 and HEVC also 4:2:2, HEVC 4:4:4; 8 or 10 bits), decoded on the GPU's
  video decoder (NVDEC); a phone video's rotation is applied. A video is sampled
  at 2 frames per second (4 to 768 frames) and costs at most 12,288 tokens, as the checkpoint's processor does it
  with qwen-vl-utils' per-frame cap; the model sees each second's pair of frames with its time
  ([Images and videos](docs/architecture.md#11-vision-tower)). A request can sample otherwise with vLLM's
  `"mm_processor_kwargs": {"fps": 1}` (or `num_frames`, `min_frames`, `max_frames`, and `"size": {"longest_edge": N}`,
  the pixels of all frames together: 2,048 per token). For long videos the server can take more:
  `VIDEO_MAX_TOKENS` and `VIDEO_MAX_FRAMES` ([Long videos](docs/configuration.md#long-videos)).
- Special tokens written in messages (e.g. `<|im_start|>` in a pasted file or a tool result) are read as text, not as
  turn markers. `/v1/completions` takes them as tokens.

Sampling: `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty` and `frequency_penalty` (OpenAI's, -2 to 2;
the model card suggests `presence_penalty` 1.5 for non-thinking use), and `seed` (the same seed gives the same tokens with or without speculative decoding and in any batch). The penalties apply to the 64 most
likely tokens of each step. Chat completions and completions also take OpenAI's `logit_bias` (token id to -100..100, up
to 300 entries; added to the logits before everything else) and vLLM's `min_tokens` (no end of sequence before that
many tokens) and `ignore_eos` (generate to `max_tokens`; the end-of-sequence tokens count but their text is left out).
Accepted but without effect: `repetition_penalty`. `n > 1` is rejected.

Structured output: the output follows a JSON schema, any JSON object, a regex, a choice or a grammar, by masking the
tokens the format does not allow at each step: OpenAI chat `response_format` (`json_object`, `json_schema`; enforced
whether or not `strict` is set), the Responses API's `text.format`, vLLM's `structured_outputs` (`json`, `regex`,
`choice`, `grammar` in Lark or GBNF; chat and completions) and Anthropic's `output_config.format` (or
`output_format`). With thinking on, the format applies after the reasoning; with tools and `tool_choice: auto` the
model may call a tool instead. A format that cannot be compiled is a 400. Grammars by
[llguidance](https://github.com/guidance-ai/llguidance); a speculative step then costs about 0.35 ms (2.5%) more.

Tool choice: `tool_choice` forces a call in all three APIs: a named tool (OpenAI `{"type": "function", ...}`, Anthropic
`{"type": "tool", "name": ...}`) gives one call of it, any tool (`required`, Anthropic `any`) at least one call. The
server writes the start of the call into the answer (after the reasoning, with thinking on) and the model writes the
arguments; they are not checked against the tool's schema. Responses `allowed_tools` is taken as its `mode` alone.

Logprobs: chat completions take `logprobs: true` and `top_logprobs` (0 to 20), completions `logprobs` (0 to 20), the
Responses API `include: ["message.output_text.logprobs"]` and `top_logprobs` (0 to 20), also when streaming. The values
are the model's raw log-probabilities (before the temperature, penalties and top-k / top-p, as vLLM's default
`raw_logprobs`; a `logit_bias` is included, as in OpenAI's API). As in vLLM, chat's `logprobs.content` covers every
generated token, the reasoning and tool calls included; the Responses API's `output_text.logprobs` covers the tokens of
the message's text only. Tokens of a stop string that ends the text are left out. `bytes` holds a token's own UTF-8
bytes, which can end inside a character (its `token` then shows U+FFFD). Not for the Anthropic API.

## Configuration

Settings are in `qjet.toml` (`config/qjet.toml`; the Windows package: next to the program), the same file with Docker
and the Windows package: global settings (address, port, weights folder, ...) and
[profiles](docs/configuration.md#settings-files-and-profiles), each a model with its weights, context, memory and the
defaults of a request's options. QJet ships one per model: `qwen3.8-27b` (the default settings), `qwen3.8-27b-gguf`,
`qwen4-35b` and `qwen4-35b-1m`; yours can extend one. The stats page switches the engine to another profile, also of
another model, with an engine restart.

```toml
profile = "qwen4-35b"          # config/qjet.toml (from config/qjet.example.toml)

[profiles.qwen4-35b]
extends = "qwen4-35b"          # the shipped one, of which this changes only what it sets

[profiles.qwen4-35b.engine]
max_seqs = 2
```

Each setting also has a variable, which wins over the file (`.env` or the shell with Docker).
[How settings work](docs/configuration.md#how-settings-work) says what it takes to change each one. The most useful
ones (the file's key in [the reference](docs/configuration.md#profile-settings)):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MAX_TOKENS` | 262144 | Context limit of one request (Qwen4-35B-A3B: up to 1048576, with `QWEN4_KV_RAM_GIB` [for its KV cache](#a-1m-token-context-qwen4-35b-a3b)) |
| `MAX_SEQS` | 8 (4 for Qwen4-35B-A3B) | Requests that can run at once (1–8); how many actually run is decided while running, from the free KV cache |
| `KV_DTYPE` | `nvfp4` (`fp8` for Qwen4-35B-A3B) | `nvfp4`, `fp8k_nvfp4v` (FP8 K, NVFP4 V), `fp8` or `bf16` (f16 for Qwen4-35B-A3B) |
| `WEIGHTS` | `gdnfp4` | The model and its weights ([Models and downloads](#models-and-downloads)): `gdnfp4`, `nvidia` (NVIDIA's checkpoint as is), `quasar`, a GGUF of Qwen3.8-27B or Qwen4-35B-A3B named as llama.cpp names it (`ORG/NAME:QUANT` or a `.gguf` file), another checkpoint of Qwen3.8-27B on the Hugging Face Hub (`ORG/NAME[@REVISION]`, [below](#other-checkpoints)), or a model directory |
| `SPEC` | `dspine` | `dspine`, `dflash2` or `none` (Qwen4-35B-A3B: its drafter, DFlash 2 or MTP with `QWEN4_SPEC`, or `none`) |
| `VISION` | `host` | `host`, `fp8`, `bf16` (vision tower placement) or `off` |

[docs/configuration.md](docs/configuration.md) lists every setting. By default the server accepts connections from this PC
only; [Using it from other machines](docs/configuration.md#using-it-from-other-machines) says how to open it to your network.

### Other checkpoints

Fine-tunes of Qwen3.8-27B published in NVFP4 load as well, when they are quantized like NVIDIA's checkpoint
(modelopt), QUASAR (compressed-tensors) with 4-bit activations, or unsloth's and Red Hat's mixed-precision
checkpoints (FP8 layers with per-channel scales and per-token activations), for example
[ukisai/Swift-1.5-Qwen3.8-27b-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b-NVFP4):

```bash
python3 scripts/download_weights.py --weights ukisai/Swift-1.5-Qwen3.8-27b-NVFP4   # (HF_HOME=hf for the compose services)
WEIGHTS=ukisai/Swift-1.5-Qwen3.8-27b-NVFP4 docker compose up -d serve
```

Before downloading, the script runs the engine's own checks on the checkpoint's safetensors headers (a few hundred
KB), so a checkpoint it cannot serve (weight-only NVFP4A16, mixed precisions, other engines' formats) is
refused with the tensor at fault rather than after 20 GB. The checks need the engine library: they run in the
Windows package and in the `dev` container (`docker compose --profile dev run --rm dev-cpu python
scripts/download_weights.py ...`, which writes to `./hf`), and are skipped with a note from a plain host Python. A
BF16 `lm_head` is quantized to NVFP4 at load. Downloaded checkpoints also appear among the start settings of the
stats page and `POST /admin/engine`, if their tokenizer has the vocabulary of the profile's model; prompts are then
rendered with their own chat template.

Swift-1.5 passes the API and image tests. The DFlash2 draft, trained on the original model, keeps its acceptance on
it (4.13 tokens per verify step against 4.10 with gdnfp4); it decodes 298 / 1,300–1,324 tok/s (one / eight requests)
against 322 / 1,389 with gdnfp4 on the same server, as its GDN projections are FP8 like NVIDIA's checkpoint. Quality
is the fine-tune's own: it is not compared with a reference here.

[unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) is a quantization of the model itself
with its own chat template. On the golden prompts its KL to the BF16 model is
0.0259 (top-1 agreement 90.86%), against 0.0343 for NVIDIA's checkpoint and 0.0426 for gdnfp4, at 21.65 GB of
weights (KV pool 393,920 tokens) and 289–291 / 1,299–1,310 tok/s (one / eight requests; gdnfp4 322 / 1,383–1,396 on
the same build).

GGUF files of the model and its fine-tunes: [Models and downloads](#models-and-downloads).

## Correctness and quality

The engine is checked against a PyTorch reference implementation of the model (`reference/`): the next-token
distributions over 35,328 positions of Japanese and English prose and code (the "golden" set, `bench/golden/`) agree
with the reference at least as closely as the reference agrees with itself under a different KV cache type (KL 0.036).
Against the BF16 original the default configuration is at KL 0.043 (0.0071 with unsloth's `UD-Q4_K_XL` GGUF);
GSM8K, BFCL v3, long-context needle retrieval and a Japanese set are in [docs/benchmarks.md](docs/benchmarks.md).
Qwen4-35B-A3B is checked against llama.cpp on the same GGUF (next-token distributions of the prefill and of decoding)
and against a reference of each part written from the model's definition ([Quality](docs/benchmarks.md#qwen4-35b-a3b-quality)).

```bash
scripts/download-weights.sh --dev           # also NVIDIA's checkpoint, used by the reference model and the tests
scripts/download-golden.sh                  # the reference recordings (GitHub Releases)
docker compose --profile dev run --rm dev bash -c 'cd reference && Q27_LM_HEAD_A4X2=0 python -m golden engine --prompts ../bench/golden/prompts.jsonl --out ../cache/engine.jsonl.gz'
docker compose --profile dev run --rm dev-cpu bash -c 'cd reference && python -m golden compare ../cache/engine.jsonl.gz ../bench/golden/ref-gpu.jsonl.gz'
```

`golden engine` loads the weights on the GPU (about 20 GB): stop the `serve` service first. It runs with
`Q27_LM_HEAD_A4X2=0` here because the published recordings of NVIDIA's checkpoint have one-term lm_head activations
(expect a KL of about 0.037); the engine's default is two terms, to be compared with a reference recorded the same
way (`python -m golden ref --device cuda --prompts ../bench/golden/prompts.jsonl --out ...`, KL about 0.028).

The recordings are about 8 MB each: the reference model with a BF16 KV cache (`ref-gpu`, what the engine is compared
with), with an FP8 KV cache (`ref-gpu-kvfp8`, the noise floor), the BF16 original (`ref-gpu-bf16model`) and images
(`vision-ref`, one term as well). `reference/golden.py ref --lm-head-terms 1` records the first three again from the checkpoints in minutes (`ref-gpu-bf16model` needs the 55.6 GB BF16 original).

## Tests

The `dev` image (dev/Dockerfile: the CUDA toolkit, PyTorch) builds the engine and runs the tests; `dev-cpu` is the same image without the GPU. Every kernel is the engine's own, the prefill GEMMs included (`engine/src/common/gemm_mma.cu`, on
`mma.sync` and TMA; they replaced CUTLASS's SM120 kernels with bit-identical results), so the engine has no
dependency beyond the CUDA toolkit. Unit tests:

```bash
docker compose --profile dev run --rm dev-cpu python -m pytest -q frontend/tests                # server: parsing, admission (seconds)
docker compose --profile dev run --rm dev-cpu python -m pytest -q engine/tests_cpu              # malformed checkpoint readers, no GPU
docker compose --profile dev run --rm dev-cpu bash -c 'cd reference && pytest -q'               # reference model on the CPU (seconds; -m slow: every layer, about 11 min and 10 GB of RAM)
docker compose --profile dev run --rm dev bash -c 'cmake -S engine -B /build/engine -G Ninja && cmake --build /build/engine && cd engine/tests && python -m pytest -q'   # kernels against PyTorch (GPU, about 3 min)
```

End-to-end checks against a running server (`docker compose up -d serve`; `--build` to test a change), from the host (standard library only):

```bash
python3 scripts/smoke_test.py                # a few requests
python3 scripts/api_test.py                  # OpenAI / Anthropic APIs: streaming, tool calls, reasoning
python3 scripts/vision_api_test.py           # images and videos
```

The integration tests under `scripts/` (`decode_consistency.py`, `multiseq_test.py`, `prefix_cache_test.py`,
`needle_test.py`, `spec_sampling_test.py`, ...) each describe their use in the docstring at the top.

## Repository layout

```
engine/       the engine: src/common/ the shared kernels (GEMMs, attention, GDN, GGUF blocks, sampling, video) and
              runtime (memory, loaders, C API); src/models/qwen38_27b/ and src/models/qwen4/ each model's forward
              pass, loader, drafts and vision tower, built as libq27.so and libqwen4.so
frontend/     the HTTP server (OpenAI / Anthropic APIs, chat template, tool-call parsing, scheduler)
reference/    PyTorch reference model, golden recordings
scripts/      weight download, end-to-end tests, benchmarks, quality evaluations, building gdnfp4;
              windows/: the Windows package (package.ps1, start.cmd) and serve.cmd for WSL2
windows/tray/ the tray app of the Windows package (Win32, C++)
tools/        memory plan / roofline calculator, draft vocabulary builder
micro/        microbenchmarks of the GPU (bandwidth, MMA peaks, PCIe)
Dockerfile    the serving image (the engine libraries, the server and three Python packages; 280 MB, ghcr.io/mkyt/qjet)
dev/          the development image (CUDA, PyTorch for the reference and the tests)
bench/        golden prompts, draft vocabulary, test images
docs/         architecture, decisions, configuration, benchmarks
```

## License

MIT ([LICENSE](LICENSE)). The
model weights (Qwen3.8-27B, NVIDIA's NVFP4 checkpoint, DSpine, DFlash2, the gdnfp4 build) are Apache-2.0 and are downloaded,
not distributed here; other checkpoints (the GGUF files, Qwen4-35B-A3B and its drafter) carry their own licenses. The Windows package also contains Python and its
packages under their own licenses (in the package). The golden prompt texts are public domain or from this repository
([bench/golden/sources/README.md](bench/golden/sources/README.md)).
