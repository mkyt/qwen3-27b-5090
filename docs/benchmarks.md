# Benchmarks

Speed and quality of the three models QJet runs, and how to reproduce each number. The JSON files of the speed
numbers are in [results/](results/).

- **Qwen3.8-27B in NVFP4**, the default configuration (`docker compose up -d serve` with no settings changed: weights
  `gdnfp4`, KV cache `nvfp4`, DSpine speculative decoding, `MAX_SEQS=8`, `MAX_TOKENS=262144`): [Speed](#speed),
  [Other engines](#other-engines), [Quality](#quality). Every speed number through the server, the in-process table
  by context length and the comparison with other engines were measured on the same day (2026-11-23) with v0.7.0,
  DSpine and DFlash2 (`SPEC=dflash2`) on the same build, and the other engines in their latest releases. The video
  and power limit sections keep their own dates.
- **Qwen3.8-27B from a GGUF** (unsloth's `UD-Q4_K_XL`, `UD-Q4_K_M`, `UD-IQ3_XXS`): [GGUF weights](#gguf-weights).
- **Qwen4-35B-A3B** (unsloth's `UD-Q4_K_XL`), measured on 2026-12-08: [Qwen4-35B-A3B](#qwen4-35b-a3b).

## Conditions

| | |
| --- | --- |
| GPU | RTX 5090 (32 GB), power limit **400 W** (below the card's default 575 W; every number here is at 400 W) |
| Host | WSL2 (kernel 6.18), Docker with the NVIDIA Container Toolkit, NVIDIA driver 621.01 |
| Build | v0.7.0, the serving image (CUDA 13.3), `ghcr.io/mkyt/qwen3-27b-5090:0.7.0` (`328ea56`); the one-request decode and concurrent rows were taken on `2f0e0c3`, the same engine before two CI-only commits |
| Date | 2026-11-23 |

Prefill is power-bound at 400 W: the FP4 / FP8 GEMMs and attention all run at the power limit. The card's default
575 W limit and the energy per token at both limits are in [Power limit and energy](#power-limit-and-energy).

## Speed

### One request

Through the server (`scripts/bench_agentic.py --scenarios decode`): three short prompts, 1,024 output tokens, the
checkpoint's default sampling (temperature 1.0, top-k 20, top-p 0.95), thinking off, three runs each. Decode tok/s is
(tokens - 1) / (time of the last token - time of the first).

| Prompt | DSpine (default), decode tok/s, median (range) | DFlash2 | DSpine / DFlash2 (median) |
| --- | ---: | ---: | ---: |
| code | 407 (400–422) | 365 (361–491) | 1.12 |
| JSON | 742 (721–749) | 485 (482–518) | 1.53 |
| prose | 250 (248–254) | 273 (259–280) | 0.92 |

The speed depends on how many draft tokens are accepted, which depends on the text: structured output goes faster
than prose. DSpine drafts blocks of 16 tokens and verifies 16 or 8 rows depending on how many it has been getting
accepted, so it gains most where long runs of tokens are predictable (JSON, code); on prose DFlash2 is a little
faster. Without speculative decoding (`SPEC=none`) one request decodes at about 93 tok/s at a 19K-token context.

### Prefill and decode by context length

In-process, one request, no speculative decoding (`scripts/bench_decode.py`). Prefill is the best of two cold runs
after a warm-up; decode is the median of 64 greedy steps after the prefill. The context is the longest golden prompt
(Japanese prose) repeated.

| Context | Prefill tok/s | Prefill time | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 19,000 | 12,170 | 1.56 s | 93.0 |
| 73,000 | 9,272 | 7.87 s | 87.0 |
| 194,000 | 6,149 | 31.6 s | 76.7 |

### Concurrent requests

Through the server (`scripts/bench_concurrent.py`): C requests start together on the same reasoning prompt with
distinct seeds, 4,096 output tokens each, the default sampling. "Sum" adds each stream's own decode rate; "wall"
divides all output tokens by the time from the start to the last response. Two runs each.

| C | Sum tok/s | Per request (p50) | Wall tok/s | DFlash2, sum tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 318 | 318 | 316–317 | 323 |
| 4 | 872–899 | 216–222 | 839–859 | 920–923 |
| 8 | 1,339–1,399 | 168–171 | 1,242–1,277 | 1,364–1,368 |

All C requests run as one batch, and each request's tokens are bit-identical to running it alone. With DFlash2 every
request verifies 8 rows per step; with DSpine each request verifies 4, 8, 12 or 16 rows of its own, chosen from the
tokens it has been getting accepted at each width and a model of the step's time (`Q27_SPEC_ADAPT_BATCH`,
[configuration.md](configuration.md)). On this reasoning prompt wider blocks hardly raise the acceptance, so DSpine
keeps most requests at 8 rows and accepts fewer of them than DFlash2. Since v0.7.0 each request then verifies only the
prefix of its draft that is worth its time, judged from the draft's own confidence before any token is drawn
(`Q27_SPEC_CUT`), which made four and eight requests 2.5% and 2.7% faster here; DFlash2 is still 3–6% faster with four
requests, and the two are level with eight. With one request this prompt is a single fixed-seed text, so its rate moves
with any change of the numerics that changes the text: over eight seeds one request runs within about ±7% of the
mean. The per-request rows pay off when the requests differ or produce predictable text: in-process,
greedy (`scripts/batch_test.py bench --temperature 0`), against 8 rows each, four and eight mixed requests (code, JSON,
prose, Japanese) are 9% and 4% faster and four code requests 21% faster. `SPEC=dflash2` remains a choice for a server
that mostly runs many requests of long prose or reasoning at once.

### Agent sessions and long documents

Through the server (`scripts/bench_agentic.py --scenarios agent,longctx`).

- **agent**: sessions that share a 4,000-token system prompt and 20 tools, each running 8 turns of tool calls with
  800–3,000-token tool results (the history grows to about 20K tokens). One session: time to the first token of a
  later turn 0.21 s (p50), decode 352 tok/s (DFlash2 313), prefix cache hit rate 84% of the prompt tokens, 99.6% of
  the ones that can be reused. Four at once: 0.24 s, 160 tok/s each (DFlash2 193), 98.5% of the reusable tokens. The
  turns differ between runs (the model decides when to call tools), so the decode rates are rough.
- **longctx**: a long unique document, then a follow-up question on it. 19.5K tokens: first token after 1.65 s cold,
  0.05 s for the follow-up. 73K tokens: 7.92 s cold, 0.17 s for the follow-up.

### Video input

A 60-second video at 30 fps is sampled to 120 frames (60 pairs, 11,400 tokens at 608 x 320); the engine decodes it
on NVDEC and resizes the sampled frames on the GPU ([results/20261115-video-decode.json](results/20261115-video-decode.json);
FFmpeg's CPU decoder and RGB conversion through PyAV, `pyav_cpu` in
[results/20261115-video-decode-cpu.json](results/20261115-video-decode-cpu.json)):

| Video | 2 decoders | 1 decoder | FFmpeg on 24 CPU threads (PyAV) |
| --- | ---: | ---: | ---: |
| 4K AV1 10-bit, 160 MB | 2.55 s | 4.17 s | 8.98 s (43 s of CPU time) |
| 4K HEVC 10-bit, 227 MB | 2.00 s | 3.36 s | 6.61 s (51 s) |
| 1080p H.264, 160 MB | 1.07 s | 1.47 s | 1.28 s (15 s) |

Through the API, the 4K AV1 video with a question takes 5.3 to 5.7 s to the first token (decode, vision tower,
prefill); asking about it again with another question takes 1.8 s, since only the pair the prefix cache does not
hold is decoded and encoded. While a video decodes, the KV pool lends the decoder's memory (about 1 GiB for 4K on
two decoders) and takes it back afterwards: the process never goes past its VRAM budget, and the KV cache holds as
many tokens as without video support.

On video prompts the engine is as close to the reference model as on images: on the text after the video, top-1
agreement 95 to 100% and mean KL 0.01 to 0.10 ([results/20261115-video-golden.txt](results/20261115-video-golden.txt)).
The timestamp text between the frame pairs is far more sensitive: there the reference model differs from itself by as
much when only its vision embeddings are the engine's.

### KV cache capacity

The KV pool holds 601,856 tokens with the defaults (605,504 with `SPEC=dflash2`: DSpine's tables take 0.25 GiB more) (the server log prints the memory plan at startup). One request can
use the full 262,144-token context; the scheduler admits a new request only when the free KV cache can hold its prompt
plus 4,096 output tokens, so eight long requests wait in line instead of evicting each other.

### GGUF weights

`WEIGHTS=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` runs unsloth's `UD-Q4_K_XL` GGUF ([architecture.md](architecture.md#4-weights)): much closer to the
BF16 original (see [Quality](#quality)), slower. Measured on 2026-11-24 on `a0e36a3` (after v0.8.1), DSpine, NVFP4 KV
cache, the same scripts and settings as above
([results/20261124-231359-gguf-dspine-decode.json](results/20261124-231359-gguf-dspine-decode.json),
[results/20261124-231633-gguf-dspine-concurrent.json](results/20261124-231633-gguf-dspine-concurrent.json),
[results/20261124-pg8-gguf-prefill-decode.json](results/20261124-pg8-gguf-prefill-decode.json)). The rows through the
server by prompt length were added on 2026-12-08 on `c3c1c3c`, which reads the tokenizer and the vision tower from the
GGUF files instead of the gdnfp4 checkpoint, with the same engine kernels
([results/20261208-015213-gguf27-prefill-s0.json](results/20261208-015213-gguf27-prefill-s0.json)).

| | `UD-Q4_K_XL` | `gdnfp4` (default, above) |
| --- | ---: | ---: |
| Decode, one request, code / JSON / prose (tok/s, median) | 380 / 552 / 213 | 407 / 742 / 250 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s) | 251–252 / 713–738 / 982–997 | 318 / 872–899 / 1,339–1,399 |
| Prefill at 19K / 73K / 194K (tok/s) | 4,008 / 3,633 / 2,984 | 12,170 / 9,272 / 6,149 |
| Time to first token, 19K / 73K / 194K | 4.74 / 20.1 / 65.0 s | 1.56 / 7.87 / 31.6 s |
| Prefill through the server, 19.5K / 73K / 152K (tok/s, cold; 2026-12-08) | 3,985 / 3,654 / 3,203 | 11,669 / 9,135 / 6,852 |
| Time to first token through the server, 19.5K / 73K / 152K | 4.88 / 20.0 / 47.4 s | 1.67 / 7.99 / 22.2 s |
| Decode without speculation at 19K / 73K / 194K (tok/s) | 79.8 / 74.9 / 67.2 | 93.0 / 87.0 / 76.7 |
| KV pool (tokens) | 521,600 | 601,856 |

Decode reads 1.3 GiB more weights per step (0.85 times without speculation); prefill and the batched verify steps run
int8 tensor cores at half the FP4 rate with a scale multiply-add per 32 values (prefill about 0.35 times).

#### Smaller files

Measured on 2026-12-06 on `78db528` the same way (DSpine, NVFP4 KV cache). The `UD-Q4_K_XL` column repeats the
2026-11-24 runs above. Results: [results/](results/) `20261206-*-ud-q4-k-m-*.json` and `20261206-*-ud-iq3-xxs-*.json`.

| | `UD-Q4_K_XL` | `UD-Q4_K_M` | `UD-IQ3_XXS` |
| --- | ---: | ---: | ---: |
| Decode, one request, code / JSON / prose (tok/s, median) | 380 / 552 / 213 | 360 / 568 / 232 | 368 / 652 / 226 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s) | 251–252 / 713–738 / 982–997 | 284–285 / 726–754 / 1,010–1,031 | 267 / 731–733 / 1,010–1,018 |
| Prefill at 19K / 73K / 194K (tok/s) | 4,008 / 3,633 / 2,984 | 4,233 / 3,839 / 3,139 | 3,573 / 3,285 / 2,786 |
| Time to first token, 19K / 73K / 194K | 4.74 / 20.1 / 65.0 s | 4.49 / 19.0 / 61.8 s | 5.32 / 22.2 / 69.6 s |
| Decode without speculation at 19K / 73K / 194K (tok/s) | 79.8 / 74.9 / 67.2 | 85.0 / 80.3 / 71.1 | 94.5 / 87.7 / 76.8 |
| KV pool (tokens) | 521,600 | 583,616 | 864,512 |
| GSM8K (300 fixed questions) | 95.7% | 96.0% | 94.0% |
| Golden vs the BF16 original, KV bf16: top-1 / KL | 96.0% / 0.0071 | 95.2% / 0.0103 | 85.6% / 0.0902 |

With 300 questions the GSM8K differences are within sampling noise; the golden comparison separates the files.

### Reproduce

```bash
docker compose up -d serve
uv run scripts/bench_agentic.py --label decode --scenarios decode --decode-reps 3
uv run scripts/bench_concurrent.py --label concurrent --prompts reason --concurrency 1,4,8 --max-tokens 4096 --reps 2 \
  --extra-body '{"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":0}'
uv run scripts/bench_agentic.py --label agent --scenarios agent,longctx
uv run scripts/bench_agentic.py --label prefill-s0 --seed 0 --scenarios longctx --longctx-tokens 32000,120000,250000
SPEC=dflash2 docker compose up -d serve   # the DFlash2 columns: the first three commands again
WEIGHTS=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL docker compose up -d serve   # the GGUF table: the first two commands again
docker compose stop serve
docker compose --profile dev run --rm dev python scripts/bench_decode.py --weights gdnfp4 --kv-dtype nvfp4 \
  --ctx 19000,73000,194000 --tokens 64 --prefill-reps 2   # (and --weights unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL)
```

The results go to `bench/results/`. The runs above are [results/](results/) `20261123-*-dspine-v070-*.json`
(DSpine), `20261123-*-dflash2-v070-*.json` (DFlash2) and
[results/20261123-v070-prefill-decode.json](results/20261123-v070-prefill-decode.json) (by context length).

### Other engines

The same scripts against each engine's latest release and its own serving setup, on the same day (2026-11-23), GPU,
driver and 400 W limit, one engine at a time, with the sampling pinned for all of them
(`--extra-body '{"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":0}'`). Each engine runs its own
weights and KV cache type. SGLang needs different settings for different scenarios because one configuration cannot do
everything; the settings are listed below the table. The other engines' settings are working configurations for this
card, not the largest each could start.

| | This engine v0.7.0, DSpine (default) | This engine v0.7.0, DFlash2 | [NInfer](https://github.com/Neroued/ninfer) `ebdc67e` | [SGLang](https://github.com/sgl-project/sglang) v0.5.23 | [vLLM](https://github.com/vllm-project/vllm) v0.34.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Context limit / KV cache, tokens | 262,144 / 601,856 | 262,144 / 605,504 | 131,072 / about 220,000 | 90,000 / 98,134 (fast), 196,608 / 214,219 (agent), 160,000 / 172,825 (parallel) | 160,000 / 169,491 |
| Decode, one request, code / JSON / prose (tok/s) | **407 / 742** / 250 | 365 / 485 / **273** | 295 / 385 / 202 | 242 / 309 / 176 (fast) | 164 / 185 / 131 |
| Concurrent, sum at C=1 (tok/s) | 318 | **323** | 243–244 | 183–198 (fast) | 131 |
| Concurrent, sum at C=4 | 872–899 | **920–923** | 792–799 | 443–446 (agent) | 558 |
| Concurrent, sum at C=8 | 1,339–1,399 | 1,364–1,368 | 1,272–1,296 | 861–869 (parallel) | 901–906 |
| Agent turn, time to first token, 1 / 4 sessions (p50) | **0.21** / 0.24 s | **0.21 / 0.23 s** | 0.27 / 0.56 s | 0.39 / 0.39 s (agent; 0.26 s for one session in fast) | 0.41 / 0.78 s |
| A second question on a 19.5K / 73K-token document, time to first token | **0.05 / 0.17 s** | **0.05 / 0.17 s** | 0.47 / 1.55 s | 0.23 / 0.51 s (agent) | 0.15 / 0.43 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/decode-dark.svg">
  <img alt="Decode speed of one request (code, JSON, prose) and the total of 1, 4 and 8 concurrent requests for this engine, NInfer, vLLM and SGLang" src="images/decode-light.svg">
</picture>

Decode is the median of three runs; the concurrent sums are two runs; prefill is below. The figure is drawn by `scripts/plot_decode.py` from the same files. The agent scenario's turns
differ in length between engines (the model decides when to call tools), so only the time to the first token of a
later turn is compared.

#### Prefill

A long document that is not in any cache (`scripts/bench_agentic.py --scenarios longctx --longctx-tokens
32000,120000,250000`, seeds 0 and 1, two different documents), through the server. The first three rows are the usual
measure: prompt tokens divided by the time to the first token, an average over the whole prompt. Because attention
grows with the position, the speed at a given depth is lower; the second set of rows gives the speed between two
lengths, (difference in tokens) / (difference in time), the mean of the two seeds.

| Prompt tokens | This engine v0.7.0, DSpine | This engine v0.7.0, DFlash2 | NInfer `ebdc67e` | SGLang v0.5.23 | vLLM v0.34.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19.5K, average tok/s (time to first token) | **11,670–11,671** (1.67 s) | 11,518–11,552 (1.69 s) | 8,717–9,661 (2.02–2.24 s) | 7,725–7,764 (2.52 s) | 8,499–8,523 (2.29 s) |
| 73K | **9,067–9,135** (7.99–8.04 s) | 9,015–9,023 (8.09 s) | 6,202–7,000 (10.42–11.76 s) | 4,763–4,777 (15.26–15.32 s) | 5,025–5,042 (14.46–14.52 s) |
| 152K | **6,843–6,861** (22.2 s) | 6,764–6,810 (22.3–22.5 s) | 4,786–4,921 (30.9–31.8 s) | 2,994–3,014 (50.4–50.8 s) | 3,150–3,158 (48.1–48.2 s) |
| 0 → 19.5K, tok/s in the interval | **11,670** | 11,535 | 9,189 | 7,744 | 8,511 |
| 19.5K → 73K | **8,425** | 8,354 | 5,986 | 4,184 | 4,381 |
| 73K → 152K | **5,579** | 5,525 | 3,907 | 2,239 | 2,346 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/prefill-depth-dark.svg">
  <img alt="Prefill speed against the position in the prompt for this engine, NInfer, vLLM and SGLang" src="images/prefill-depth-light.svg">
</picture>

The time per prompt token grows in a straight line with the position in every engine. Fitting it as a + b ×
position (from the three intervals above, at their middle positions; `scripts/plot_prefill_depth.py` draws the
figure) separates the part that does not depend on the depth, mostly the GEMMs, from attention, which grows with it:

| | This engine v0.7.0, DSpine | NInfer `ebdc67e` | vLLM v0.34.0 | SGLang v0.5.23 |
| --- | ---: | ---: | ---: | ---: |
| a: per token at any depth (µs) | **76.7** | 97.5 | 88.7 | 97.7 |
| b: added per 1K tokens of position (µs) | **0.91** | 1.42 | 3.00 | 3.10 |
| 73K → 152K against 0 → 19.5K | **48%** | 43% | 28% | 29% |

So this engine is 1.3–1.5x faster than the others over the first 19.5K tokens, where the a term weighs most, and
1.4–2.5x between 73K and 152K, where attention (the b term) dominates.

The settings are those in the table below, except NInfer, which ran with one request and a 196,608-token context
for these runs (the 152K prompt does not fit its 131,072-token setting; with that setting 19.5K and 73K took 2.11–2.12
and 10.87–10.90 s). The time to the first token includes HTTP, tokenization, the draft model's pass over the prompt
and the first decode step.

| Engine | Version | Weights | KV cache | Speculative decoding | Settings |
| --- | --- | --- | --- | --- | --- |
| This engine | v0.7.0 | `gdnfp4` | NVFP4 | DSpine, 16-token blocks (adaptive verify rows) / DFlash2, 8-token blocks | defaults (`MAX_SEQS=8`) |
| [NInfer](https://github.com/Neroued/ninfer) | [`ebdc67e`](https://github.com/Neroued/ninfer/commit/ebdc67e5) (2026-11-16), built on this repository's `dev` image (CUDA 13.3) | `neroued/Qwen3.8-27B-nvfp4-NInfer` | FP8 | DFlash2, 7 draft tokens, `--proposal-head optimized` | `--max-context 131072 --max-concurrency 8` (prefill: `--max-context 196608 --max-concurrency 1`) |
| [SGLang](https://github.com/sgl-project/sglang) | [v0.5.23](https://github.com/sgl-project/sglang/releases/tag/v0.5.23) with two unmerged patches: embedding in host memory ([#37826](https://github.com/sgl-project/sglang/pull/37826), backported) and MTP weight sharing ([#37155](https://github.com/sgl-project/sglang/pull/37155)) | `nvidia/Qwen3.8-27B-NVFP4` | FP8 | fast: DFlash2 (one request at a time); agent / parallel: the checkpoint's MTP head, 5 steps | fast: 90K, 1 request (decode, C=1, one agent session); agent: 196K, 4 requests (C=4, agent, documents, prefill); parallel: 160K, 8 requests (C=8) |
| [vLLM](https://github.com/vllm-project/vllm) | [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) | `nvidia/Qwen3.8-27B-NVFP4` | FP8 | MTP, 3 tokens | 160K, 8 requests, a fixed 6.5 GiB KV cache |

The JSON files are in [results/](results/): this engine `20261123-*-{dspine,dflash2}-v070-*.json`, NInfer
`20261123-*-ninfer-ebdc67e-*.json`, SGLang `20261123-*-sglang-0523-*.json`, vLLM `20261123-*-vllm-0340-*.json`. Notes:

- NInfer prints its KV cache as an estimate at startup (KV and recurrent state share one pool). It sizes its memory
  from what `cudaMemGetInfo` reports free; under WSL2 that left 7.7 GiB for KV and state with this setting, and it keeps a
  further 9.5 GiB of pinned host memory for its context cache.
- SGLang's DFlash2 mode spends about 5 GB on the draft model and per-request verification states, so it serves one
  request at a time with a 90K context.
- `gdnfp4` also runs on vLLM (`scripts/export_gdnfp4.py` writes a checkpoint it reads); the measurements above use
  NVIDIA's checkpoint, which is what vLLM and SGLang serve by default.

## Qwen4-35B-A3B

`WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` with its defaults: KV cache `fp8` with FP8 indexer keys, the
DFlash 2 drafter (`QWEN4_SPEC=dflash:7`), `MAX_SEQS=4`, `MAX_TOKENS=262144`, `VISION=host`. Measured on 2026-12-08
on `c3c1c3c` (the serving image built from the checkout, CUDA 13.3), the same GPU, power limit, host and scripts as
above. The Qwen3.8-27B column repeats the 2026-11-23 runs of `gdnfp4` with DSpine.

### Speed

| Through the server | Qwen4-35B-A3B | Qwen3.8-27B (`gdnfp4`) |
| --- | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s, median of 3) | 669 / 729 / 411 | 407 / 742 / 250 |
| ... range | 600–671 / 709–764 / 395–437 | 400–422 / 721–749 / 248–254 |
| Concurrent, sum at C=1 / 4 (tok/s; reasoning prompt, 4,096 tokens each, 2 runs) | 632 / 1,275–1,277 | 318 / 872–899 |
| Concurrent, wall at C=4 (tok/s) | 1,203–1,206 | |
| Prefill of 19.5K / 73K / 152K tokens (tok/s, cold) | 15,868 / 15,012 / 14,097 | 11,669 / 9,135 / 6,852 |
| Time to first token, 19.5K / 73K / 152K | 1.23 / 4.86 / 10.8 s | 1.67 / 7.99 / 22.2 s |
| Decode after the 19.5K / 73K / 152K-token prompt (tok/s, 256 tokens) | 298 / 282 / 275 | |

The prompts, sampling and timing are those of [One request](#one-request), [Concurrent requests](#concurrent-requests)
and [Agent sessions and long documents](#agent-sessions-and-long-documents). Decode reads only the 8 experts each
token routes to (3B active parameters) instead of every weight. With four requests the experts they
route to differ, so the reads grow with the requests: the sum is twice one request's, not four times. Prefill time
per token grows little with the position: attention reads at most 2,048 tokens per query (the indexer that picks
them still scores the whole context, in groups of four tokens).

### Agent sessions and long documents

- **agent** (the scenario above): one session: time to the first token of a later turn 0.52 s (p50), decode
  500 tok/s (p50), 99.96% of the reusable prompt tokens from the prefix cache. Four at once: 0.21 s, 210 tok/s each,
  all of the reusable tokens. The turns differ between runs, so the decode rates are rough.
- **longctx**: a follow-up question on the same document: 19.5K tokens 0.05 s (first question 1.24 s), 73K 0.10 s
  (4.83 s).

The prefix cache works as Qwen3.8-27B's ([architecture.md](architecture.md#9-prefix-cache)): checkpoints of the
recurrent state in pinned host memory, at the positions the server asks for (the end of the system prompt, of each
message) and every `CHECKPOINT_INTERVAL` tokens, with the KV pages shared by reference. Before it had them (the
`c3c1c3c` build of 2026-12-08) a request could only continue a finished one kept in a free parking area: a follow-up
question on a document took as long as the first, and four agents at once reused 22% of the reusable tokens (4.5 s to
the first token of a later turn). Decode is unchanged (code / JSON / prose 670 / 734 / 412 tok/s,
`20261208-051803-qwen4-decode-pm32.json`; agent and longctx in `20261208-051723-qwen4-agent-pm32.json`).

### KV cache capacity

12,160 bytes per token (10 attention layers of FP8 K and V, 2 heads of 256, and FP8 indexer keys): the full
262,144-token context with `MAX_SEQS=4`, the vision tower and DFlash 2, 1.24 GiB of VRAM still free; 243,712 tokens
with `MAX_SEQS=8`; 148,480 with an f16 KV cache. Other KV types and drafters:
[configuration.md](configuration.md#qwen4-35b-a3b).

### A 1M-token context

`MAX_TOKENS=1048576 QWEN4_KV_RAM_GIB=12 QWEN4_EXPERTS_RAM_GIB=3`, otherwise the defaults (the KV pool: 339,264 tokens
in VRAM and 1,114,112 in host RAM, a 1 GiB staging range for prefill). `scripts/needle_test.py --tokens 1000000`
(8 access codes spread through filler code, `temperature` 0), measured on 2026-12-09:

| Drafter | Prompt | Time to first token | Decode | Needles |
| --- | ---: | ---: | ---: | --- |
| DFlash 2 (default) | 1,002,176 tokens | 148.1 s | 153.6 tok/s | 7 of 8 |
| none (`QWEN4_SPEC=none`) | 1,002,176 tokens | 143.3 s | 100.6 tok/s | 7 of 8 |

The missed code is the fifth of the eight (56% deep). The model leaves it out of its ordered list (0.06% where it
belongs) and, after the eighth, either ends the answer or adds it (through the engine library: 42% against 58%), so
small numerical differences decide it: the server ends there with or without the drafter, the engine library adds it.
It does not come from the KV pages in host RAM (the same outputs as in VRAM), the FP8 indexer keys (FP32 keys miss it
too) or the prefill chunk. Prefill slows down as the context grows (12,000 tokens/s at the start, 4,400 at
1M), since every token's indexer scores all the groups before it. A larger prefill chunk takes about 0.54 MiB of VRAM
per token of the chunk for its work buffers, so the KV in VRAM shrinks; the default 2048 stays. Through the engine
library with an 8,192-token chunk and FP32 indexer keys, without the drafter: 1,002,390 tokens in 127 s, and all 8 of
another set of needles. With all experts in VRAM the server starts the same
1M context with 110,208 tokens of the KV in VRAM.

Where the KV pages are does not change the outputs. A 146K-token prompt (f16 KV, 111K of it in host RAM against all in
VRAM): prefill 10.5 against 10.1 s, decode 162 against 173 tok/s; native Windows, 100K tokens (FP8 KV, 70K in RAM):
prefill 7.2 against 6.7 s, decode 226 against 243 tok/s.

### Qwen4-35B-A3B quality

There is no reference recording of the BF16 model (113.6 GB); the engine is checked against llama.cpp (`db7654fe`) on
the same GGUF. Next-token distributions over a prefill and over 128 decoded tokens
(teacher forcing, the top-20 distribution at each position): KL 0.053 (top-1 89.3%) and 0.034 with the default FP8 KV
cache, 0.050 and 0.029 with f16; llama.cpp's own prefill and decode differ by 0.027. Tasks through the server,
thinking off, greedy, measured on 2026-12-07 on an earlier build:

| Task | Qwen4-35B-A3B | llama.cpp, same GGUF | Qwen3.8-27B, GGUF `UD-Q4_K_XL` |
| --- | ---: | ---: | ---: |
| GSM8K (300 fixed questions) | 95.3% | | 95.7% |
| BFCL v3 simple / multiple / parallel / parallel_multiple | 90.2 / 90.5 / 63.5 / 73.0% | 89.2 / 90.5 / 59.5 / 75.5% | 97.0 / 96.5 / 78.5 / 81.5% |
| BFCL v3, all 1,000 | 81.5% | 80.8% | 90.1% |
| Japanese: JSQuAD / ja-en / en-ja / XL-Sum, LLM-judged | 98.0 / 93.0 / 86.0 / 93.8 | | 99.3 / 96.5 / 92.8 / 100 |

The parallel losses are mostly one call where several are expected, and llama.cpp makes the same ones, so they are
the model's. The Japanese set says Qwen4-35B-A3B writes Japanese a little worse than Qwen3.8-27B (translation into
Japanese and summaries most), not that the engine loses quality. The scripts are those of [Tasks](#tasks)
(`quality_gsm8k.py`, `quality_tools.py`, `quality_ja.py`).

### Reproduce

```bash
scripts/download-weights.sh --weights unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL
WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL docker compose up -d serve
uv run scripts/bench_agentic.py --label decode --scenarios decode --decode-reps 3
uv run scripts/bench_concurrent.py --label concurrent --prompts reason --concurrency 1,4 --max-tokens 4096 --reps 2 \
  --extra-body '{"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":0}'
uv run scripts/bench_agentic.py --label agent --scenarios agent,longctx
uv run scripts/bench_agentic.py --label prefill-s0 --seed 0 --scenarios longctx --longctx-tokens 32000,120000,250000
```

The runs are [results/](results/) `20261208-*-qwen4-*.json`.

## Power limit and energy

The same scripts at 400 W and at the card's default 575 W, on the same day (2026-10-27) and the same code (`1b1b430`),
serving with the defaults. The energy is the whole board's, read from NVML's cumulative energy counter before and after
each request (`scripts/bench_energy.py`), so it includes the idle power (about 30 W) during the request.

| | 575 W | 400 W | 400 W vs 575 W |
| --- | ---: | ---: | --- |
| Decode, one request, code / JSON / prose (tok/s, median) | 391 / 507 / 263 | 386 / 500 / 259 | 1–2% slower |
| Concurrent, sum at C=1 / 4 / 8 (tok/s) | 319 / 1,020 / 1,546 | 313 / 939 / 1,403 | 2 / 8 / 9% slower |
| Time to first token, 19.5K / 73K-token document | 1.48 / 7.04 s | 1.86 / 8.71 s | 20% slower |
| Board power: decode / C=8 / prefill (W) | 420–456 / 564 / 570 | 374–408 / 402 / 390–396 | |
| Energy, decode code / JSON / prose (tok/J) | 0.72–0.88 / 1.09–1.14 / 0.58–0.59 | 0.80–0.95 / 1.22 / 0.63–0.66 | 8–13% more tokens per joule |
| Energy, concurrent C=1 / 4 / 8 (tok/J) | 0.62 / 1.68 / 2.45 | 0.70 / 2.14 / 3.15 | 13 / 27 / 29% more |
| Energy, prefill of 11.9K / 44.4K tokens (prompt tok/J) | 23.3 / 20.5 | 27.1 / 23.6 | 15–16% more |

Decode of one request draws 420–456 W even when it may draw 575 W, so the 400 W limit barely slows it. Prefill and
many concurrent requests use whatever the limit allows: 575 W buys 9–26% more speed for 40% more power. At 575 W the
board peaked at 580 W and 81 °C. The energy rows of the concurrent requests are one run of 2,048 tokens per stream,
timed until the last stream ends, so their tok/s is below the rows above (4,096 tokens, decoding streams only).

```bash
uv run scripts/bench_energy.py --label energy
```

The runs are [results/](results/) `20261027-*-pl575-*.json` and `20261027-*-pl400-*.json`.

## Quality

### Next-token distributions (golden)

Teacher forcing over 13 prompts, 35,328 positions (Japanese and English prose, Python and C++; `bench/golden/`).
Each recording keeps the top-20 next-token distribution at every position; two recordings are compared by top-1
agreement and KL divergence. The NVFP4 lm_head takes its activations in two terms since 2026-11-23 (W4A4x2; one
term before, still `Q27_LM_HEAD_A4X2=0`): [results/20261123-pq21-lm-head.json](results/20261123-pq21-lm-head.json).

| Compared | Top-1, two terms (default) | KL | Top-1, one term | KL |
| --- | ---: | ---: | ---: | ---: |
| Engine vs reference model (NVIDIA's checkpoint, KV bf16) | 90.8% | 0.0278 | 89.2% | 0.0366 |
| NVIDIA's checkpoint vs the BF16 original (reference model) | 89.8% | 0.0322 | 88.7% | 0.0361 |
| Engine, default (`gdnfp4`, KV nvfp4) vs the BF16 original | 87.9% | 0.0426 | 87.1% | 0.0467 |
| Engine, `nvidia`, KV nvfp4 vs the BF16 original | 89.4% | 0.0343 | 88.2% | 0.0383 |
| Engine, `quasar`, KV nvfp4 vs the BF16 original | 87.7% | 0.0462 | 86.8% | 0.0500 |
| Engine, GGUF `UD-Q4_K_XL`, KV nvfp4 vs the BF16 original | 94.7% | 0.0099 | | |
| Engine, GGUF `UD-Q4_K_XL`, KV bf16 vs the BF16 original | 96.0% | 0.0071 | | |

The noise floor of W4A4 rounding, the reference model with a BF16 against an FP8 KV cache, is 89.1% / 0.0359 (one
term). With the FP8 KV cache, measured on 2026-10-11 with one term
([results/20261011-pr2-golden-v2.json](results/20261011-pr2-golden-v2.json)): `gdnfp4` 87.6% / 0.0445, `nvidia`
88.7% / 0.0362 and `quasar` 87.2% / 0.0475 against the BF16 original.

The engine is no further from the reference model than the reference model is from itself with another KV cache
type, so the kernels compute the model correctly; what remains against the BF16 original is the quantization of the
weights, the activations and the KV cache.

**code-cpp overlaps `gdnfp4`'s calibration text** (83.7% of code-cpp-4096 in runs of 32 tokens), which flatters
`gdnfp4` against the other checkpoints. Without code-cpp (30,592 positions) the default is at 87.1% / 0.0445 and
`nvidia` at 88.8% / 0.0351.

### Tasks

The default configuration through the server (thinking off, greedy unless noted):

| Task | Result | Script |
| --- | --- | --- |
| GSM8K (300 fixed questions) | 95.0% | `quality_gsm8k.py` |
| BFCL v3 non-live AST (simple, multiple, parallel, parallel_multiple; 1,000 questions) | 89.0% | `quality_tools.py` |
| Needle retrieval, 16 facts at 190K tokens | 16 / 16 | `needle_test.py --tokens 190000 --needles 16` |
| Needle retrieval, 16 facts at 256K tokens, seeds 0–3 | 58 / 64 | `needle_test.py --tokens 256000 --needles 16 --seed N` |
| Japanese: reading (JSQuAD), translation both ways (FLORES-200), summarization (XL-Sum), LLM-judged | 100 / 96.8 / 92.0 / 100 of 100, none worse than with the one-term lm_head | `quality_ja.py` |
| Synthetic image questions (70, exact answers) | 67 / 70 (vLLM 70) | `vision_quality.py` |

Notes:

- GSM8K, BFCL, needle retrieval and the Japanese set are from 2026-11-23, with the two-term lm_head; the one-term
  one on the same build got 94.7%, 89.4%, the same needles and 100 / 96.5 / 91.0 / 98.8
  ([results/20261123-pq21-lm-head.json](results/20261123-pq21-lm-head.json), [decisions.md](decisions.md#weights)).
- The NVFP4 KV cache costs parallel tool calls on short prompts: over BFCL's parallel categories (400 questions,
  temperature 0.7, three seeds) it gets 11 fewer right than the FP8 KV cache, nearly all by stopping a parallel
  call list early. After an agent's 32K- or 96K-token history (`quality_tools.py --context`) the difference is gone
  (-4 and +2 questions), which is how agents use the server. `KV_DTYPE=fp8` trades 42% of the KV capacity for it.
- The image questions were measured with NVIDIA's weights and the one-term lm_head; the three misses are close
  counting questions that the reference model gets wrong the same way.
- `WEIGHTS=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` (2026-11-24; its lm_head is Q6_K, so the two-term columns do not apply): golden as
  above, GSM8K 95.7%, BFCL 90.1% (parallel 78.5%), needles 16 / 16 at 190K and 61 / 64 at 256K, Japanese
  99.3 / 96.5 / 92.8 / 100 (none worse than `gdnfp4`, paired), image questions not run.
- The evaluation data is downloaded on first use into `bench/quality-data/` (pinned revisions). XL-Sum is
  CC BY-NC-SA 4.0 and is not redistributed here.

## Known weak spots

- **Several long requests decoding at once.** Decode attention is tuned for one long request or several short ones;
  four requests with long contexts each decode slower per request than the bandwidth would allow.
- **Prefill beyond 100K tokens** slows down as attention takes over (6,149 tok/s at 194K), and is power-bound.
- **More than eight concurrent requests** need kernel changes (the batched GEMMs handle up to 64 rows: 8 requests of
  up to 8 tokens).
- Only the RTX 5090 is supported.
