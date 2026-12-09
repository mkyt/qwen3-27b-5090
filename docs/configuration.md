# Configuration

Settings are kept in a TOML file of global settings and profiles ([below](#settings-files-and-profiles)), or set as
environment variables of `frontend/server.py`, with the same names and defaults however it is started (the exceptions
are in the first table of [How settings work](#how-settings-work), and `HOST`). The startup log prints the memory plan. Task IDs such as `P7-13` refer to
[decisions.md](decisions.md).

## Settings files and profiles

The settings can live in one TOML file, the same for Docker and the Windows package: **global settings** (the server
and the machine) and **profiles**, each a model with its memory, scheduling and the defaults of a request's options.
QJet ships a profile for each model it serves; yours can extend one and change what you need.

| Profile (`frontend/profiles/`) | What it serves |
| --- | --- |
| `qwen3.8-27b` | Qwen3.8-27B NVFP4 (`gdnfp4`), DSpine, 262K context, 8 requests at once (the built-in defaults) |
| `qwen3.8-27b-gguf` | Qwen3.8-27B from unsloth's GGUF `UD-Q4_K_XL` ([GGUF files](#gguf-files)) |
| `qwen4-35b` | Qwen4-35B-A3B from unsloth's GGUF `UD-Q4_K_XL`, DFlash 2, 262K context, 4 requests at once ([Qwen4-35B-A3B](#qwen4-35b-a3b)) |
| `qwen4-35b-1m` | `qwen4-35b` with the 1,048,576-token context: 12 GiB of the KV and 3 GiB of experts in pinned host RAM |

- **The file**: `QJET_CONFIG`, by default `config/qjet.toml` (Docker mounts `config/` at `/config`; the Windows
  package: `qjet.toml` next to the program). Start from `config/qjet.example.toml`. An update does not touch it. A
  relative `hf_home` is from the folder of the file.
- **The profile** the engine starts with: `profile = "NAME"` at the top of the file, or `QJET_PROFILE`. Without one,
  the server runs on the built-in defaults and the variables, as before profiles existed (the Windows package chooses
  `qwen3.8-27b`, the same settings). A profile's name with a dot is quoted in a table's name:
  `[profiles."qwen3.8-27b".engine]`.
- **Order**, the later winning: the built-in default (some depend on the model: the next tables; the Windows package
  adds its own, [below](#windows-package)) → the global settings → the profile and the ones it `extends` → a variable
  of the environment that is set and not empty (`.env` with Docker) → the stats page and the admin API, until a restart → for
  `[request_defaults]`, the request's own value. A table such as `chat_template_kwargs` merges key by key; when a
  request sets its reasoning (`reasoning_effort`, Anthropic `thinking`, `chat_template_kwargs.enable_thinking`),
  the profile's reasoning settings do not apply to it.
- `GET /admin/config` lists the profiles and each setting in effect with where it came from;
  `python frontend/config.py show` does the same without a server, `list` lists the profiles, `env` prints the
  variables a profile sets, `set KEY VALUE [--profile NAME]` writes one into the file (keeping its comments), and
  `migrate .env` (or `settings.ini`) writes a `qjet.toml` from variables.
- Unknown keys and bad values stop the server with the key named. A profile's `[env]` table passes other variables
  (such as the [development switches](#development-switches)) to the server and the engine; variables of the
  environment win over it, including those `compose.yaml` sets with a value.
- With Docker, `HOST`, `PORT` and the weights folder stay in `.env` and `./hf`: compose publishes the port and mounts
  the folder before the server reads the file. The image sets `HOST=0.0.0.0`, `PORT=8000` and `HF_HOME=/hf` inside
  the container, so `host`, `port` and `hf_home` of the file do not apply there. The server's log names every setting
  of the file that a variable of the environment overrides.

```toml
profile = "agents"

[server]
idle_unload_s = 1800

[profiles.agents]
extends = "qwen4-35b"

[profiles.agents.engine]
max_seqs = 8

[profiles.agents.request_defaults]
temperature = 0.7
chat_template_kwargs = { enable_thinking = false }
```

### All settings of the file

##### Global settings (the top level and `[server]`)

| Key | Variable | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- |
| `profile` | `QJET_PROFILE` | unset | engine restart | The profile the engine starts with (none: the built-in defaults) |
| `host` | `HOST` | 0.0.0.0 run directly; 127.0.0.1 with Docker and the Windows package | server restart | Address to listen on (0.0.0.0: the network; /admin has no authentication). With Docker, the address published on the host: set it in .env |
| `port` | `PORT` | `8000` | server restart | Port of the API and the web UI (Docker: set it in .env) |
| `hf_home` | `HF_HOME` | the Hugging Face default; Windows package: huggingface in its folder | server restart | Hugging Face cache the weights are downloaded to and loaded from (Docker: ./hf, a symlink moves it) |
| `trusted_origins` | `TRUSTED_ORIGINS` | unset | server restart | Web origins whose pages may POST from a browser, besides the server's own (`*`: any) |
| `engine_autostart` | `ENGINE_AUTOSTART` | true; the tray app: false | server restart | Load the engine at the start (false: at the first request, or from /ui) |
| `idle_unload_s` | `ENGINE_IDLE_UNLOAD_S` | 0; the tray app: 1800 | at once (admin API) | Seconds without a request after which the engine frees its VRAM (0: never) |
| `stats_sample_s` | `STATS_SAMPLE_S` | `1.0` | server restart | Seconds between the GPU samples of /ui (0: none) |
| `api_dump_dir` | `API_DUMP_DIR` | unset | server restart | Debugging: write every POST body to this directory |
| `wddm_margin_gib` | `WDDM_MARGIN_GIB` | `0.6` | engine restart | VRAM kept free for the display driver |
| `ram_reserve_gib` | `QJET_RAM_RESERVE_GIB` | `2.0` | engine restart | Host RAM kept available: no start if the pinned memory an engine would add leaves less |
| `load_threads` | `QJET_LOAD_THREADS` | `8` | engine restart | Threads reading the weight files ahead of the uploads |
| `open_ui` | `OPEN_UI` | `true` | server restart | Windows package, start.cmd: open the web UI at the start |

##### `[model]`

| Key | Variable | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- |
| `weights` | `WEIGHTS` | `"gdnfp4"` | engine restart | The weights: a weight variant of Qwen3.8-27B NVFP4 (gdnfp4, nvidia, quasar), ORG/NAME[@REVISION] of a checkpoint, a GGUF as llama.cpp names it (ORG/NAME[@REVISION]:QUANT or a .gguf file), or a model directory |
| `spec` | `SPEC` | dspine (dflash2 when only DFlash2 is downloaded) | engine restart | Speculative decoding: dspine, dflash2 or none (Qwen4-35B-A3B: on, with the drafter of model.drafter, or none): `dspine`, `dflash2`, `none` |
| `drafter` | `QWEN4_SPEC` | dflash:7 | engine restart | Qwen4-35B-A3B: the drafter, loaded alone: dflash:D (D 1..7) or mtp:D |
| `vision` | `VISION` | `"host"` | engine restart | Image and video input: the vision tower in pinned host memory (host), in VRAM (fp8, bf16), or none (off): `host`, `fp8`, `bf16`, `off` |
| `mmproj` | `QJET_MMPROJ` | mmproj-BF16.gguf of the GGUF's repository | engine restart | A GGUF's vision tower: the mmproj GGUF file |
| `served_model_name` | `SERVED_MODEL_NAME` | Qwen3.8-27B `"qwen3.8-27b"`; Qwen4-35B-A3B `"qwen4-35b-a3b"` | engine restart | The model's name in /v1/models (requests may use any name) |

##### `[engine]`

| Key | Variable | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- |
| `kv_dtype` | `KV_DTYPE` | Qwen3.8-27B `"nvfp4"`; Qwen4-35B-A3B `"fp8"` | engine restart | KV cache type (Qwen4-35B-A3B: bf16 is f16): `nvfp4`, `fp8k_nvfp4v`, `fp8`, `bf16` |
| `max_tokens` | `MAX_TOKENS` | `262144` | engine restart | Context limit of one request (Qwen3.8-27B at most 262,144; Qwen4-35B-A3B 1,048,576, past the VRAM with engine.kv_ram_gib) |
| `max_tokens_fit` | `MAX_TOKENS_FIT` | `true` | engine restart | Lower max_tokens to what the KV pool holds (false: do not start instead) |
| `max_seqs` | `MAX_SEQS` | Qwen3.8-27B `8`; Qwen4-35B-A3B `4` | engine restart | Requests the engine can run at once; more wait |
| `vram_budget_gib` | `VRAM_BUDGET_GIB` | free VRAM minus server.wddm_margin_gib | engine restart | VRAM budget of the engine (only lowers the automatic one) |
| `min_kv_tokens` | `MIN_KV_TOKENS` | `0` | engine restart | Do not start if the KV pool would hold fewer tokens |
| `kv_pool_tokens` | `KV_POOL_TOKENS` | `0` | engine restart | KV pool size in tokens (0: what the budget leaves) |
| `prefill_chunk` | `PREFILL_CHUNK` | `2048` | engine restart | Prefill chunk in tokens |
| `state_host_cache` | `STATE_HOST_CACHE` | `4.0` | engine restart | GiB of pinned host memory for prefix-cache checkpoints (0: no prefix cache) |
| `checkpoint_interval` | `CHECKPOINT_INTERVAL` | `8192` | engine restart | Distance between checkpoints inside a long prompt (a multiple of 64) |
| `act_a4x2` | `Q27_ACT_A4X2` | `"off"` | engine restart | Qwen3.8-27B NVFP4, the quality mode: two-term NVFP4 activations in every NVFP4 layer (all) or in decode / verify only (decode): `off`, `decode`, `all` |
| `image_max_pixels` | `IMAGE_MAX_PIXELS` | `4194304` | engine restart | Images are resized to at most this many pixels |
| `image_tokens` | `IMAGE_TOKENS` | 16,384, or what engine.prefill_chunk and engine.image_max_pixels need | engine restart | Rows of the image table in pinned host memory |
| `video_max_tokens` | `VIDEO_MAX_TOKENS` | the checkpoint's 12,288 | engine restart | Tokens of a video at most |
| `video_max_frames` | `VIDEO_MAX_FRAMES` | the checkpoint's 768 | engine restart | Frames sampled from a video at most |
| `idx_dtype` | `QWEN4_IDX_DTYPE` | `"fp8"` | engine restart | Qwen4-35B-A3B: the indexer's keys in the KV: `fp8`, `bf16`, `fp32` |
| `ple_io` | `QWEN4_PLE_IO` | ssd | engine restart | Qwen4-35B-A3B: the n-gram table read from its file as needed (ssd) or held in pinned RAM (ram, 11.5 GB): `ssd`, `ram` |
| `experts_ram_gib` | `QWEN4_EXPERTS_RAM_GIB` | 0 | engine restart | Qwen4-35B-A3B: GiB of experts in pinned host RAM instead of VRAM |
| `experts_adapt` | `QWEN4_EXPERTS_ADAPT` | 1 (1:32:2:16) | engine restart | Qwen4-35B-A3B with experts in RAM: swap them as the routing changes (1, 0, or every:swaps[:every:swaps]) |
| `experts_stage` | `QWEN4_EXPERTS_STAGE` | 8 tokens per MiB of a layer's experts in RAM | engine restart | Qwen4-35B-A3B with experts in RAM: a prefill of at least this many tokens copies a layer's RAM experts ahead (0: never) |
| `experts_lend_gib` | `QWEN4_EXPERTS_LEND` | 0 | engine restart | Qwen4-35B-A3B: GiB of VRAM experts the KV pool may borrow |
| `kv_ram_gib` | `QWEN4_KV_RAM_GIB` | 0 | engine restart | Qwen4-35B-A3B: GiB of pinned host RAM the KV pool goes on into past the VRAM |
| `kv_stage_mib` | `QWEN4_KV_STAGE_MIB` | one sequence's worth | engine restart | Qwen4-35B-A3B with engine.kv_ram_gib: MiB of VRAM prefill stages host KV pages through |
| `ckpt_kv_ram_gib` | `QJET_KV_RAM_GIB` | 0 | engine restart | Qwen4-35B-A3B: GiB of pinned host RAM for prefix-cache checkpoints' KV pages instead of dropping them |

##### `[scheduler]`

| Key | Variable | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- |
| `admit_kv` | `ADMIT_KV` | `true` | at once (admin API) | A waiting request starts only when the KV pool can take it |
| `kv_reserve_tokens` | `KV_RESERVE_TOKENS` | `4096` | at once (admin API) | Output tokens per request admit_kv keeps room for |
| `min_seq_tps` | `MIN_SEQ_TPS` | `0.0` | at once (admin API) | Start another request only if each keeps this many tok/s (0: off) |
| `decode_share` | `DECODE_SHARE` | `0.5` | engine restart | Seconds of decoding per second of prefill |
| `sched_quantum_ms` | `SCHED_QUANTUM_MS` | `50.0` | engine restart | Decode turn of a request |
| `batch_decode` | `BATCH_DECODE` | `true` | engine restart | Requests in decode step together |

##### `[request_defaults]`

| Key | Variable | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- |
| `temperature` |  | `1.0` | the next request | Sampling temperature |
| `top_p` |  | `0.95` | the next request | top_p |
| `top_k` |  | `20` | the next request | top_k (0 or less: none) |
| `min_p` |  | `0.0` | the next request | min_p |
| `presence_penalty` |  | `0.0` | the next request | presence_penalty |
| `frequency_penalty` |  | `0.0` | the next request | frequency_penalty |
| `max_tokens` |  | up to the context limit | the next request | Output tokens of a request that sets none (OpenAI chat and Responses; Anthropic requests always set it; completions: 16) |
| `reasoning_effort` |  | the model's default (high) | the next request | reasoning_effort of a request that does not set its reasoning (none: no reasoning) |
| `chat_template_kwargs` |  | unset | the next request | chat_template_kwargs, merged key by key under the request's own |


## How settings work

**Keep a setting in one file; try one on the stats page.** A value in the file applies from the next start of the
server. A change on the stats page or through the admin API applies to the running server and is gone when it restarts.

| | Docker (`serve`, `serve.sh`, `serve.cmd`) | Windows package: `start.cmd` | Windows package: tray app |
| --- | --- | --- | --- |
| The file | `config/qjet.toml`, and `.env` next to `compose.yaml` (its variables win) | `qjet.toml` next to the program | the same `qjet.toml` |
| Changing the file | An editor, `frontend/config.py set` | An editor | **Settings** in the tray menu ([below](#settings-window)), or an editor |
| Order | The defaults, `qjet.toml`, then the shell's variables and `.env` | The defaults, the package's (`app\package.toml`), `qjet.toml`, then the environment | the same as `start.cmd` |
| Address and port | `HOST`, `PORT` in `.env`: the address published on the host | `server.host`, `server.port` | the same as `start.cmd` |
| Where the weights are | `./hf` (a symlink moves them; `HF_HOME` is `/hf` in the container) | `server.hf_home`, by default `huggingface\` in the folder | the same as `start.cmd` |
| Getting the weights | Before the start: `scripts/download-weights.sh` | The profile's, downloaded at each start if missing | the same as `start.cmd`, with the progress in the tray |
| `engine_autostart` default | true: loads at the start | true: loads at the start | **false: loads at the first request** |
| `idle_unload_s` default | 0: stays loaded | 0: stays loaded | **1800: unloads after 30 minutes** |

What it takes for a setting to change depends on who reads it, and when:

| Takes effect | Settings | Change it for now | Keep it |
| --- | --- | --- | --- |
| At once | `ENGINE_IDLE_UNLOAD_S` | Stats page, `POST /admin/engine/idle` | The file |
| At once | `MIN_SEQ_TPS`, `ADMIT_KV`, `KV_RESERVE_TOKENS` | `POST /admin/concurrency` | The file |
| At once | `target_seqs` | `POST /admin/concurrency` | Cannot be kept: there is no variable (`MAX_SEQS` is the upper limit that can) |
| When the engine restarts | `WEIGHTS`, `KV_DTYPE`, `SPEC`, `VISION`, `MAX_SEQS`, `MAX_TOKENS`, `VRAM_BUDGET_GIB`, `Q27_ACT_A4X2` | Stats page ([Start settings](#start-settings)), `POST /admin/engine` | The file. The page lists the lines to add, for these and for `ENGINE_IDLE_UNLOAD_S` |
| When the engine restarts | The profile, and with it every setting of a profile (also another model) | `POST /admin/engine` with `profile` | The file (`profile = "NAME"`) |
| When the server restarts | The global settings, such as `HOST`, `PORT`, `HF_HOME`, `ENGINE_AUTOSTART`, and a variable's change | Not possible | The file |

- Restarting the engine reloads the weights, fails the requests in flight and empties the prefix cache. Restarting the
  server does the same if the engine is loaded, and also closes the stats page's connection for a moment.
- A profile switch restarts the engine on the profile's settings, also of another model or tokenizer: the server
  takes the new model's tokenizer, chat template and request defaults at the same time. The start settings of the
  stats page change the weights only to those of the same model and tokenizer; for others, switch the profile.
- With Docker, restart the server with `docker compose up -d serve` (or `scripts/serve.sh up`): it recreates the
  container when a value changed. `docker compose restart` keeps the old values. With `start.cmd`, close it and run it
  again. The tray app's settings window does what its changes need when you apply them.
- Only variables listed in the `serve` service of `compose.yaml` reach the container. That is all of this page except
  `HOST` and `PORT` (published by compose, above), the Windows package's, and most of
  [Development switches](#development-switches): add those in `compose.override.yaml`.
- Names: the serving settings have no prefix (`WEIGHTS`, `KV_DTYPE`, ...). Switches of the shared engine code and
  runtime (kernels, memory, loading, video decoding, the library path) start with `QJET_`; switches of one model
  start with that model's prefix (Qwen3.8-27B: `Q27_`). The shared switches were called `Q27_*` before: the old names
  (`Q27_LOAD_THREADS`, `Q27_LIB`, ...) still work, with a warning in the log, when the new name is unset.

## Using it from other machines

By default Docker and the Windows package accept connections from this PC only. To use the server from other machines on
your network, set `HOST` to `0.0.0.0`:

| | What to do |
| --- | --- |
| Windows package, tray app | **Settings**, then **Address** `0.0.0.0` and **Apply**, or `host = "0.0.0.0"` under `[server]` in `qjet.toml` |
| Windows package, `start.cmd` | `host = "0.0.0.0"` under `[server]` in `qjet.toml`, then run it again |
| Docker on native Linux | `HOST=0.0.0.0` in `.env` next to `compose.yaml`, then `docker compose up -d serve`. Nothing else is needed |
| Docker under WSL2 | The same, and also one of the two settings below: WSL2 does not take connections from the network by default |

Use `0.0.0.0` rather than the PC's own address: the tray app and `scripts/serve.sh` check the server on `127.0.0.1`.

**Security:** there is no authentication. Anyone who can reach the port can use the model, and can stop the engine and
change its settings through the admin API and the stats page. It can also make the server fetch image and video URLs
from the server's network (including addresses only that machine can reach). Do this only on a network you trust, and
do not forward the port to the internet.

POST requests that a browser sends from a page of another site (an `Origin` header other than the server's own) get
403, so a web page you visit cannot use the server through your browser, even when it listens only on `127.0.0.1`.
API clients send no `Origin` and are not affected, nor is the built-in UI. Behind a reverse proxy, the proxy must pass
`Host` or set `X-Forwarded-Host`. `TRUSTED_ORIGINS` allows other origins.

**Windows Firewall:** the first start of the Windows package with `0.0.0.0` asks whether to allow Python; allow it for
private networks. If you closed that prompt, add a rule in an administrator PowerShell:

```powershell
New-NetFirewallRule -DisplayName "Qwen3.8-27B" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
```

**Linux firewalls:** Docker publishes ports with its own iptables rules, ahead of `ufw` and `firewalld`'s usual rules, so
the port opens without a firewall rule and those tools' rules do not close it. To limit who can connect, use Docker's
`DOCKER-USER` chain or a firewall in front of the PC.

**WSL2** ([Microsoft's documentation](https://learn.microsoft.com/en-us/windows/wsl/networking)), either of:

- Mirrored networking (Windows 11 22H2 or later): add `networkingMode=mirrored` under `[wsl2]` in `%USERPROFILE%\.wslconfig`,
  run `wsl --shutdown`, and allow the port in an administrator PowerShell:

  ```powershell
  New-NetFirewallHyperVRule -Name "Qwen3.8-27B" -DisplayName "Qwen3.8-27B" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8000
  ```

- A port proxy, in an administrator PowerShell, plus the Windows Firewall rule above. The WSL address can change when WSL
  restarts; run it again then.

  ```powershell
  netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 connectport=8000 connectaddress=(wsl hostname -I).Trim()
  ```

**On the other machine,** use the PC's address in place of `127.0.0.1`: the API at `http://<address>:8000/v1` (Anthropic
clients: `http://<address>:8000`), the stats page at `http://<address>:8000/ui` and the chat page at
`http://<address>:8000/chat`. With another `PORT`, change the port everywhere above.

## Serving

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `frontend/server.py` run directly: 0.0.0.0. Docker and the Windows package: 127.0.0.1 | Address to listen on. `0.0.0.0`: the network ([Using it from other machines](#using-it-from-other-machines)). With Docker, the address published on the host: the server in the container always listens on all its addresses |
| `PORT` | 8000 | Port of the API and the web UI. With Docker, the port published on the host; in the container it stays 8000 |
| `TRUSTED_ORIGINS` | empty | Web origins (`scheme://host[:port]`, comma-separated; `*`: any) whose pages may send POST requests from a browser, besides the server's own. The server sends no CORS headers, so such a page can only send them, not read the answers ([Using it from other machines](#using-it-from-other-machines)) |
| `SERVED_MODEL_NAME` | `qwen3.8-27b` (`qwen4-35b-a3b` for Qwen4-35B-A3B) | Name in `/v1/models` (requests may use any model name) |
| `MAX_TOKENS` | 262144 | Context limit of one request (at most 262,144; Qwen4-35B-A3B 1,048,576, past what the VRAM holds with `QWEN4_KV_RAM_GIB`). If the KV pool cannot hold it, `MAX_TOKENS_FIT` lowers it; the value in effect is in the startup log (`max_tokens ... lowered to`) and in `/v1/models` (`max_model_len`) |
| `MAX_TOKENS_FIT` | 1 | 1: start with `MAX_TOKENS` lowered to what the KV pool holds (a multiple of 1,024). 0: fail to start instead (the service then restarts every 60 s). The engine library (`q27lib.Engine`) defaults to 0 |
| `MAX_SEQS` | 8 (4 for Qwen4-35B-A3B) | Requests the engine can run at once (1–8); more wait in a queue. How many actually run is decided while running (`ADMIT_KV`, `MIN_SEQ_TPS`, `target_seqs` of the admin API). Each request beyond the first has a 189.6 MiB parking area at the top of the KV pool, lent to the KV cache while unused (P7-13), so `MAX_SEQS=8` costs about 0.25 GiB of fixed per-request buffers. KV pool with gdnfp4, NVFP4 KV and DFlash2: 620,096 tokens with 4, 605,504 with 8 (DSpine's tables take about 3,600 tokens of it: 601,856 with 8) |
| `ADMIT_KV` | 1 | 1: a waiting request starts only when the KV pool can take it: free pages plus pages held only by prefix-cache checkpoints must cover the remaining prompts of the running requests, `KV_RESERVE_TOKENS` of output per request, and one more parking area. With nothing running a request always starts. 0: start by count only (a request that later runs out of KV is suspended) |
| `KV_RESERVE_TOKENS` | 4096 | Output tokens per request that `ADMIT_KV` keeps room for (or the request's remaining `max_tokens`, if smaller) |
| `MIN_SEQ_TPS` | 0 | Lower bound of tokens per second per request; 0 disables it. Another request does not start if it would push each below this. The prediction uses the measured speed at each number of running requests (decode turns, about the last 10 s); unmeasured counts are scaled from smaller ones by the step time |
| `DECODE_SHARE` | 0.5 | Seconds of decoding given to running requests per second of prefill, so output does not stall during a long prefill |
| `SCHED_QUANTUM_MS` | 50 | Length of a decode turn (with `BATCH_DECODE=0`, the interval between requests' turns; a switch costs about 1 ms) |
| `BATCH_DECODE` | 1 | 1: requests in decode advance together in one batched speculative step (P6-10; about 2.3x aggregate at 4 requests; each request's tokens are the same as alone). 0: requests take turns |
| `PREFILL_CHUNK` | 2048 | Prefill chunk in tokens (8,192 is only 2.5% faster at 32K and needs 4x the activations, P5-4) |
| `KV_DTYPE` | `nvfp4` (`fp8` for Qwen4-35B-A3B) | `nvfp4`, `fp8k_nvfp4v`, `fp8` or `bf16`. Qwen4-35B-A3B: the same formats for its sparse-attention KV (`bf16` is f16 there); its quality gate against llama.cpp (KL of prefill / decode tail) is 0.050 / 0.029 with f16, 0.053 / 0.033 with FP8, 0.061 / 0.036 with `fp8k_nvfp4v` and 0.068 / 0.044 with NVFP4, so FP8 is its default; contexts on a 32 GB card with `MAX_SEQS=4`, the vision tower and the server's drafter (DFlash 2) and FP8 indexer keys (`QWEN4_IDX_DTYPE`): 148,480 (f16) and the full 262,144 with FP8, `fp8k_nvfp4v` or NVFP4 (`MAX_SEQS=8`: 132,096 f16, 243,712 FP8, 262,144 NVFP4), and FP8 / NVFP4 prefill about 4% faster than f16. Qwen3.8-27B: `fp8k_nvfp4v` stores K in FP8 and V in NVFP4 (25 KiB per token): with the GGUF weights about half NVFP4's error (perplexity +0.44% against +0.63% for NVFP4 and +0.36% for FP8, KL 0.0074 to the BF16 original like FP8's) and 376,256 tokens at 262K (434,048 with `gdnfp4`; PK-7). NVFP4 holds about 1.7x the tokens of FP8 (589,888 against 339,968 at 262K with gdnfp4), prefills as fast or faster (+1 / +6 / +9% at 19K / 73K / 194K, P7-8), and costs a little KL against the BF16 original (0.0470 against 0.0445 with FP8 KV, both measured with the one-term `lm_head`); GSM8K, the Japanese set and needle retrieval are the same. BFCL `parallel` is about 3 points lower than FP8 on short prompts and the same after 32K / 96K of agent context (P4-11, P7-8, P7-9) |
| `WEIGHTS` | `gdnfp4` | `gdnfp4`: GDN projections in NVFP4, attention projections FP8 ([juzbox/Qwen3.8-27B-NVFP4-GDN](https://huggingface.co/juzbox/Qwen3.8-27B-NVFP4-GDN), pinned revision, `scripts/download-weights.sh`; PQ-14). `nvidia`: NVIDIA's checkpoint as is (GDN / attention projections FP8). A GGUF, named as llama.cpp's `-hf` names it: `ORG/NAME:QUANT` or `ORG/NAME@REVISION:QUANT` (e.g. `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL`), or a `.gguf` file; everything from it, llama.cpp's blocks as they are, the tokenizer and chat template from its header and the vision tower from the repository's `mmproj-BF16.gguf` (see [GGUF files](#gguf-files); `scripts/download_weights.py --weights ORG/NAME:QUANT` fetches both). unsloth's `UD-Q4_K_XL` (17.7 GB) is closer to the BF16 original than gdnfp4 (golden KL 0.0071 against 0.043) but slower: prefill about 0.35 times, decode about 0.85 times. `quasar`: the QUASAR-QAT checkpoint, every projection NVFP4, weaker at parallel tool calls (`scripts/download-weights.sh --quasar`; its BF16 `lm_head` is replaced by NVIDIA's NVFP4 one through `Q27_LM_HEAD_CKPT`). Or another NVFP4 checkpoint of Qwen3.8-27B on the Hugging Face Hub, e.g. a fine-tune: `ORG/NAME` (its main branch) or `ORG/NAME@REVISION`, downloaded with `scripts/download_weights.py --weights ORG/NAME` (which first checks that the engine takes it) or `scripts/download-weights.sh --repo ORG/NAME` (see [Other checkpoints](#other-checkpoints)). A GGUF of Qwen4-35B-A3B, named the same way, e.g. `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (both files, the n-gram table in pinned host memory: 11.5 GB of RAM), with RadixArk's DFlash 2 drafter (`libqwen4.so`; see [Qwen4-35B-A3B](#qwen4-35b-a3b)). Or a model directory inside the container. From Python: `qwen27b.weights.engine_target(...)`; scripts take `--weights` |
| `SPEC` | `dspine` | `dspine` (speculative decoding with the DSpine draft, `tencent/Qwen3.8-27B-DSpine-b16`: blocks of up to 16, adaptive width), `dflash2` (the DFlash2 draft, blocks of 8) or `none`. Unset with only DFlash2 downloaded (a checkout from before DSpine became the default), the server uses DFlash2 and logs a warning; `scripts/download-weights.sh` gets DSpine |
| `Q27_DRAFT_BLOCK` | `16` | DSpine: rows of a single sequence's draft block (the last token and the drafted ones), 2..16 (DSpine was trained on 16; fewer rows verify faster). Batched steps (several sequences decoding) always draft 8 per sequence |
| `Q27_DRAFT_WINDOW` | `2048` | DSpine: the draft's context window (its attention and context ring), 256..8192. DSpine was trained with 8,192, but at a 32K context that accepted no more tokens than 2,048 and made each step 0.2-0.3 ms longer; its ring takes 160 MiB per sequence at 8,192, 40 MiB at 2,048 (as DFlash2's) |
| `Q27_SPEC_ADAPT` | `1` | Adaptive verify width when the draft's block is longer than 8 (DSpine): a sequence verifies `Q27_SPEC_ADAPT_LOW` (8) rows while the moving average of its tokens per step (`Q27_SPEC_ADAPT_ALPHA`, 0.125) is below `Q27_SPEC_ADAPT_DOWN` (4.0), and the full block again once it reaches `Q27_SPEC_ADAPT_UP` (4.5). Only past steps decide the width, so the output distribution is unchanged. `0`: always the full block |
| `Q27_SPEC_ADAPT_BATCH` | `1` | DSpine, requests that step together: each verifies 4, 8, 12 or 16 rows, chosen from its own tokens per batched step at the rows it ran (a moving average per width; untried widths are extrapolated) and a model of the step's time (the GEMMs step up every 16 rows of the total), within the row budget (8 per request of `MAX_SEQS`). Masked (structured output) requests keep 8. Only past steps decide the rows, so the output distribution is unchanged. Needs `Q27_SPEC_ADAPT`. `0`: 8 rows each |
| `Q27_SPEC_CUT` | `1` | DSpine, batched steps of 2 or more requests without a grammar mask: after the draft, each request verifies only the prefix of its drafted rows (4, 8, .. or all) that maximizes the step's expected tokens per ms. The expected tokens come from the draft's own 16 x 16 tables (a calibrated per-position accept model, marginalized over the selector's draws), before any draw is looked at, so the output distribution is unchanged. Costs a host round trip between the draft and the verify (about 0.1 ms). `0`: every request verifies all the rows it drafted |
| `Q27_BATCH_DEV_ROWS` | `1` | Batched steps: the kernels read the requests' row layout from device memory (written by the step's CUDA graph from a host buffer), so one graph serves every split of the same shape (requests, total rows, longest request's rows) and a new split costs nothing. Outputs are the same as with `0`. In-process against `0` (the graph re-captured and updated for each new split, about 0.55 ms): four / eight requests greedy +2.0% / +0.5%, sampled +1.4% / +1.7%; four requests at a 16K context +1.3% / +1.0% (greedy / sampled). `0`: the layout is in the kernels' arguments |
| `Q27_SPEC_ADAPT_HYST` | `0.01` | `Q27_SPEC_ADAPT_BATCH`: a lane's rows change only when that raises the step's expected tokens per ms by more than this fraction (with `Q27_BATCH_DEV_ROWS=0`, each new split of the rows re-captures the step's CUDA graph, about 1.2 ms) |
| `Q27_SPEC_ADAPT_PERIOD` | `8` | `Q27_SPEC_ADAPT_BATCH`: batched steps between the decisions (between them the rows stay) |
| `Q27_SPEC_ADAPT_BATCH_ALPHA` | `0.03125` | `Q27_SPEC_ADAPT_BATCH`: rate of the lanes' moving averages. Slower than a single request's (`Q27_SPEC_ADAPT_ALPHA`) because the rule compares lanes: with 1/8, requests of one kind looked different by chance and traded rows at a loss (four sampled reasoning requests 5% slower) |
| `Q27_DRAFT_QUANT` | `fp4` | Draft linear layers: `fp4`, `fp8` or `bf16` (same acceptance, FP4 is fastest) |
| `Q27_DRAFT_VOCAB` | `bench/draft-vocab/vocab-128k.txt` | Candidate vocabulary of the draft (`tools/draft_vocab.py`); `none` for the full vocabulary |
| `STATE_HOST_CACHE` | 4 | GiB of pinned host memory for prefix-cache checkpoints (4 = 21 checkpoints of Qwen3.8-27B, 46 of Qwen4-35B-A3B; 0 disables the cache; the server sets 4 when unset, the engine library defaults to 0). The slots are not allocated at startup (pinning 4 GiB takes about 1.8 s on WSL2): one by one while the server is idle, or when a checkpoint needs one |
| `KV_POOL_TOKENS` | 0 | KV pool size in tokens (0 = all the VRAM budget leaves). When set, it is the KV cache with every parking area in use; the pool is that plus the parking areas (P7-13) |
| `CHECKPOINT_INTERVAL` | 8192 | Distance between checkpoints inside a long prompt (a multiple of 64) |
| `VISION` | `host` | Image input. `host`: the vision tower's BF16 weights (0.86 GiB) stay in pinned host memory and are streamed to the GPU one layer ahead of the computation; the KV pool loses 192 tokens, small images take +13 ms (the copy is about 20 ms), 1024x1024 and larger +1–4 ms; output identical to `bf16`. `fp8`: E4M3 weights with per-row scales on the GPU, widened per layer (0.43 GiB; embedding error about 3x that of `bf16`, answers can change). `bf16`: BF16 weights on the GPU (fastest, 0.86 GiB). `off`: requests with images get HTTP 400 (the engine library's default). Activations and the weight staging (90 MiB) share the prefill's buffers |
| `IMAGE_MAX_PIXELS` | 4194304 | Images are resized to at most this many pixels (2048x2048 = 4,096 tokens, 370 ms in the vision tower) |
| `IMAGE_TOKENS` | 16384 | Rows of the image table (embeddings in pinned host memory, 10 KiB per token: 160 MiB). Not a limit on a request's images: the table holds the images near one prefill call (two prefill chunks and the largest image at each end), reusing the rows of those the prompt has passed. An image larger than the table: HTTP 400. Unset or empty: 16,384, or what `PREFILL_CHUNK` and `IMAGE_MAX_PIXELS` need when that is more |
| `VIDEO_MAX_TOKENS` | the checkpoint's 12,288 | Tokens of a video at most (the pixels of all its sampled frames together, 2,048 per token; the checkpoint's `size.longest_edge`), besides the time stamps of its pairs. A pair of frames takes at most 768 tokens all the same, so a video of up to 16 pairs (16 s at 2 frames per second) keeps its size; longer ones get larger frames. A request's `mm_processor_kwargs.size.longest_edge` replaces it for that request ([Long videos](#long-videos)) |
| `VIDEO_MAX_FRAMES` | the checkpoint's 768 | Frames sampled from a video at most (2 per second until then), and the most a request's `num_frames` / `min_frames` / `max_frames` may ask for |
| `VRAM_BUDGET_GIB` / `WDDM_MARGIN_GIB` | free − 0.6 / 0.6 | VRAM budget and the margin kept free for the display driver. The budget is never above the automatic one (free − margin, at most 30.3 GiB for the process): beyond it the driver moves memory to system RAM without an error, about 7 times slower. A higher `VRAM_BUDGET_GIB` is lowered, with a line in the log |
| `QJET_DEVICE_FREE_BYTES` | set by the server | Free VRAM with other programs counted (NVML), which the engine's budget uses if it is below what `cudaMemGetInfo` says |
| `MIN_KV_TOKENS` | 0 | Do not start the engine if the KV pool would hold fewer tokens (other programs are using the GPU, or a low budget). 0: start with the KV pool that fits ([Too little VRAM](#too-little-vram)) |
| `QJET_RAM_RESERVE_GIB` | 2 | Host RAM kept available: the engine does not start if the pinned host memory it would add (Qwen4-35B-A3B's `QWEN4_EXPERTS_RAM_GIB`) leaves less than this available. Pinned memory is never swapped out, and a host that swaps stalls everything |
| `QJET_KV_RAM_GIB` | 0 | Qwen4-35B-A3B: pinned host memory (GiB, allocated as needed) for the KV pages of prefix-cache checkpoints. When the KV pool runs out of pages, the least recently used checkpoint's pages move to host RAM instead of the checkpoint being dropped; a request that resumes it copies them back (the outputs are the same). Needs `STATE_HOST_CACHE` |
| `QJET_LOAD_THREADS` | 8 | Threads that read the weight files ahead of the uploads (the bytes loaded are the same with any number). On WSL2 one read stream from a Windows drive (`/mnt/d`, virtiofs) gets 1.2–1.5 GB/s; 4 to 16 threads reach the filesystem's 2.6–2.8 GB/s, and the engine starts in about 10 s instead of 18–21 s. A copy of the weights on the Linux file system, `cache/weights/<org>--<name>/<revision>/` (`cp -L` of the HF snapshot; used before the HF cache when present; the serve container sees it when `compose.override.yaml` mounts `./cache/weights:/work/cache/weights:ro`), starts in about 3.3 s while it is in the page cache |
| `QJET_ROW_READ_THREADS` | (unset) | Tables read from their file on demand (Qwen4-35B-A3B with `QWEN4_PLE_IO=ssd`): read only with this many threads, instead of Linux kernel AIO / Windows IoRing (or a completion port) for small lookups. Windows reads lookups of more than 512 pages from 32 threads either way. Threads that sleep between lookups add about 0.4 ms to each on WSL2, 0.05–0.1 ms on Windows |
| `QJET_ROW_READ_STATS` | (unset) | `1`: at exit, print the reads of tables read on demand (calls, rows and time per call; the row cache's hits) to stderr |
| `SERVE_TAG` | `latest` | Tag of the serving image `ghcr.io/mkyt/qjet` (compose): `latest` (main), a version such as `1.0.0`, or `sha-<commit>`. `docker compose pull serve` fetches it; `--build` builds it from the checkout instead |
| `ENGINE_AUTOSTART` | 1 | 0: the server starts with the engine stopped (no VRAM in use). Requests get 503 until it is started at `/ui` or with `POST /admin/engine`; with `ENGINE_IDLE_UNLOAD_S` above 0, the first generation request loads it instead |
| `ENGINE_IDLE_UNLOAD_S` | 0 | Seconds without a request after which the engine stops and frees its VRAM; the next generation request loads it again and waits for it ([Unloading when idle](#unloading-when-idle)). 0: off, the engine stays ready |
| `STATS_SAMPLE_S` | 1 | Seconds between the GPU samples (NVML: utilization, power, clocks, temperature, memory) of the stats page `/ui`; the last 10 minutes are kept. 0: no sampling (the page still shows requests, VRAM and the log) |
| `API_DUMP_DIR` | unset | Debugging: write the body of every POST to this directory, created if missing (to see what a client sends; may contain personal data). In the Windows package, a full path in `qjet.toml` (`server.api_dump_dir`) |

### Attention numerics

| Variable | Default | Meaning |
| --- | --- | --- |
| `QJET_ATTN_FP8` | empty | Prefill attention MMAs, read per call. Empty: `2` with FP8 KV, `3` with NVFP4 KV (`2` without the staging buffer). FP8 KV: `2` QK^T and P·V in FP8, `1` P·V only, `0` BF16. NVFP4 KV: `3` QK^T on native FP4 MMAs (Q quantized to NVFP4, K as cached, V from the E4M3 staging buffer; P7-8), `2` K and V rounded to E4M3 for FP8 MMAs, otherwise exact in f16. FP8 K + NVFP4 V KV: `2` only |
| `QJET_ATTN_FP4_STAGE` | 1 | NVFP4 KV prefill: `1` converts the context to an E4M3 staging buffer once per layer and chunk (mode 3: V only, 1 KiB per token of `max_tokens`, 256 MiB at 262K; with `QJET_ATTN_FP8=2` at startup K and V, 2 KiB per token, bit-identical to per-CTA conversion). `0`: convert in every CTA (mode 2). Sized at startup, read per call. FP8 K + NVFP4 V KV: V only, always; `0` is refused |
| `QJET_ATTN_TC_F8` | empty | Decode / verify attention MMAs, read per call. Empty or `1`: FP8 with FP8 and NVFP4 KV (P7-7; FP8 KV since P3-36), `0`: BF16 / f16 (a 16-row verify then takes two launches with FP8 KV). FP8 means Q in E4M3 with per-row scales, NVFP4 KV re-rounded to E4M3, P in E4M3: 8% faster speculative steps at 131K and at 8 x 32K, no change on golden or needle retrieval. FP8 K + NVFP4 V KV: always on |

## Long videos

By default a video is sampled as the checkpoint's processor does it: 2 frames per second, at most 768 frames and
12,288 tokens. That fits short clips, but a 10-minute 1080p video gets 224 x 128 pixels a frame. Two settings give a
video more of the context, `VIDEO_MAX_TOKENS` (T below) and `VIDEO_MAX_FRAMES` (F), with the sampling rate (fps) of
a request:

```bash
VIDEO_MAX_TOKENS=131072 VIDEO_MAX_FRAMES=2048 docker compose up -d serve
```

Or per request, within `VIDEO_MAX_FRAMES`:
`"mm_processor_kwargs": {"fps": 2, "max_frames": 2048, "size": {"longest_edge": 268435456}}`
(`size.longest_edge` is T in pixels: 2,048 per token; `num_frames` takes a frame count instead of `fps`).

### How a video becomes tokens

| Step | Rule | Depends on |
| --- | --- | --- |
| 1. Frames n | duration x fps, within 4..F (and the video's own frame count), rounded up to an even count | duration, fps, F |
| 2. Pairs | n / 2. The language model sees each pair of frames as one image, after its time as text | n |
| 3. Pixels per frame | min(768 tokens' worth, T x 2,048 / n) | T, n |
| 4. Frame size | the aspect ratio kept, both sides multiples of 32, within step 3; a smaller video is not enlarged | resolution, aspect ratio |
| 5. Tokens | (height / 32) x (width / 32) per pair, times the pairs | steps 1-4 |

Each pair also takes 8 to 11 tokens of text (its time, `<12.5 seconds>`, and the vision start / end). The model
sees time in steps of a pair: 2 / fps seconds, or 2 x duration / F once the frames reach F.

### Three regimes

| Regime | When | Tokens per pair | Tokens of the video | Time step of the pairs |
| --- | --- | --- | --- | --- |
| A: the per-pair cap | n <= 2T / 768 (32 frames by default) | 768 (1152 x 640 for 16:9), or the video's own size | pairs x 768: grows with duration x fps, below T | 2 / fps s |
| B: the token bound | 2T / 768 < n < F | about 2T / n: smaller for longer videos and higher fps | about T | 2 / fps s |
| C: the frame bound | duration x fps >= F | about 2T / F | about T | 2 x duration / F s: coarser for longer videos |

- **Duration**: in A the tokens grow with it; in B the frames get smaller; in C the frames get farther apart.
- **fps**: sets the number of frames only. In B and C the total stays about T, so a higher fps trades frame size
  for finer time; in C it changes nothing.
- **T**: sets where A ends (T / 384 frames) and the frame size in B and C; videos in A do not change.
- **F**: sets where C starts (F / fps seconds) and its time step. Raising F without T gives more, smaller frames.
- **Resolution**: matters only when the video is smaller than step 3 allows (640 x 360 takes at most 220 tokens a
  pair); larger videos, 1080p or 4K, end up the same size, only the aspect ratio counts.
- The totals fall a little short of T because both sides are rounded down to multiples of 32 (10,752 of 12,288).

### Examples (1080p unless noted; frame size in parentheses)

| Video | Default (T 12,288, F 768) | T 131,072, F 2,048 |
| --- | --- | --- |
| 10 s, 2 fps | 10 pairs x 720 (1152 x 640) = 7,200 (A) | the same, 7,200 (A) |
| 60 s, 1 fps | 30 x 390 (832 x 480) = 11,700 (B) | 30 x 720 = 21,600 (A) |
| 60 s, 2 fps | 60 x 190 (608 x 320) = 11,400 (B) | 60 x 720 = 43,200 (A) |
| 60 s, 4 fps | 120 x 91 (416 x 224) = 10,920 (B) | 120 x 720 = 86,400 (A) |
| 10 min, 1 fps | 300 x 32 (256 x 128) = 9,600 (B) | 300 x 405 (864 x 480) = 121,500 (B) |
| 10 min, 2 fps | 384 x 28 (224 x 128) = 10,752; a pair every 1.6 s (C) | 600 x 209 (608 x 352) = 125,400; every 1.0 s (B) |
| 1 hour, 2 fps | 384 x 28 = 10,752; a pair every 9.4 s (C) | 1,024 x 120 (480 x 256) = 122,880; every 3.5 s (C) |
| 640 x 360, 60 s, 2 fps | 60 x 190 = 11,400 (B) | 60 x 220 (640 x 352, its own size) = 13,200 (A) |

For a long video, put it in B or C, where the total reaches T: raise T for detail in each frame, F (and fps) for
finer time.

### Limits and costs

- A long video needs no larger `IMAGE_TOKENS`: its pairs go through the image table a prefill call at a time (the
  frames are decoded once and kept in host memory until the prompt has passed the video).
- The tokens of the videos, their pairs' text included, must fit the context: 1,024 pairs add about 10K tokens of
  text.
- A frame takes at least about 4,300 pixels (about 4 tokens), so with a very high F and a low T (more than about
  0.48 T frames) the total goes above T. The defaults never get there.
- The resized frames are held in host memory while the video is encoded: 3 bytes per pixel, 6 KiB per token (about
  0.8 GiB for 131,072 tokens).
- The vision tower's time grows with the pairs and the prefill's with the tokens, as for a long text prompt; the
  pairs already in the prefix cache are not decoded or encoded again on the next turn.
- How well the model answers on many more frames or tokens than the checkpoint's defaults is the model's, not the
  engine's: compare on your own videos.

## Concurrency

- Up to `MAX_SEQS` requests run at once. Prefill goes to the request with the least prompt left; requests in decode
  advance together in batched steps (with `BATCH_DECODE=0` they take turns every `SCHED_QUANTUM_MS`).
- New requests wait until the KV pool can take them (`ADMIT_KV`). If the KV cache still runs out, the latest request
  (including the one that ran out) is suspended to a checkpoint and goes back to the head of the queue. When requests
  that arrive together share a prefix, the later one waits until the earlier one has passed it.
- Admin API (no authentication; Docker and the Windows package listen on 127.0.0.1 unless `HOST` says otherwise): `GET /admin/concurrency` returns the settings
  and the state (running, waiting, why requests wait, measured tok/s per number of running requests);
  `POST /admin/concurrency` changes `target_seqs` (1 to `MAX_SEQS`; lowering it does not stop running requests),
  `min_seq_tps`, `admit_kv` and `kv_reserve`. Changes survive an engine restart, not a service restart.
  Example: `curl -s -X POST localhost:8000/admin/concurrency -d '{"target_seqs": 4}'`.
- `/metrics` (Prometheus): among others `q27:target_seqs`, `q27:admission_blocked{reason=...}`,
  `q27:admission_waits_total{reason=...}`, `q27:cached_tokens_total`, `q27:reusable_tokens_total`.

## Stats page

`http://localhost:8000/ui` shows the server live in the browser (no authentication, like the admin API):

- GPU utilization, power against the limit, clocks and temperature (NVML), and the aggregate decode and prefill
  tokens per second, over the last 1 to 10 minutes.
- Device memory by owner: weights (by part of the model), the KV pool (pages of running requests, pages only
  prefix-cache checkpoints hold, parked sequence state, free), sequence state, activations, the CUDA context and
  runtime (CUDA graphs, libraries), other programs and the driver, and free memory, plus the pinned host pools. The
  pool sizes come from the engine's memory plan. The bar always shows the whole device from NVML, updated every
  second: without an engine, other programs and free memory; with one, what other programs take or release after it
  started is the change of the memory in use beyond the engine's own allocations (`cudaMemGetInfo`).
- Each running or waiting request: its context (tokens restored from the prefix cache, prefilled, still to run,
  generated, with the message boundaries), current and average prefill and decode tokens per second, tokens per
  speculative step, TTFT, time queued.
- A log of the finished requests (prompt, cached tokens and hit rate, output, TTFT, prefill / decode tok/s, finish
  reason, the start of the last user message) and of engine events (admission waits, preemptions, errors,
  restarts), the last 500 entries.

The page also starts, stops and restarts the engine (a start takes about 3.3 s with the weights in the page cache, about 10 s
reading them from a Windows drive under WSL2: see `QJET_LOAD_THREADS`). The engine process holds all the VRAM; the HTTP server
holds none, so stopping the engine frees the GPU for other work while the service and the page stay up. Requests in
flight fail with 503, and so do new ones until the engine is started again. The prefix cache is lost. The same from
a script: `curl -s -X POST localhost:8000/admin/engine -H 'Content-Type: application/json' -d '{"action": "stop"}'`
(`start`, `stop` or `restart`; `GET /admin/engine` returns the state: `stopped`, `loading`, `ready`, `restarting`
after a crash, `stopping`). The JSON content type is required, so that another web page cannot send the action as a
form.

### Unloading when idle

With `ENGINE_IDLE_UNLOAD_S` above 0 the engine stops after that many seconds without a generation request, so that the
GPU is free for other work, and the next generation request starts it and waits for it instead of getting 503. It is off by
default: the first request after an unload takes the load time longer (see above), and the prefix cache is lost, so
that request and the next ones with its context prefill from the start. Polling `/health`, `/metrics`, `/v1/models` or the stats page does not count as
a request and does not keep the engine loaded.

- `/health` answers 200 with `{"status": "unloaded"}` while unloaded (with `refused`, the reason, after a load that found
  too little VRAM) and `{"status": "loading"}` during such a load: the service can take requests.
  `GET /admin/engine` has `state: "stopped"`, `unloaded: true` and `idle_unload_s`.
- The memory plan is made when the engine loads, from the VRAM free then ([Too little VRAM](#too-little-vram)).
- A request waits at most 5 minutes for the load, then gets 503. Clients with a shorter timeout see their own timeout.
- `ENGINE_AUTOSTART=0` starts the server in this unloaded state: no VRAM in use until the first request.
- A stop from the stats page or `POST /admin/engine` stays until a start from there: requests get 503, as without this
  setting.
- The stats page tells these states apart (`engine unloaded`: the first request loads it; `engine stopped`: requests get
  503 until a start), shows the time left before an unload and why a load was refused, and changes the time under
  **Unload when idle** in the start settings. From a script:
  `curl -s -X POST localhost:8000/admin/engine/idle -H 'Content-Type: application/json' -d '{"idle_unload_s": 600}'`
  (0: off). It applies at once, the time running from then, and lasts until the service restarts.

### Too little VRAM

The engine plans its memory once, when it loads, from the VRAM free at that moment, with other programs counted (NVML; CUDA
alone does not see them, on WSL2 or on Windows), and allocates nothing beyond that budget. NVML catches up with a program's
allocation within about 2 s, so a load in that moment can count too little. If other programs are using the GPU then, what
happens depends on the settings:

| Setting | Effect |
| --- | --- |
| Default | The KV pool takes what is left. If it cannot hold `MAX_TOKENS`, `MAX_TOKENS` is lowered as well (`MAX_TOKENS_FIT=1`) |
| `MIN_KV_TOKENS=N` | The engine does not start if the KV pool would hold fewer than N tokens (for scale: about 610K with nothing else on the GPU, nvfp4) |
| `MAX_TOKENS_FIT=0` | The engine does not start if the KV pool cannot hold `MAX_TOKENS` |

For scale, with the defaults (gdnfp4, nvfp4, `MAX_SEQS=8`), by the memory other programs use: nothing, a KV pool of about 610K
tokens; 6 GiB, about 230K and `MAX_TOKENS` lowered to about 230K; 8 GiB, 120K; from about 9 GiB the engine does not start, unless `MAX_SEQS` is lower.

An engine that does not start allocates no pools. With `ENGINE_IDLE_UNLOAD_S` set, the requests waiting for it get 503 with the
reason (also `refused` in `GET /admin/engine`), and the next request tries again; there are no retries in between. Without it,
the server retries as after a crash, up to every 60 s.

**This covers the load only, by design.** The engine does not watch the GPU afterwards. A program that starts allocating VRAM
while the engine is loaded can push memory to system RAM, its own or the engine's, without an error. Before starting other GPU
work, unload the engine (the stats page, `POST /admin/engine`, or `ENGINE_IDLE_UNLOAD_S`).

`GET /ui/stream` is the page's event stream (server-sent events) and `GET /ui/state` returns one snapshot as JSON.

### Start settings

The page's header shows the running engine's start settings (with the engine stopped, the next start's); clicking
them opens "Start settings". Its first row is the **profile** ([Settings files and profiles](#settings-files-and-profiles)):
choosing another one restarts the engine on it, also on another model (with the engine stopped, it becomes the next
load's). The other rows choose what the next start or restart of the engine uses, in place of these variables:

| Setting | Variable | Values |
| --- | --- | --- |
| `weights` | `WEIGHTS` | `gdnfp4`, `nvidia`, `quasar` (those downloaded), or the model directory the service started with |
| `kv_dtype` | `KV_DTYPE` | `nvfp4`, `fp8k_nvfp4v`, `fp8`, `bf16` |
| `spec` | `SPEC` | `dspine`, `dflash2`, `none` |
| `vision` | `VISION` | `host`, `fp8`, `bf16`, `off` |
| `max_seqs` | `MAX_SEQS` | 1 to 8 |
| `max_tokens` | `MAX_TOKENS` | 2,048 to 262,144 (lowered to what the budget holds, `MAX_TOKENS_FIT`) |
| `vram_budget_gib` | `VRAM_BUDGET_GIB` | `null` (automatic) or 4 GiB up to the automatic budget |
| `act_a4x2` | `Q27_ACT_A4X2` | `off` (empty / `0`, the default), `decode` (`2`), `all` (`1`): the quality mode, speed for accuracy ([`Q27_ACT_A4X2`](#development-switches)). The variable takes the names or the numbers |

Under every choice the page shows the longest context of one request and the KV pool all requests share if only that
setting changed, and for the settings as chosen the device pools against the budget. These come from the engine's own
memory planner (`q27_plan`: the pools of an engine start, nothing allocated or loaded, about 10 to 80 ms each), so
they are the numbers the startup log then prints. The free device memory they assume is the running engine's (before
its pools; a restart sees the same), or with the engine stopped the free memory NVML reports now less an engine's
CUDA context (about 1.2 GiB on WSL2, measured at each start).

The settings stay for later starts and restarts (also after a crash) until the service restarts, which starts from
the settings file and the variables again. To keep them, **Keep in the settings file** writes the changes into the
profile in the file (`[profiles.NAME]`, extending the shipped profile of that name; without a profile, a new profile
`custom` of the model's shipped one), chooses that profile in the file, and keeps a changed unload when idle
(`idle_unload_s`); the page lists the lines first, and says when a variable of the environment would win over one.
The same from a script: `GET /admin/engine` has `profile`, `profiles`, `file` and `keep` (what keeping would write),
and `POST /admin/config` with `{"action": "keep"}` writes it. The variables that would keep the changes instead are
still in `keep_env`. Changes of `/admin/concurrency` stay too (`target_seqs` only while `max_seqs` is the same).
The same from a script:

- `GET /admin/engine`: the state, `profile`, `running` (the running engine's settings), `settings` (the next start's),
  `at_start` (those the service started with), `keep_env`,
  `weights` (null for each weight variant that can be loaded, else why not) and `device` (the free and total memory the
  plans assume).
- `POST /admin/engine/plan` with `{"settings": {...}}` (changes to the next start's settings): `plan` (`max_tokens`,
  `kv_tokens`, `budget`, `device` and `pools` in bytes, `fits`, or `error`), `variants` (the plans with each
  setting's other values), `weights` and `at_start`. `frontend/plan.py` answers the same without a server.
- `POST /admin/engine` with `{"action": "start" | "restart", "profile": "NAME"}`: switches to the profile (shipped, or
  of the settings file, read again) and starts the engine on it; requests in flight fail with 503, and so does a
  request prepared for the previous model. HTTP 400 when the profile cannot be served (unknown, its weights not
  downloaded), and the running engine stays. `"action": "save"` with a profile only makes it the next load's, while
  the engine is stopped. The switch lasts until the server restarts; `profile` in the file keeps it.
- `POST /admin/engine` with `{"action": "start" | "restart", "settings": {...}}`: starts with those changes, if they
  fit (HTTP 400 otherwise; 409 for `start` while the engine runs). With `"action": "save"` (the page's **Save for the
  next load**) they only stay for the next load, while the engine is stopped or unloaded (409 otherwise): it does not
  load, and whether they fit is decided when it does. Example:
  `curl -s -X POST localhost:8000/admin/engine -H 'Content-Type: application/json' -d '{"action": "restart", "settings": {"kv_dtype": "fp8", "max_seqs": 4}}'`.

## Chat page

`http://localhost:8000/chat` is a simple chat page, to try the model in a browser without installing a client (like
llama.cpp's `llama-server`). It is one file with no external resources, served by the server itself, and calls
`/v1/chat/completions` from the same origin, so it needs no CORS or `TRUSTED_ORIGINS`.

- Streaming, the reasoning folded away (open while the model thinks), Markdown with tables and code blocks (with a
  copy button), and each reply's tokens, decode rate, prompt and cached tokens and accepted drafts (from `timings`).
- Images and videos: the attach button, paste or drop. They are sent as data URLs.
- Thinking: off (`chat_template_kwargs.enable_thinking: false`) or the reasoning effort, `low`, `medium` or `xhigh`
  (the default; `chat_template_kwargs.reasoning_effort`). It is one setting for all chats and can change within a
  conversation, from the next reply. The chat template puts the effort's instruction at the head of the prompt (none
  for `medium` and off, which therefore share a head), so a change to another head reads the conversation again
  unless the prefix cache still holds it from an earlier use of that setting.
- A system prompt, temperature, top-p and max tokens (empty: the server's defaults).
- The earlier replies' reasoning is sent back (`reasoning_content`), as the chat template expects, so it stays in the
  model's context and counts toward it.
- Stop (closing the stream cancels the request), regenerate the last reply, edit a message (the conversation is cut
  there).
- Conversations are kept in the browser's `localStorage`, on that browser only. Videos are not kept, and when the
  storage is full the images of the oldest conversations are dropped first; the text stays.
- The browser's tabs share the conversations: a save or a delete shows in the others. When two tabs change the same
  conversation at the same time, the one that finishes later is kept as a copy ("(copy)" after the title).

It is meant for trying the server and light use. For more (accounts, several models, documents, tools, conversations
on the server), use a full client such as Open WebUI with `http://<address>:8000/v1` as an OpenAI connection.

## Prefix cache

The server takes checkpoints at message boundaries and at the end of each generation; the next request resumes from
the deepest match. The log line `[api] prompt N tokens, cached C of R reusable` and the `q27:cached_tokens_total` /
`q27:reusable_tokens_total` metrics show how well it hits. Clients must send the previous turns' reasoning back, since
the chat template renders it.

## Other checkpoints

`WEIGHTS=ORG/NAME[@REVISION]` serves another NVFP4 checkpoint of Qwen3.8-27B from the Hugging Face cache. The engine
takes the layouts it already reads: the modelopt one of NVIDIA's checkpoint (projections in FP8 or NVFP4) and the
compressed-tensors one of QUASAR, with NVFP4 activations (W4A4) and the model's dimensions. A BF16 `lm_head` (kept by
QUASAR and its fine-tunes) is quantized to NVFP4 at load, with the block scales chosen for the smallest error (on
QUASAR: KL to the BF16 model 0.0469, against 0.0462 with NVIDIA's NVFP4 `lm_head`). An NVFP4 `lm_head`, either kind,
takes its activations in two terms (`Q27_LM_HEAD_A4X2`). The compressed-tensors
"mixed-precision" layout of unsloth's and Red Hat's checkpoints loads as well: FP8 weights with per-output-channel
scales (the GDN and attention projections, the last eight MLPs, unsloth's `lm_head`) run as they are, with the
activations quantized per token at run time as the checkpoint specifies (`gemm_fp8_scaled`, `skinny_fp8_scaled`);
an FP8 `lm_head` gives the logits itself, and the DFlash2 draft reads an NVFP4 copy of it made at load (with the
draft vocabulary, only to build its own head: the copy then lives in the KV pool during the load and takes no VRAM
afterwards). Weight-only checkpoints
(NVFP4A16), other engines' formats and checkpoints that mix in other types are refused with the tensor at
fault (GGUF files: [below](#gguf-files)). `scripts/download_weights.py` runs the engine's checks on the safetensors headers before it downloads anything
(it needs the engine library, `QJET_LIB`).

The stats page lists the downloaded checkpoints of the model under the start settings. The server keeps the tokenizer
of the weights it started with, so it starts an engine only on weights whose tokenizer has the same ids (vocabulary,
merges, added tokens); for a checkpoint with another one, start the server with `WEIGHTS` set to it. A
`tokenizer.json` that another transformers version rewrote (e.g. Huihui's abliterated checkpoint: another
pre-tokenizer pattern) counts as the same, and the server keeps its own. Prompts are rendered with the chat template
of the weights the engine runs (e.g. unsloth's, which merges several system messages and takes conversations without
a user message), switched with the engine. The DFlash2 draft was trained on the original
model: it stays correct on a fine-tune (the target model checks every token), but accepts fewer tokens the further
the fine-tune drifts.

## GGUF files

`WEIGHTS` takes a GGUF of Qwen3.8-27B (llama.cpp's `qwen35` export, a fine-tune's too) the way llama.cpp's `-hf`
names it:

| `WEIGHTS` | File |
| --- | --- |
| `ORG/NAME:QUANT` | the file of that quantization in the repository's main branch: its name ends with the tag (case-insensitive), e.g. `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` -> `Qwen3.8-27B-UD-Q4_K_XL.gguf` |
| `ORG/NAME@REVISION:QUANT` | the same at a commit, branch or tag |
| `ORG/NAME` | for a repository of GGUF files: `Q4_K_M`, as llama.cpp, or the repository's only model file |
| a path ending in `.gguf` | that file |

`scripts/download_weights.py --weights ORG/NAME:QUANT` downloads the one file and the repository's mmproj GGUF (the
vision tower, `mmproj-BF16.gguf`; not with `VISION=off`); nothing else is needed. The server makes `tokenizer.json`,
the chat template and the end-of-turn tokens from the GGUF's header (once per file, under
`$HF_HOME/qjet/gguf/`), and the engine reads the vision tower from the mmproj GGUF next to the model file
(`QJET_MMPROJ` names another). Before it downloads, the script reads the file's header (a few MB) and refuses a GGUF
the server would not run:

- another model than Qwen3.8-27B's text model (architecture, width, layers);
- block types the engine does not run. It runs Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS,
  IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS (and F32 for the norms and the GDN's small tensors), but no F16 or
  BF16 matrices. Of unsloth's files every one qualifies except `UD-Q8_K_XL` (BF16 attention projections and
  `lm_head`);
- another vocabulary than Qwen's (the byte-level BPE with Qwen's pre-tokenizer, its 248,044 normal tokens and the
  ids of the end-of-turn, vision and reasoning marks), or no chat template (`tokenizer.chat_template`);
- a file split in parts (`-00001-of-0000N`; `llama-gguf-split --merge` makes one file).

The server checks the same when it starts. Prompts are rendered with the GGUF's chat template
(`tokenizer.chat_template`) and its special tokens, as llama.cpp does. unsloth's differs from the original's: it
merges several system and developer messages, takes `reasoning_effort: high` as `xhigh`, and refuses tool-call
arguments given as a JSON string (the server always passes them parsed). The engine runs the text model only
(`blk.64`, llama.cpp's MTP layer, is not read). The vision tower needs the `mmproj-BF16` file (its matrices are BF16,
bit for bit the original model's; an `F16` or `F32` mmproj is refused).

Smaller files cost quality: golden KL to the BF16 original (13 prompts, 35,328 positions, KV bf16) is 0.0076 for
`UD-Q4_K_XL`, 0.0103 for `UD-Q4_K_M` and 0.090 for `UD-IQ3_XXS` (top-1 agreement 96.0 / 95.2 / 85.6%), within 0.001 of
llama.cpp's on the same files.

The weights take about the VRAM of their file (17.7 GB for `UD-Q4_K_XL`, 21.0 GB for `UD-Q5_K_XL`, 29.0 GB for
`Q8_0`), so the larger ones leave less for the KV pool (the engine lowers `MAX_TOKENS` to what fits, `MAX_TOKENS_FIT`), and
the largest may not fit with a draft model and the vision tower on a 32 GB card. `UD-Q4_K_XL`, `UD-Q4_K_M` and
`UD-IQ3_XXS` have been measured (quality and speed: [benchmarks.md](benchmarks.md#gguf-weights)); the other block
types run the same kernels.

Before v0.10.0 a GGUF of Qwen3.8-27B took its tokenizer, configuration and vision tower from the gdnfp4 checkpoint,
which the download fetched with it. Now everything comes from the GGUF and its `mmproj-BF16.gguf`: after the update,
run the download of the GGUF once more to add the mmproj file (0.9 GB; the Windows package does it at its next
start). gdnfp4 is then not needed for the GGUF.

## Qwen4-35B-A3B

Qwen4-35B-A3B is served from a GGUF, named in `WEIGHTS` as llama.cpp names one, with its own engine
library (`libqwen4.so`, `qwen4.dll`): the model is the one of the GGUF's header. The measured and tested one is
unsloth's `UD-Q4_K_XL` (24.7 GB on the GPU plus the 11.5 GB n-gram table in pinned host memory):

```bash
scripts/download-weights.sh --weights unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL   # into ./hf
WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL docker compose up -d serve
```

The download takes the two files of the quantization (the second holds the n-gram table), the repository's
`mmproj-BF16.gguf` (the vision tower; not with `VISION=off`), RadixArk's DFlash 2 drafter (0.8 GB; not with
`SPEC=none`) and, with `QWEN4_SPEC=mtp:D`, llama.cpp's MTP GGUF of the repository (2 GB): 37.9 GB by default. Before
that it checks the headers: the engine reads unsloth's `UD-IQ1_S` to `UD-Q4_K_XL` (the token embedding and the
n-gram table in IQ4_NL), not `UD-Q5_*` and above, and nothing else is needed. The tokenizer is made from the GGUF's
vocabulary (the same ids as Qwen3.8-27B's), with the GGUF's chat template (the compatible Jinja template of Qwen4's
chat protocol), into `$HF_HOME/qjet/gguf/`. A path to the first `.gguf` file works too, with the second next to it.
The server serves one model at a time: a profile switch (`POST /admin/engine` with `profile`) changes it with an
engine restart. Compared with
Qwen3.8-27B:

| | Qwen4-35B-A3B |
| --- | --- |
| Requests | Up to `MAX_SEQS` at once (default 4 for Qwen4, 1–8); prompts take turns on the GPU (a prefill chunk each, as with Qwen3.8-27B); requests in decode advance together in one batched speculative step (`BATCH_DECODE=1`, the default: each request's tokens and logprobs are the same as alone). The experts each request routes to differ, so the MoE reads grow with the requests: a step of 4 takes 14.2 ms against 6.3 ms for one (DFlash 2), about 1.8x the aggregate of requests taking turns (MTP D = 3: 11.8 against 5.4 ms, 1.8x), and a step of 8 takes 25.3 ms (MTP 19.5 ms). Each request beyond the first has an 88 MiB parking area for its recurrent state (with the vision tower on 32 GB and the defaults, `MAX_SEQS=8` fits a context of 243,712 tokens); the KV cache is paged (64 tokens a page) and shared by all requests |
| Prefix cache | As Qwen3.8-27B's (`STATE_HOST_CACHE`, `CHECKPOINT_INTERVAL`): checkpoints inside a prompt and after each request, their KV pages shared by reference. A checkpoint is 88 MiB of host memory, so the default 4 GiB holds 46 |
| Context | `MAX_TOKENS`, lowered to what the free VRAM holds (`MAX_TOKENS_FIT=1`), shared by the requests running at once. On a 32 GB card with `VISION=host` and the defaults (FP8 KV, FP8 indexer keys, DFlash 2 alone) the full 262,144 tokens with `MAX_SEQS=4` and 243,712 with `MAX_SEQS=8`; with f16 KV 148,480. The KV cache is `KV_DTYPE` (default `fp8`; see `KV_DTYPE` in [Serving](#serving)); per token and attention layer it holds K and V (2 KV heads of 256) and the sparse attention's indexer keys (`QWEN4_IDX_DTYPE`: 192 bytes as FP8, 640 as FP32), 1,216 bytes with FP8 KV. MTP adds a layer: with `QWEN4_SPEC=mtp:D` 235,520 tokens |
| Speculative decoding | The drafter `QWEN4_SPEC` names is loaded alone (default `dflash:7`, DFlash 2; `mtp:2` suits prose, and makes the download take the MTP GGUF), none with `SPEC=none`. The other drafter's VRAM goes to the KV: with both loaded (FP32 indexer keys) the context was 126,976 tokens, with DFlash 2 alone 199,680 |
| Sampling | Greedy or sampled (lossless with the drafts; a seed gives the same tokens with or without drafts and in any batch), top-k / top-p / min-p, presence / frequency penalties, `logit_bias`, `min_tokens`, `ignore_eos`, logprobs, stop strings, `tool_choice` |
| Structured output | `response_format`, `structured_outputs`, the Responses / Anthropic formats (the grammar masks every verify row, as with Qwen3.8-27B) |
| `reasoning_effort` | `xhigh`, `high` (the default), `low`, `off` / `none` (no reasoning); `medium` is `high` |
| Images and videos | The vision tower of unsloth's `mmproj-BF16.gguf` (`VISION`, `IMAGE_MAX_PIXELS`, `IMAGE_TOKENS` as with Qwen3.8-27B; its workspace, 0.4 GiB for 4 MP images, is not shared with the prefill's buffers) |

Tests that need the weights: `scripts/qwen4_test.py` checks the engine (speculative steps against plain decoding,
logprobs, penalties, logit bias, stops, grammar masks, parked sequences, checkpoints and batched steps, each against
the same sequence run another way); against a running server, `scripts/api_test.py`, `scripts/vision_api_test.py`
and `scripts/concurrency_api_test.py` (second turns after other requests, images and text at once).

## Windows package

The package is portable: what it writes stays in its folder (the one with `qjet-tray.exe`), so it needs a folder
you can write to, not Program Files. The exception is the start at logon, a value in the registry, only if you tick it.

| Path in the folder | What |
| --- | --- |
| `qjet.toml` | Your settings (below); the package does not ship one, so an update does not touch it |
| `huggingface\` | The weights, 23 GB (`server.hf_home`; Qwen4-35B-A3B 37.9 GB) |
| `logs\` | The tray app's `server.log`, and one older file, `server.1.log`: a new one at each start of the server and beyond 16 MiB |
| `python\`, `app\` (with `q27.dll`, `qwen4.dll` and `package.toml`), `qjet-tray.exe`, `start.cmd`, `qjet.example.toml`, `LICENSE` | The package; an update replaces them |

### Settings

The settings are those of [Settings files and profiles](#settings-files-and-profiles), in `qjet.toml` next to the
program: copy `qjet.example.toml` to `qjet.toml`, or use the tray app's settings window. Both the tray app and
`start.cmd` read it when the server starts; the log says which settings the environment overrides. The stats page does
not write the file: what you change there lasts until the server restarts, and the page writes it into the file with
**Keep in the settings file**. The tray app's settings window writes it when you click **Apply**, only what you chose
or typed there (also a value equal to the default, which then stays when a later version changes the default): the
server's settings under `[server]`, the others into the chosen profile (a shipped one gets a table of yours that
`extends` it). Comments and other lines stay.

Under `qjet.toml` are the package's defaults, `app\package.toml`: the profile `qwen3.8-27b`, `server.host`
`127.0.0.1`, `server.hf_home` `huggingface`, and for the tray app (`QJET_LAUNCHER=tray`, which it sets)
`engine_autostart = false` and `idle_unload_s = 1800`.

A `settings.ini` of an older package becomes `qjet.toml` at the first start of this one (`frontend/config.py migrate`):
its variables go to `[server]` and to a profile `custom` that extends the shipped profile of its model. `settings.ini`
is then no longer read.

`server.hf_home` is the exception to the order: a `HF_HOME` of the environment is not used, so that a variable of the
whole PC does not move the weights out of the folder. To share an existing cache, write it in `qjet.toml` in full, for
example the one earlier versions downloaded to:

```toml
profile = "qwen4-35b"

[server]
hf_home = 'C:\Users\me\.cache\huggingface'
port = 8001
```

Windows limits most paths to 260 characters and the weights' are about 140 below the folder: keep the folder's path under
about 110, or `server.hf_home` elsewhere.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPEN_UI` | 1 | `start.cmd`: 1 opens the web UI in the browser at the start, 0 does not (`server.open_ui`) |
| `HF_TOKEN` | (none) | Sent with the downloads if set (needed for gated repositories; otherwise it only raises the rate limit) |
| `QJET_LAUNCHER` | `start` (`start.cmd`), `tray` (the tray app) | Which table `[launcher.NAME]` of `app\package.toml` adds its defaults |

### Tray app

`qjet-tray.exe` does the same as `start.cmd` without a console: it runs `scripts/download_weights.py`, then the
server, in a job object, so that the server and the engine end with the app, even if the app is killed. A second start
of the app does nothing. If another server answers on the port, the app reports it and does not start one.

Its defaults differ from `start.cmd`: `engine_autostart = false` and `idle_unload_s = 1800`, so the service is up from the
start but holds VRAM only between the first request and 30 minutes after the last one ([Unloading when idle](#unloading-when-idle)).

The output goes to the log (the menu's **Show log**, which also works when the server did not start). **Start at
logon** is the value `qjet` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`; the app corrects its
path if the folder moved.

### Settings window

**Settings** in the tray menu edits `qjet.toml`, without a browser (through `app\frontend\config.py`):

| Group | Settings | Apply |
| --- | --- | --- |
| Server | `HOST`, `PORT`, `HF_HOME` | Restarts the server, which downloads the weights if the new `HF_HOME` does not have them |
| Engine | **Profile** | Switches the engine to it if it is loaded (also to another model), else the next load uses it; restarts the server if its weights are not downloaded. Choosing one shows its settings, which the rows below then change |
| Engine | `WEIGHTS`, `KV_DTYPE`, `SPEC`, `VISION`, `MAX_SEQS`, `MAX_TOKENS`, `VRAM_BUDGET_GIB`, `Q27_ACT_A4X2` (Quality mode) | Reloads the engine if it is loaded (weights of another model or tokenizer: restarts the server); otherwise the next load uses them |
| When it holds the VRAM | `ENGINE_IDLE_UNLOAD_S` | Applies at once |
| When it holds the VRAM | `ENGINE_AUTOSTART`, `MIN_KV_TOKENS` | Restarts the server |

- The window says what **Apply** will do before you click it, and asks first if that fails requests in flight or empties
  the prefix cache. The values are saved even if the server then refuses them (for example, too little VRAM free now).
- Each engine choice shows the longest context and the KV pool it would leave, from the same planner as the stats page;
  the line below the choices sums up the settings as chosen. Without a server for that folder, `frontend/plan.py` gives
  the same answer (no GPU, nothing allocated).
- **Browse...** chooses the **Weights folder** in Explorer's dialog: the folder with `hub\` in it (choosing `hub\` itself
  counts as the folder above). **Weights** lists the checkpoints of the model there, also those of other repositories
  ([Other checkpoints](#other-checkpoints)), and follows the folder at once, before you apply it, with the estimates of
  that folder's weights. If the chosen weights or the draft are not there, the window says so (the draft's absence
  also means no estimate until `SPEC` is `none`) and asks first, as the server would download them.
- To share one cache with WSL, set `HF_HOME` to it on the Windows drive. `huggingface_hub` or `hf download` under WSL with
  a 9p mount of the drive leaves links (LX symlinks) that Windows programs cannot read; the window names those
  checkpoints, and **Fix the links** replaces the links of this model's checkpoints with hard links to the same files
  (`python\python.exe app\scripts\download_weights.py --fix-links`, with `HF_HOME` set). Both systems then read them as
  plain files, and nothing is copied or downloaded. It needs the links' files on an NTFS volume. A virtiofs mount
  (`virtiofs=true` in `.wslconfig`) and `scripts/download_weights.py` leave nothing to fix.
- All of them can be changed with the server stopped or failed, to repair a wrong port or folder.
- If the stats page changed something that `qjet.toml` does not have, the window lists it, and **Use these** copies it
  into the window.
- Any other setting: **Open qjet.toml** (made from `qjet.example.toml` if there is none). The window reads the file
  when it opens.

### Updating

From v0.3.1, run `update.cmd` in the package's folder. It downloads the latest release's zip (an interrupted download
resumes when run again), checks its SHA-256 (the `update.cmd` of v0.6.2 and later stops when it cannot get the
SHA-256, instead of installing an unchecked zip), quits the tray app of this folder, replaces `python\`, `app\` and the
files next to them, and starts the tray app again if it was running. `qjet.toml`, the weights and the log stay. If a
step fails, the old version is put back. A server started with `start.cmd` has to be closed by hand.

| Command | |
| --- | --- |
| `update.cmd` | The latest release (nothing to do when `app\VERSION` already has its version) |
| `update.cmd -Check` | Only show the installed version and the latest release's |
| `update.cmd -Tag v0.3.1` | That release, also an older one |
| `update.cmd -Force` | Install again when the version is the same |
| `update.cmd -Zip <file>` | A zip already downloaded (not checked against a SHA-256) |

By hand (and from v0.3.0, which has no `update.cmd`): quit the tray app, delete `python\` and `app\` (files of the old
version must not stay among the new ones), and unzip the new package over the folder (the zip's name has the version,
the folder in it does not).

From v0.10.0 the package is named QJet: the zip is `qjet-<version>-windows-x64.zip`, the folder in it `qjet-windows-x64`
and the tray app `qjet-tray.exe` (before, `qwen3-27b-5090-...` and `qwen3-27b-tray.exe`). `update.cmd` of v0.3.1 and
later updates to it like to any release; the folder keeps its name, the old `qwen3-27b-tray.exe` is moved away with the
replaced files, and the tray app moves a ticked **Start at logon** to its new name at its first start. By hand, unzip
the new folder over the old one's contents (the folder in the zip has the new name), or move `settings.ini` (or `qjet.toml`),
`huggingface\` and `logs\` into the new folder, so the weights are not downloaded again; then delete `qwen3-27b-tray.exe`
and start `qjet-tray.exe`.

## Development switches

All default to the faster setting. Except those marked static, they can be switched within one process with
`Engine.configure()` (`bench_spec.py --ab`).

| Variable | Meaning |
| --- | --- |
| `Q27_PROFILE=1` | GPU time per operation, also inside CUDA graphs (`Engine.profile_dump()`) |
| `Q27_GGUF=/path/model.gguf` | Experimental (static; `WEIGHTS` of a GGUF does not need it): take the text model's weights from a GGUF file of Qwen3.8-27B (llama.cpp's `qwen35` export, e.g. unsloth's `UD-Q4_K_XL`; block types Q4_0, Q4_1, Q8_0, Q2_K to Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) instead of the model directory, whose `config.json`, `generation_config.json` and vision tower are still used. The GEMMs run on the blocks as they are, with q8_1 activations as llama.cpp's. With a draft model, an NVFP4 copy of the GGUF's `lm_head` is made at load for it (with the draft vocabulary, in load-time scratch only) |
| `QJET_MMPROJ=/path/mmproj.gguf` | A GGUF of either model: the mmproj GGUF of the vision tower (images and videos; `VISION`), BF16. Default: the first `mmproj*.gguf` by name next to the model GGUF or in its parent directory (unsloth's `mmproj-BF16.gguf` at the repository's root) |
| `QWEN4_PLE_TABLE=/path/table.gguf` | (`libqwen4.so`, Qwen4-35B-A3B from a GGUF): the GGUF file of the n-gram embedding table (`per_layer_token_embd`, IQ4_NL), kept in pinned host memory. Default: the second file of the split model next to the first (`*-00002-of-00002.gguf`) |
| `QWEN4_PLE_IO=ssd` | `libqwen4.so`: where the n-gram table's rows come from. `ram`: the whole table (11.5 GB) in pinned host memory, read by the GPU over PCIe. `ssd` (default: host RAM is better spent on `QWEN4_EXPERTS_RAM_GIB`): the table stays in its file and the 16 rows a token needs are read on demand (around the OS's file cache: Linux `O_DIRECT` with kernel AIO; Windows `FILE_FLAG_NO_BUFFERING` with IoRing for a step's rows, overlapped reads on a completion port where IoRing is missing, and threads for a prompt's rows read ahead), for hosts with less RAM: the process then needs about 0.7 GB of host RAM instead of 12 GB. A GPU kernel hands each forward's row ids to a host thread through mapped memory and waits for the rows (no host callback), behind the embedding and the first layer. The outputs are identical to `ram`. RTX 5090 at 400 W: Windows native with the table on an NVMe drive, decode 2–3% slower (16 rows take about 0.11 ms), the first prefill of a 16K prompt 11% slower (13,300 against 14,900 tokens/s; rows of the next chunks are read ahead), a repeated one 5%; under WSL2 with the table on the Linux file system (a virtual disk, 16 rows 0.3–0.4 ms), decode 5–9% and the first prefill 19% slower. From a Windows drive under WSL2 (`/mnt/d`, virtiofs) random reads are about a quarter as fast, so keep the table on the Linux file system for long prompts. A failed read of the file ends the engine process (the server restarts it) |
| `QWEN4_EXPERTS_RAM_GIB=0` | `libqwen4.so`: GiB of routed experts kept in pinned host memory instead of VRAM (0: none), which leaves that much more VRAM for the KV cache (`MAX_TOKENS_FIT`). The least used experts go first, by a routing calibration built into the library (decode of chat, code, structured output and prose, English and Japanese); the MoE kernels read an expert in host memory over PCIe themselves (the same kernels and arithmetic: the outputs are identical to keeping every expert in VRAM). The experts total 19.9 GiB (1.8–2.1 MiB each). RTX 5090 at 400 W, WSL2, static placement: with 2 GiB decode 2% and DFlash 2 steps 3–11% slower; with 4 GiB decode 2–5%, DFlash 2 12–33% and four requests 34% slower, prefill 3%; with 8 GiB decode 12–20%, DFlash 2 54–78% and prefill 24% slower (a speculative verify reads 24–106 experts per layer, so it reaches the ones in RAM more often). Needs `QJET_RAM_RESERVE_GIB` of RAM left |
| `QWEN4_EXPERTS_ADAPT=1` | `libqwen4.so` with `QWEN4_EXPERTS_RAM_GIB`: move experts between VRAM and host memory as the routing changes: decode and verify assignments are counted on the GPU, and periodically the most used experts in RAM of a layer swap places with its least used ones in VRAM (decayed counts), between steps (the outputs stay identical). A request's own speculative steps swap up to 32 experts every step (their few experts a layer follow the text, so a larger budget pays); plain decode and batched steps of several requests up to 16 every 2 steps (the requests' union is wide: more swaps only churn). `0`: the static placement only; `every:swaps` sets both, `every:swaps:every:swaps` the single request's then the others' (default `1:32:2:16`). RTX 5090 at 400 W, WSL2, DFlash 2 steps of one request vs all in VRAM: with 4 GiB in RAM 7–13% slower (static placement 12–33%), with 8 GiB 12–37% (static 54–78%); four requests batched: 29% and 72% (static 34%, 79%). After the topic changes, a request's speed drops below the static placement's for the first ~100 tokens and catches up within ~300–500 |
| `QWEN4_EXPERTS_STAGE` | `libqwen4.so` with `QWEN4_EXPERTS_RAM_GIB`: a forward of at least this many tokens (a prefill chunk) copies each layer's experts in host memory into one of two VRAM buffers (the size of the largest layer's share) on a copy stream while the layer before runs, instead of reading them over PCIe inside the GEMMs (the same kernels: identical outputs). `0`: never. Unset: 8 tokens per MiB of the average layer's share (1638 tokens with 8 GiB in RAM, 819 with 4), where the copy starts to hide behind the GEMMs; shorter forwards would copy experts they do not use. RTX 5090 at 400 W, WSL2, 4096-token chunks: 16K prefill with 8 GiB in RAM 12.4K → 16.0K tokens/s (all in VRAM: 16.5K), with 4 GiB 16.0K → 16.2K |
| `QWEN4_EXPERTS_LEND=0` | `libqwen4.so`: GiB of VRAM experts the KV pool may borrow (0: none). The pool starts at what the free VRAM holds (`MAX_TOKENS` at most) and, when it runs out of pages, grows past it: prefix-cache checkpoints go to host RAM first (`QJET_KV_RAM_GIB`), then the pool grows into free VRAM, then checkpoints are dropped, then the prefill staging buffers of `QWEN4_EXPERTS_STAGE` are lent (prefill then reads the experts in RAM over PCIe), and only then the least used experts move (64 MiB at a time) to pinned host memory and lend their VRAM: experts are lent for the running and parked requests, not to keep the prefix cache. At a reset, pages only checkpoints hold move down into free ones, the free pages at the top are unmapped, the most used experts in RAM come back, and then the staging buffers. `MAX_TOKENS` may then be more than fits at the start. Outputs stay identical (the same kernels read the experts and the KV wherever they are). Without `QWEN4_EXPERTS_RAM_GIB` the experts keep their own layout (each layer's experts renumbered by how often the calibration uses them, so the least used are at the ends of the tensors): a layer reads them directly, as without lending, while none of its experts is lent, so lending costs no speed until it is used (RTX 5090, WSL2: the same decode speed as without it) and no VRAM; lending unmaps 2 MiB pages of the least used experts, and the layers they belong to then read their experts through pointer tables, and `QWEN4_EXPERTS_ADAPT` swaps the hot ones back in matrix by matrix; a layer with nothing lent any more puts its experts back in place and reads them directly again. The load takes about 3 s more. With `QWEN4_EXPERTS_RAM_GIB` the VRAM experts are packed in 64 MiB chunks instead (the least used together; about 270 MiB unused at the chunks' ends) and every layer reads pointer tables already. The speed with some lent is about that of as many GiB in RAM (RTX 5090: 0.5 GiB lent 938 / 1119 tokens/s for DFlash 2 one / four sequences vs 1 GiB in RAM 943 / 1121; 3.5 GiB lent 765 / 826 vs 4 GiB in RAM 834 / 794). Needs CUDA virtual memory management (`QJET_KV_VMM` not `0`; WSL2 and Windows). `cache_stats` / the stats count the pages the pool can still grow by as free; the stats page shows the KV pool as mapped now, what it may still grow by, and the experts lent |
| `QWEN4_KV_RAM_GIB=0` | `libqwen4.so`: GiB of pinned host memory the QSA KV pool may go on into once the VRAM (and `QWEN4_EXPERTS_LEND`) is used up, so `MAX_TOKENS` can be more than the VRAM holds (Qwen4-35B-A3B's native context is 1,048,576 tokens; with FP8 KV about 12 to 15 KB a token in RAM, by the indexer key type). The pool takes these pages last, 1024 pages (65,536 tokens) at a time, and gives them back at a reset when they are free. A host page keeps its K, V and raw indexer keys in RAM, mapped at the same kind of address as the VRAM pages (CUDA virtual memory with host-located memory), so the kernels and the page tables do not change and outputs stay identical; its pooled indexer keys, which the selection reads for every group on every token, stay in VRAM (about 0.7 KB a token, taken at load for the whole range). Decoding reads the 512 selected groups of each layer over PCIe directly (RTX 5090, WSL2: 146K tokens with 111K of them in RAM decode at 162 tokens/s against 173 with all in VRAM). Prefill (forwards of more than 16 rows) copies the sequence's host pages of each attention layer into a VRAM staging range (one layer's K and V for as many pages as one sequence may have in RAM, taken at load: about 1 GiB for 1M tokens with FP8 KV) and reads them there; the pages written before the forward are copied while the layers before the attention layer run (prefill 10.3 s against 10.1 s at 146K; 1,002,390 tokens in 127 s, all 8 needles found, decoding at 107 tokens/s without speculation). `QWEN4_KV_STAGE_MIB` makes the range smaller: a prefill layer then stages the pages its rows select most and reads the others over PCIe, which is much slower (146K: 64 MiB 67 s, 16 MiB 170 s). Needs CUDA virtual memory management (`QJET_KV_VMM` not `0`). Read at startup |
| `QWEN4_KV_STAGE_MIB` | `libqwen4.so`, with `QWEN4_KV_RAM_GIB`: MiB of VRAM for the prefill staging range (unset: as many pages as `MAX_TOKENS` may put in host RAM; see `QWEN4_KV_RAM_GIB`). Read at startup |
| `QWEN4_ROUTE_STATS=/path/file.jsonl` | `libqwen4.so`: count the routing of every MoE layer (assignments per expert, decode and verify apart from prefill, and the distinct experts a forward reads per number of rows); a JSON line is appended at every `reset()` and at exit. For calibrating the experts' placement (`QWEN4_EXPERTS_RAM_GIB`) |
| `QWEN4_PLE_CACHE_ROWS=1048576` | `libqwen4.so` with `QWEN4_PLE_IO=ssd`: slots of the row cache (direct-mapped by row id, 76 bytes a slot, rounded down to a power of 2; 0: none). It keeps rows that recur (a repeated bigram or trigram) and the rows read ahead for a prompt's next chunks |
| `Q27_NO_GRAPH=1` / `QJET_NO_PDL=1` / `Q27_NO_SKINNY=1` | Disable CUDA graphs / programmatic dependent launch / the skinny GEMMs |
| `QWEN4_NO_GRAPH=1` | `libqwen4.so`: run single-token steps, speculative verify blocks, their commits and the drafts without CUDA graphs |
| `QWEN4_ADAPTIVE_D=1` | `libqwen4.so`: batched DFlash 2 steps of four or more requests draft fewer tokens per request: at most 4 with four requests, 3 with five or more (up to three requests draft as alone; the drafter's depth, `QWEN4_SPEC`, caps these). Verifying 7 drafts per request then mostly spends the MoE and the lm_head on positions that are rarely accepted. `0`: every request drafts as alone. The outputs are the same either way, greedy and sampled (the sampled draws are keyed by the seed and the position). The depths are the fastest of a sweep (RTX 5090 at 400 W, WSL2, in-process DFlash 2 steps of chat, code, prose and structured output, FP8 KV): 8 requests 1,150 → 1,403 tokens/s greedy (depth 7 → 3), 4 requests 1,216 → 1,247 (7 → 4), sampled 1,099 → 1,303; two requests at depth 4 would be 11% slower than at 7 |
| `QWEN4_MOE_GRP_MIN=16` | `libqwen4.so`: a decode or verify forward of at least this many rows runs the routed experts as grouped small tiles (up to 4 rows of one expert per CTA: each weight chunk decoded once for the tile, gate / up / SiLU / quantization fused) instead of one CTA per assignment. The same arithmetic per row: outputs identical |
| `QWEN4_SH_GRP_MIN=8` | `libqwen4.so`: from this many rows the shared expert runs through the same grouped small tiles (tiles of 4 rows); `0`: never. Outputs identical |
| `QWEN4_DF_TRIM=1` | `libqwen4.so`: batched DFlash 2 drafts run only the rows of each block they verify (the anchor and the drafts kept; the drafter is causal, so the drafts are the same as a whole block's). `0`: whole blocks |
| `QWEN4_MOE_VEC_MAX` | `libqwen4.so`, for testing: rows of a batched verify (several requests' DFlash 2 / MTP steps) up to which the routed experts run as decode steps do (default: every row the step can hold). Past it they run as the prefill's grouped GEMM, whose results depend on the row count, so a request's batched tokens may then differ from its tokens alone |
| `QWEN4_MTP_VOCAB=/path/ids.txt` | `libqwen4.so` with a drafter (`Engine(..., draft=...)`, comma-separated: unsloth's `mtp-*.gguf` or its directory, the directory of RadixArk's `Qwen4-35B-A3B-Dflash2`): the draft vocabulary of the MTP drafts and of the DFlash 2 candidates, token ids one per line (`tools/draft_vocab.py`); the drafts score only these rows of the lm_head (a draft outside it just gets rejected). `engine/python` sets `bench/draft-vocab/vocab-64k.txt` when unset; `none` for the full vocabulary |
| `QWEN4_IDX_DTYPE=fp8` | `libqwen4.so`: the sparse attention's indexer keys in the KV cache: `fp8` (raw keys E4M3, the pooled keys of 4 tokens BF16; 192 bytes per token and layer, the server's default), `bf16` (both BF16, 320 bytes) or `fp32` (640 bytes, the library's default). The raw keys only feed the pooled ones (mean, RMSNorm, RoPE), which score the groups each token attends. Quality gate with FP8 KV (KL of prefill / decode tail against llama.cpp): 0.0525 / 0.0329 with `fp32`, 0.0528 / 0.0342 with `bf16`, 0.0532 / 0.0339 with `fp8`; the same prefill and decode speeds; 16 needles at 251K tokens: 14 found with `fp32` and `fp8`, 16 with `bf16` |
| `QWEN4_SPEC=dflash:7` | `libqwen4.so`: the drafter of the speculative steps (`spec_begin` / `spec_step`; `dflash:D` with D 1..7, `mtp:D`, `none` for plain steps). Default: `dflash:7` when the DFlash 2 drafter is loaded, else `mtp:3`. `Engine.spec_set_drafter` changes it at run time; the server loads only the drafter it names. Measured (greedy, 512 tokens): DFlash 2 D 7 suits structured output and code (1,013 / 806 tok/s), D 3 conversation (503), MTP D 2 prose (406 English, 309 Japanese) |
| `Q27_SKINNY_CHECK=1` | Compare the skinny GEMMs with the prefill GEMMs and log the difference |
| `QJET_GG_VEC_MAX` | GGUF weights: rows (tokens) up to which the skinny GEMM takes the dp4a kernel (one lane per weight row; default 2, 0 = always the mma kernel). Both give the same outputs bit for bit; the dp4a kernel is faster for 1 to 2 rows (decode without a draft: 76 -> 82 tok/s) |
| `QJET_SKINNY_EXACT=1` | Split K for every row count as decode did before v0.6.2 (2 waves rounded up; a row's result stays independent of M) |
| `QJET_SKINNY_M1_UP=1` | The pre-v0.6.2 default: one-row calls (plain decode) split K into 2 waves rounded up, wider calls rounded down. Plain decode about 1% faster, but a token's result then depends on M, and greedy speculative decoding no longer reproduces `SPEC=none` exactly |
| `QJET_SKINNY_EXT_REDUCE_M` | Rows from which the skinny GEMM's split-K reduction runs as a separate kernel (default 1: M >= 2; at M = 1 the last CTA reduces; same result; P7-4) |
| `Q27_DRAFT_ATTN_TC=0` | The draft's attention on CUDA cores (default: tensor cores; P7-4) |
| `Q27_SKIP=norm,silu,gdn,attn,gemm,gemm4,gemm8,draft,dctx` | Skip a kind of kernel to measure its share of the time (`gemm4` / `gemm8`: FP4 / FP8 GEMMs only; `draft` / `dctx`: the draft model / its context update in a speculative step; the output is garbage) |
| `Q27_DECODE_MEMCPY=1` | Decode inputs and outputs by copies instead of mapped pinned memory |
| `QJET_ATTN_TC=0` | Decode / verify attention on CUDA cores (tree verification always uses them) |
| `QJET_ATTN_TC_DEC=0` | Decode (T = 1) attention with one warp per token (same result) |
| `QJET_ATTN_TC8_GRP=0` | With the FP8 MMAs (`QJET_ATTN_TC_F8`), compute T <= 2 in one warp instead of four (same result; static) |
| `Q27_KV_BLOCK=N` | Pages per block of the KV pool (P7-13; default the smallest count whose slice is >= 2 MiB: 57 for NVFP4, 32 for FP8, 16 for BF16). 1 lays pages out one by one (long-context decode 1.5% slower). Read at startup |
| `Q27_PAGES_HIGH=1` | Hand out KV pages from the top (tests, P7-13): the KV cache then occupies the parking areas, so every park moves pages. Read at startup |
| `QJET_KV_VMM=0` | Allocate the KV pool in one `cudaMalloc` instead of through CUDA's virtual memory management: then no KV pool memory is lent to video decoding, and NVDEC's surfaces are taken beyond the VRAM budget; Qwen4-35B-A3B's `QWEN4_EXPERTS_LEND` is off. Read at startup |
| `QJET_NVDEC_WAKE=0` / `1` | Before a video decode, wake the idle GPU by creating and destroying a CUDA context (about 0.1 s and, for that long, 0.5 GiB of device memory; no clock or power setting is changed; at most once in 2 s). Default: on under WSL2 only, where an NVDEC decode starting on a GPU idled down to P8 could hang until Windows reset it, which ends the engine process. 0: never. 1: also elsewhere. Read at the first decode |
| `QJET_ATTN_PREFILL_TC=0` | Prefill attention on CUDA cores (static) |
| `QJET_GDN_CHUNK=0` / `1` | GDN in prefill: 0 = sequential (static); 1 = the chunk prep writes W and U (P5-2, read per call). Default 2: the prep writes only (I + L)^-1 and the chunk kernel forms delta itself (P5-14, prefill +1.9% at 19K) |
| `QJET_AB_TC=1` | Prefill in_proj_a / b (T > 8): one block per 32 tokens over all of K (before P5-16, read per call). Default: K split in 4 over a cluster, partial sums added in order (prompts of 128 / 512 tokens +7.4 / +6.4%) |
| `QJET_AB_NORM=0` | Prefill: the input RMSNorm writes its fp32 rows for in_proj_a / b (before P5-17, read per call). Default: it writes only 1 / rms per token and in_proj_a / b normalizes the residual itself (bit-identical; 19K +0.5%) |
| `Q27_LM_HEAD_A4X2=0` | The NVFP4 `lm_head` with one-term NVFP4 activations (W4A4), as the published reference recordings of NVIDIA's checkpoint. Default 1: two terms (W4A4x2, `skinny_a4x2.cu`: the quantization of the activations plus that of what it left): same weights and memory, the same speed within measurement noise, as good as BF16 activations on that head (PQ-21). No effect on a checkpoint with an FP8 `lm_head` |
| `Q27_ACT_A4X2=1` / `2` (or `all` / `decode`; empty, `0` or `off`: one term) | Quality mode: two-term NVFP4 activations (W4A4x2: the quantization of the activation plus that of what it left, one global scale) into every NVFP4 layer GEMM, not only the `lm_head`. The weights stay as they are; the activations are where most of the distance to the BF16 original comes from. `1`: every GEMM. Prefill runs each GEMM twice (and the MLP without the fused gate \| up kernel): about -45% at 19K and -39% at 73K tokens. Decode and verify-sized GEMMs (up to 64 rows: one sequence's verify and batched steps) run the two terms as one GEMM of twice the rows, reading the weights once, that sums each token's two terms: -1.3% without a draft, -3 to -4% with DSpine (steps +5 to 11%, partly won back by a longer acceptance); 1 / 4 / 8 concurrent requests (DSpine, `bench_concurrent.py` reason) -1% / -5 to -8% / -13%. `2`: only the decode / verify-sized GEMMs (64 rows or fewer); prefill as by default. On the golden prompts against the BF16 original (`golden compare` with the original first, `gdnfp4`, NVFP4 KV), KL 0.0570 -> 0.0321 with `1` (top-1 87.9 -> 90.9%); on 128 decoded positions per prompt 0.0558 -> 0.0326 (`1`) / 0.0360 (`2`). Same KV capacity (about 30 MB more activations). Speculative and plain greedy decoding stay identical. Read at startup of the engine: the stats page's [Start settings](#start-settings) (`act_a4x2`) change it with a restart of the engine |
| `Q27_MLP_FUSED=0` | Prefill MLP: gate \| up as a BF16-output GEMM, then SiLU and NVFP4 quantization in a separate kernel. Default 1: one GEMM (`gemm_mma.cu`) whose epilogue writes silu(gate) * up as the down GEMM's NVFP4 activations (prefill +2% at 19K / 73K, P5-12) |
| `Q27_MLP_BF16=0` | With `Q27_MLP_FUSED=0`: fp32 outputs for the prefill MLP's gate \| up |
| `Q27_SPEC_PATHS=K` | Paths of tree verification (default 1 = a chain; 2 / 4 accept more but take longer and break even) |
| `Q27_LOOKUP=1` | Lookup drafting (off: no gain with the 8-row chain) |
| `Q27_SPEC_PIPELINE=0` | Enqueue a speculative step after reading the previous result (default 1: before) |
| `QJET_SKINNY_WAVES` / `QJET_SKINNY_FIT` / `QJET_SKINNY_L2_CHUNKS` / `QJET_ATTN_WAVES` / `QJET_ATTN_MIN_KEYS` / `QJET_ATTN_PREFETCH` / `QJET_ATTN_TC_SPLITS` | Tuning |
| `QJET_LIB` / `Q27_TRACE` | Another build of the engine library: a file (`libq27.so`, used for every model) or a build directory, where the library of the checkpoint's architecture is picked by its `config.json` `model_type`, or a GGUF file's `general.architecture` (`qwen3_5` / `qwen35`: `libq27.so`; `qwen4_moe` / `qwen4exp`: `libqwen4.so`, work in progress; the default directory is `/build/engine`, on Windows `engine/build`) / where a `-DQ27_TRACE` build writes its timeline |
