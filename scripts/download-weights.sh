#!/usr/bin/env bash
# Download the pinned checkpoints (revisions from reference/qwen27b/paths.py) into ./hf, the Hugging Face cache the
# compose services mount at /hf. To keep them elsewhere, make ./hf a symlink first. If a download fails or is
# interrupted, run the same command again: it resumes where it stopped (scripts/download_weights.py does the work).
#   scripts/download-weights.sh             # serving: the weights and the draft of the profile config/qjet.toml chooses
#                                           # (QJET_PROFILE and WEIGHTS / SPEC of the environment or .env win), by
#                                           # default gdnfp4 (19.5 GB) and the DSpine draft (4.1 GB; SPEC=dflash2: DFlash2, 3.8 GB)
#   scripts/download-weights.sh --profile NAME  # those of that profile (frontend/config.py list)
#   scripts/download-weights.sh --dev       # also the NVIDIA checkpoint (20.4 GB): tests, reference model, golden
#   scripts/download-weights.sh --bf16      # also the BF16 original (55.6 GB): KL against it, building gdnfp4
#   scripts/download-weights.sh --quasar    # also QUASAR (19.9 GB, WEIGHTS=quasar)
#   scripts/download-weights.sh --repo ORG/NAME[@REVISION]  # also another checkpoint of the model (WEIGHTS=ORG/NAME)
#   scripts/download-weights.sh --update    # a repository named without @REVISION: move to its newest commit
#   scripts/download-weights.sh --weights W # W instead (with what it needs), e.g. a GGUF of Qwen4-35B-A3B:
#                                           # unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL (37.9 GB with the vision tower and DFlash 2)
# Requires Python 3.11+ (standard library only), else uv (https://docs.astral.sh/uv/) to fetch one. None of the repos
# is gated; HF_TOKEN only raises the rate limit.
set -euo pipefail
cd "$(dirname "$0")/.."

also=()
weights=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dev) also+=(--also nvidia) ;;
    --bf16) also+=(--also bf16) ;;
    --quasar) also+=(--also quasar) ;;
    --update) also+=(--update) ;;
    --repo) [ $# -ge 2 ] || { echo "--repo ORG/NAME[@REVISION]" >&2; exit 2; }; also+=(--also "$2"); shift ;;
    --weights) [ $# -ge 2 ] || { echo "--weights WEIGHTS" >&2; exit 2; }; weights=(--weights "$2"); shift ;;
    --profile) [ $# -ge 2 ] || { echo "--profile NAME" >&2; exit 2; }; export QJET_PROFILE=$2; shift ;;
    *) echo "usage: $0 [--profile NAME] [--weights WEIGHTS] [--dev] [--bf16] [--quasar] [--repo ORG/NAME[@REVISION]] [--update]" >&2; exit 2 ;;
  esac
  shift
done

# What the serve container gets from .env (compose.yaml), when the environment does not have it.
for var in QJET_PROFILE WEIGHTS SPEC VISION QWEN4_SPEC QJET_MMPROJ; do
  if [ -z "${!var:-}" ]; then
    value=$( { sed -n "s/^$var=//p" .env 2>/dev/null || true; } | tail -n 1 | tr -d "\"'\r")
    [ -z "$value" ] || export "$var=$value"
  fi
done

if python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
  py=(python3)
else
  py=(uv run --no-project --python 3.12 python)
fi
mkdir -p hf
HF_HOME="$(cd hf && pwd -P)" "${py[@]}" scripts/download_weights.py "${weights[@]}" "${also[@]}"
