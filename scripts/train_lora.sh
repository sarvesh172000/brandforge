#!/usr/bin/env bash
# LoRA training for one brand (T03, docs/02 §3.3, docs/06 §1).
#
#   bash scripts/train_lora.sh a [extra flags for the training script...]
#
# The command itself is built by brandforge.gen.train, which also runs the
# preflight checks and writes runs/lora_<brand>/train_meta.json. This wrapper
# only execs what that module prints, so what runs and what is recorded are the
# same list of arguments by construction.
#
# Extra flags go straight through, which is how docs/03 §6 suggests fighting
# OOM:  bash scripts/train_lora.sh a --enable_xformers_memory_efficient_attention
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: bash scripts/train_lora.sh <brand-id> [extra training flags...]" >&2
  exit 2
fi
BRAND="$1"
shift

PY="${PY:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  echo "ERROR no interpreter at $PY. Run \`make setup\`, or pass PY=... " >&2
  exit 1
fi

# NUL-separated, read with bash 3.2's `read -d ''`: a validation prompt contains
# spaces, and splitting the command on whitespace would hand the training script
# a truncated prompt and five bogus positional arguments.
CMD=()
while IFS= read -r -d '' arg; do
  CMD+=("$arg")
done < <("$PY" -m brandforge.gen.train --brand "$BRAND" --print-argv "$@")

if [ "${#CMD[@]}" -eq 0 ]; then
  echo "ERROR brandforge.gen.train produced no command (see the errors above)" >&2
  exit 1
fi

printf 'running:'
printf ' %q' "${CMD[@]}"
printf '\n'
exec "${CMD[@]}"
