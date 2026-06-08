#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/users/fengbailong-20250924"
MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
HFD_BIN="${HFD_BIN:-$ROOT/hfd.sh}"
THREADS="${HFD_THREADS:-8}"
JOBS="${HFD_JOBS:-4}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "$MODEL_DIR"

if [[ ! -x "$HFD_BIN" ]]; then
  wget -O "$HFD_BIN" "$HF_ENDPOINT/hfd/hfd.sh"
  chmod a+x "$HFD_BIN"
fi

if command -v aria2c >/dev/null 2>&1; then
  TOOL="${HFD_TOOL:-aria2c}"
else
  TOOL="${HFD_TOOL:-wget}"
fi

AUTH_ARGS=()
if [[ -n "${HF_USERNAME:-}" && -n "${HF_TOKEN:-}" ]]; then
  AUTH_ARGS=(--hf_username "$HF_USERNAME" --hf_token "$HF_TOKEN")
fi

download_model() {
  local repo_id="$1"
  local local_dir="$2"
  echo "==== downloading $repo_id -> $local_dir ===="
  "$HFD_BIN" "$repo_id" \
    --local-dir "$local_dir" \
    --tool "$TOOL" \
    -x "$THREADS" \
    -j "$JOBS" \
    "${AUTH_ARGS[@]}"
}

download_model "IVGSZ/Flash-VStream-7b" "$MODEL_DIR/Flash-VStream-7b"
download_model "Mar2Ding/Dispider" "$MODEL_DIR/Dispider"
download_model "wyccccc/TimeChatOnline-7B" "$MODEL_DIR/TimeChatOnline-7B"

echo "All requested streaming model downloads finished."
