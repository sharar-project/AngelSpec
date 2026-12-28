#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"

VENV="${ANGELSPEC_VENV:-/ephemeral/ccchang/angelspec-nemochonk-venv}"
SITE="$VENV/lib/python3.12/site-packages"
RUN_ROOT="${ANGELSPEC_RUN_DIR:-/ephemeral/ccchang/angelspec_run}"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/cache" "$RUN_ROOT/tmp" /ephemeral/ccchang/r \
         "$RUN_ROOT/triton_cache" "$RUN_ROOT/inductor_cache" "$RUN_ROOT/vllm_cache" \
         "$RUN_ROOT/humming_cache" "$RUN_ROOT/humming_tmp" "$RUN_ROOT/xdg_cache" \
         "$RUN_ROOT/flashinfer_cache" "$RUN_ROOT/cuda_cache" "$RUN_ROOT/dg_cache" \
         "$RUN_ROOT/torch_extensions" "$RUN_ROOT/wandb" "$RUN_ROOT/wandb_cache" \
         "$RUN_ROOT/wandb_config"

export CUDA_HOME="$SITE/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH"
export TMPDIR="$RUN_ROOT/tmp"
export TEMP="$RUN_ROOT/tmp"
export TMP="$RUN_ROOT/tmp"
export RAY_TMPDIR="/ephemeral/ccchang/r"
export TRITON_CACHE_DIR="$RUN_ROOT/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/inductor_cache"
export VLLM_CACHE_ROOT="$RUN_ROOT/vllm_cache"
export HUMMING_CACHE_DIR="$RUN_ROOT/humming_cache"
export HUMMING_TMP_DIR="$RUN_ROOT/humming_tmp"
export XDG_CACHE_HOME="$RUN_ROOT/xdg_cache"
export FLASHINFER_WORKSPACE_BASE="$RUN_ROOT/flashinfer_cache"
export CUDA_CACHE_PATH="$RUN_ROOT/cuda_cache"
export DG_JIT_CACHE_DIR="$RUN_ROOT/dg_cache"
export TORCH_EXTENSIONS_DIR="$RUN_ROOT/torch_extensions"
export WANDB_DIR="$RUN_ROOT/wandb"
export WANDB_CACHE_DIR="$RUN_ROOT/wandb_cache"
export WANDB_CONFIG_DIR="$RUN_ROOT/wandb_config"
export HF_HOME="/data/ccchang/hf_home"
export ANGELSPEC_RUN_DIR="$RUN_ROOT"
export NEMOCHONK_TARGET_MODEL="${NEMOCHONK_TARGET_MODEL:-/data/ccchang/models/NemoChonk-Nano-95B-A7B-Preview}"
export NEMOCHONK_TRAIN_DATA="${NEMOCHONK_TRAIN_DATA:-/data/ccchang/nemochonk/qad_train/data/v1}"
export NEMOCHONK_EVAL_DATA="${NEMOCHONK_EVAL_DATA:-/data/ccchang/nemochonk/qad_train/data/heldout_kl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

cd /home/ccchang/research/long-context-spec/AngelSpec
exec "$VENV/bin/python" -m angelspec.train_entry \
  --config configs/vllm_nemochonk_95b_nano_dfly2_compact_rope_2plus2.yaml \
  "$@"
