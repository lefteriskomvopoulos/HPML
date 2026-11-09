#!/bin/bash
# Fix for vLLM 0.11's Triton attention path on the A100 (sm80): make kv_cache_dtype="fp8_e5m2" work.
# Bug: two places pick the FP8 type with current_platform.fp8_dtype(), which is always E4M3 on CUDA,
# even when E5M2 is requested. Triton has no E4M3 on sm80, so BOTH FP8 formats crash (runs 1-3):
#   1. v1/attention/backends/triton_attn.py:236             (attention reads the cache as this type)
#   2. attention/ops/triton_reshape_and_cache_flash.py:118  (writing new tokens into the cache)
# Both kernels accept fp8e5m2, so each fix just returns torch.float8_e5m2 when E5M2 is requested.
# (attention/ops/triton_unified_attention.py:17 also uses E4M3, but only for FP8 *outputs*: not our case.)
# Keeps a backup (.orig) of each file and is safe to run twice. Undo: mv FILE.orig FILE
#   bash patch_vllm_fp8_e5m2.sh
set -e
V=~/envs/vllm/lib/python3.12/site-packages/vllm

patch_line() {  # file, old text, new text, marker that shows the patch is in
  local F=$1 OLD=$2 NEW=$3 MARK=$4
  if grep -qF "$MARK" "$F"; then echo "already patched: $F"; grep -nF "$MARK" "$F"; return; fi
  grep -q "^import torch" "$F" || { echo "STOP: torch is not imported in $F"; exit 1; }
  [ "$(grep -cF "$OLD" "$F")" = 1 ] || { echo "STOP: expected exactly one line with: $OLD  in $F"; exit 1; }
  [ -e "$F.orig" ] || cp "$F" "$F.orig"     # keep the TRUE original if a file gets a second patch
  sed -i "s|$OLD|$NEW|" "$F"
  echo "patched: $F"; grep -nF "$MARK" "$F"
}

patch_line "$V/v1/attention/backends/triton_attn.py" \
  'self.fp8_dtype = current_platform.fp8_dtype()' \
  'self.fp8_dtype = (torch.float8_e5m2 if self.kv_cache_dtype == "fp8_e5m2" else current_platform.fp8_dtype())  # HPML patch' \
  'HPML patch'

# Line 118 ends with a "\" continuation, so no inline comment: the marker is the new text itself.
patch_line "$V/attention/ops/triton_reshape_and_cache_flash.py" \
  'kv_cache_torch_dtype = current_platform.fp8_dtype() if' \
  'kv_cache_torch_dtype = (torch.float8_e5m2 if kv_cache_dtype == "fp8_e5m2" else current_platform.fp8_dtype()) if' \
  'torch.float8_e5m2 if kv_cache_dtype == "fp8_e5m2"'

# 3. triton_attn.py:321 (run4): on CUDA the query is also quantized with ops.scaled_fp8_quant, which
#    outputs E4M3, so the attention kernel gets an E4M3 query. For E5M2 keep the query in BF16:
#    the kernel then dequantizes K/V to BF16 as it loads them (the path vLLM already uses on ROCm).
patch_line "$V/v1/attention/backends/triton_attn.py" \
  '            if current_platform.is_cuda():' \
  '            if current_platform.is_cuda() and self.kv_cache_dtype != "fp8_e5m2":  # HPML patch: BF16 query for E5M2' \
  'is_cuda() and self.kv_cache_dtype != "fp8_e5m2"'
