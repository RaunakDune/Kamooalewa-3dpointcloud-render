#!/usr/bin/env bash
# Step 8: dense reconstruction with the COLMAP CLI (needs a CUDA build).
#   bash scripts/08_dense.sh [WORK] [GPU_IDS]
# WORK defaults to ./work, GPU_IDS (as CUDA_VISIBLE_DEVICES) defaults to 0.
# Example on a shared server, two GPUs: bash scripts/08_dense.sh work 1,2
#
# Undistorts images and masks at SZ px, runs patch-match stereo with geometric
# consistency using NSRC source views per image, fuses the depth maps with the
# masks applied, then builds a Poisson mesh (depth 12) and a Delaunay mesh.
set -euo pipefail
WORK="${1:-work}"
export CUDA_VISIBLE_DEVICES="${2:-0}"
SZ="${SZ:-1600}"
NSRC="${NSRC:-12}"
NGPU=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
GPU_INDEX=$(seq -s, 0 $((NGPU - 1)))
MODEL="$WORK/colmap/metric/sparse/0"
D="$WORK/dense"
log(){ echo "[$(date '+%F %T')] $*"; }

if [ ! -f "$D/.undistorted" ]; then
  log "undistort images"
  colmap image_undistorter --image_path "$WORK/images" --input_path "$MODEL" \
    --output_path "$D" --output_type COLMAP --max_image_size "$SZ"
  log "undistort masks"
  T="$WORK/.mask_names"; mkdir -p "$T"
  for f in "$WORK"/masks/*.png.png; do ln -sf "$(realpath "$f")" "$T/$(basename "$f" .png)"; done
  colmap image_undistorter --image_path "$T" --input_path "$MODEL" \
    --output_path "$WORK/.mask_undist" --output_type COLMAP --max_image_size "$SZ"
  python - "$WORK/.mask_undist/images" "$D/masks" <<'PY'
import sys, cv2, pathlib
src, dst = map(pathlib.Path, sys.argv[1:]); dst.mkdir(parents=True, exist_ok=True)
for f in src.glob("*.png"):
    cv2.imwrite(str(dst / (f.name + ".png")), ((cv2.imread(str(f), 0) > 127) * 255).astype("uint8"))
PY
  rm -rf "$T" "$WORK/.mask_undist"
  sed -i "s/__auto__, [0-9]*/__auto__, $NSRC/" "$D/stereo/patch-match.cfg"
  touch "$D/.undistorted"
fi

log "patch-match stereo on GPU(s) $CUDA_VISIBLE_DEVICES"
colmap patch_match_stereo --workspace_path "$D" --PatchMatchStereo.gpu_index "$GPU_INDEX" \
  --PatchMatchStereo.geom_consistency true --PatchMatchStereo.max_image_size "$SZ"
log "fusion"
colmap stereo_fusion --workspace_path "$D" --input_type geometric --StereoFusion.mask_path "$D/masks" \
  --StereoFusion.min_num_pixels 3 --output_path "$D/fused.ply"
log "poisson mesh"
colmap poisson_mesher --input_path "$D/fused.ply" --output_path "$D/mesh_poisson_d12.ply" \
  --PoissonMeshing.depth 12 --PoissonMeshing.trim 7
log "delaunay mesh"
colmap delaunay_mesher --input_path "$D" --input_type dense --output_path "$D/mesh_delaunay.ply" || true
log "done"
