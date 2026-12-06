"""Step 6: structure from motion with pycolmap (SIFT features, matching, incremental mapping).

Frames are grouped into one folder per focus setting so that each setting gets
its own SIMPLE_RADIAL camera. Writes work/colmap/{images,masks}/<focus>/,
database.db and sparse/0 (arbitrary scale; step 7 converts it to metres).

The published run (see README) used the CPU and the pair list from step 5:
43 min for features, 21 min for matching and 50 min for mapping on 2 cores.
"""
import os

import pycolmap

from common import read_frames, work_parser


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink(os.path.relpath(src, dst.parent), dst)


def main():
    p = work_parser(__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--exhaustive", action="store_true", help="match every pair instead of pairs.txt (GPU recommended)")
    p.add_argument("--threads", type=int, default=-1)
    a = p.parse_args()
    c = a.work / "colmap"
    for r in read_frames():
        link(a.work / "images" / r["image"], c / "images" / r["focus_filled"] / r["image"])
        link(a.work / "masks" / (r["image"] + ".png"), c / "masks" / r["focus_filled"] / (r["image"] + ".png"))
    dev = pycolmap.Device.cuda if a.device == "cuda" else pycolmap.Device.cpu
    db = c / "database.db"

    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    ro.mask_path = str(c / "masks")
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = 6000
    eo.max_image_size = 2048
    eo.num_threads = a.threads
    pycolmap.extract_features(db, c / "images", camera_mode=pycolmap.CameraMode.PER_FOLDER,
                              reader_options=ro, extraction_options=eo, device=dev)

    mo = pycolmap.FeatureMatchingOptions()
    mo.num_threads = a.threads
    if a.exhaustive:
        pycolmap.match_exhaustive(db, matching_options=mo, device=dev)
    else:
        po = pycolmap.ImportedPairingOptions()
        po.match_list_path = str(c / "pairs.txt")
        pycolmap.match_image_pairs(db, matching_options=mo, pairing_options=po, device=dev)

    (c / "sparse").mkdir(exist_ok=True)
    opt = pycolmap.IncrementalPipelineOptions()
    opt.num_threads = a.threads
    recs = pycolmap.incremental_mapping(db, c / "images", c / "sparse", options=opt)
    for k, r in recs.items():
        print(k, r.summary())


if __name__ == "__main__":
    main()
