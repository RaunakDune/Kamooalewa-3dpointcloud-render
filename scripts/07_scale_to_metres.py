"""Step 7: put the sparse model in metres, centred on the asteroid.

The scale comes from the overlay range on the far frames (range > 200 m):
metres per model unit = median(overlay range / camera-to-centre distance).
It then checks the scale against the other range bands, renames images to
plain kam_XXXX.png (so the model matches work/images/), and writes
work/colmap/metric/{sparse/0, sparse_txt, sparse_points.ply}.
"""
import numpy as np
import pycolmap

from common import read_frames, work_parser


def main():
    a = work_parser(__doc__).parse_args()
    c = a.work / "colmap"
    r = pycolmap.Reconstruction(c / "sparse" / "0")
    meta = {x["image"]: x for x in read_frames()}
    centre = np.median(np.array([p.xyz for p in r.points3D.values()]), 0)
    d, rng = [], []
    for im in r.images.values():
        v = meta[im.name.split("/")[-1]].get("range_m")
        if v not in (None, "", "None"):
            d.append(np.linalg.norm(im.projection_center() - centre))
            rng.append(float(v))
    d, rng = np.array(d), np.array(rng)
    far = rng > 200
    s = float(np.median(rng[far] / d[far]))
    print(f"scale: {s:.4f} m per model unit from {far.sum()} far frames")
    for lo, hi in [(200, 400), (80, 200), (25, 80), (0, 25)]:
        k = (rng >= lo) & (rng < hi)
        if k.any():
            print(f"  overlay {lo}-{hi} m: model {np.median(d[k] * s):.1f} m vs overlay {np.median(rng[k]):.1f} m ({k.sum()} frames)")

    r.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(), -s * centre))
    for im in r.images.values():
        im.name = im.name.split("/")[-1]
    out = c / "metric"
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    (out / "sparse_txt").mkdir(exist_ok=True)
    r.write(out / "sparse" / "0")
    r.write_text(out / "sparse_txt")
    r.export_PLY(out / "sparse_points.ply")
    X = np.array([p.xyz for p in r.points3D.values() if p.error < 1.5])
    X = X[(np.abs(X) < 50).all(1)]
    # One point per 0.25 m voxel, so the densely imaged close-up areas do not
    # pull the principal axes away from the asteroid's real long direction.
    _, keep = np.unique(np.floor(X / 0.25).astype(np.int64), axis=0, return_index=True)
    X = X[keep]
    _, _, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    Y = (X - X.mean(0)) @ vt.T
    ext = np.percentile(Y, 99.5, 0) - np.percentile(Y, 0.5, 0)   # ignores stray sparse points
    print(f"{len(r.images)} images, {len(r.points3D)} points; extents along principal axes "
          f"{np.round(ext, 1)} m (sparse points, approximate) -> {out}")


if __name__ == "__main__":
    main()
