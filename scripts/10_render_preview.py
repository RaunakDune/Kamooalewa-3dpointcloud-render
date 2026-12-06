"""Step 10: shaded six-view preview of a mesh, looking along its principal axes.

    python scripts/10_render_preview.py work/dense/kamooalewa_poisson_250k.ply docs/mesh_preview.png

Pure matplotlib (painter's algorithm), so it runs headless on a server. Use a
mesh of a few hundred thousand faces; larger ones work but are slow.
"""
import argparse

import matplotlib
import numpy as np
import pymeshlab

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh")
    p.add_argument("out")
    p.add_argument("--half-width", type=float, default=14.0, help="plot half-width in metres")
    a = p.parse_args()
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(a.mesh)
    m = ms.current_mesh()
    V, F = m.vertex_matrix(), m.face_matrix()
    c = V.mean(0)
    _, _, vt = np.linalg.svd(V[::10] - c, full_matrices=False)
    V = (V - c) @ vt.T
    light = np.array([0.5, 0.6, 0.62])
    light /= np.linalg.norm(light)
    views = [("+short", [0, 1, 2], 1), ("-short", [0, 1, 2], -1), ("+mid", [0, 2, 1], 1),
             ("-mid", [0, 2, 1], -1), ("+long", [1, 2, 0], 1), ("-long", [1, 2, 0], -1)]
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), facecolor="black")
    for ax, (name, order, sign) in zip(axes.flat, views):
        R = np.eye(3)[order]
        R[0] *= sign
        R[2] *= sign
        T = (V @ R.T)[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        vis = n[:, 2] > 0
        T, n = T[vis], n[vis]
        o = np.argsort(T[:, :, 2].mean(1))
        shade = np.clip(n @ light, 0, 1) * 0.85 + 0.08
        ax.add_collection(PolyCollection(T[o][:, :, :2], facecolors=np.repeat(shade[o, None], 3, 1),
                                         edgecolors="none", antialiased=False))
        w = a.half_width
        ax.set_xlim(-w, w)
        ax.set_ylim(-w, w)
        ax.set_aspect("equal")
        ax.set_facecolor("black")
        ax.set_title(f"view from {name} axis (m)", color="w")
        ax.tick_params(colors="w")
    plt.tight_layout()
    plt.savefig(a.out, dpi=90, facecolor="black")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
