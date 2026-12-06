"""Step 9: clean the full Poisson mesh and make lighter copies with quadric edge collapse.

Removes fragments smaller than 5% of the model's bounding-box diagonal, then
writes work/dense/kamooalewa_poisson_{full,2M,250k}.ply. The full mesh needs
about 35 GB of RAM and the decimation about 20 min on one core.
"""
import pymeshlab

from common import work_parser


def main():
    p = work_parser(__doc__)
    p.add_argument("--targets", type=int, nargs="+", default=[2_000_000, 250_000])
    a = p.parse_args()
    d = a.work / "dense"
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(d / "mesh_poisson_d12.ply"))
    print("input:", ms.current_mesh().vertex_number(), "vertices,", ms.current_mesh().face_number(), "faces")
    ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pymeshlab.PercentageValue(5))
    ms.save_current_mesh(str(d / "kamooalewa_poisson_full.ply"), binary=True)
    for t in sorted(a.targets, reverse=True):
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=t, preservenormal=True,
                                                    preservetopology=False, qualitythr=0.3, planarquadric=True)
        label = f"{t // 1_000_000}M" if t % 1_000_000 == 0 else f"{t // 1000}k"
        ms.save_current_mesh(str(d / f"kamooalewa_poisson_{label}.ply"), binary=True)
        print(label, ms.current_mesh().face_number(), "faces")


if __name__ == "__main__":
    main()
