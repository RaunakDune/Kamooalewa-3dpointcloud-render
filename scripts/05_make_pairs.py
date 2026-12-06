"""Step 5: list of image pairs to match (work/colmap/pairs.txt).

Matching every pair (about 150 k) is slow on a CPU, so this builds a list of
about 18 k pairs from how the sequence was flown:
  * every frame against its neighbours (offsets 1-6, 8, 12, 16);
  * the far frames (the first 93 and last 22 frames, mostly 220-300 m, where the whole
    asteroid is in view) against each other, which catches the same face
    coming round again as the asteroid rotates;
  * mid-range frames (94-271, mostly about 100 m) against every 6th far frame;
  * close-ups (272-527, about 10-65 m) against every 12th mid-range frame.
The phase boundaries are frame indices read off the overlay range, fixed
here so the list matches the published run exactly.
With a GPU you can skip this and use exhaustive matching instead
(06_sparse.py --exhaustive).
"""
from common import read_frames, work_parser


FAR = list(range(0, 93)) + list(range(527, 549))   # 0-based frame indices
MID = list(range(93, 271))
CLOSE = list(range(271, 527))


def main():
    a = work_parser(__doc__).parse_args()
    rows = read_frames()
    names = [f"{r['focus_filled']}/{r['image']}" for r in rows]
    if len(rows) != 549:
        raise SystemExit("phase boundaries assume the 549-frame list in data/frames_metadata.csv")
    far, mid, close = FAR, MID, CLOSE
    pairs = set()

    def add(i, j):
        if i != j and 0 <= i < len(rows) and 0 <= j < len(rows):
            pairs.add((min(i, j), max(i, j)))

    for i in range(len(rows)):
        for k in (1, 2, 3, 4, 5, 6, 8, 12, 16):
            add(i, i + k)
    for x in far:
        for y in far:
            add(x, y)
    for i in mid:
        for g in far[::6]:
            add(i, g)
    for i in close:
        for g in mid[::12]:
            add(i, g)
    out = a.work / "colmap" / "pairs.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(f"{names[i]} {names[j]}" for i, j in sorted(pairs)) + "\n")
    print(f"far {len(far)}, mid {len(mid)}, close {len(close)} frames; {len(pairs)} pairs -> {out}")


if __name__ == "__main__":
    main()
