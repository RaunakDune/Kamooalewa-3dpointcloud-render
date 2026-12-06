"""Step 4: COLMAP masks (white = use) for every frame, written to work/masks/<image>.png.

Excludes the CNSA logos, the red overlay text, the black sky and deep shadow.
The asteroid's outline is eroded by 5 px so that silhouette edges, which
slide over the surface as it rotates, are not matched as features.
"""
import cv2
import numpy as np

from common import read_frames, work_parser, write_frames

LOGO_BOX = (slice(0, 290), slice(0, 500))
TEXT_BOX = (slice(50, 395), slice(1530, 2048))
DARK_THRESHOLD = 10


def main():
    a = work_parser(__doc__).parse_args()
    out = a.work / "masks"
    out.mkdir(parents=True, exist_ok=True)
    rows = read_frames()
    for r in rows:
        g = cv2.imread(str(a.work / "images" / r["image"]), cv2.IMREAD_GRAYSCALE)
        m = (cv2.GaussianBlur(g, (0, 0), 3) > DARK_THRESHOLD).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        m = cv2.erode(m, np.ones((11, 11), np.uint8))
        m[LOGO_BOX] = 0
        m[TEXT_BOX] = 0
        cv2.imwrite(str(out / (r["image"] + ".png")), m)
        r["mask_fraction"] = round(float((m > 0).mean()), 3)
    write_frames(rows)
    print(f"{len(rows)} masks written to {out}")


if __name__ == "__main__":
    main()
