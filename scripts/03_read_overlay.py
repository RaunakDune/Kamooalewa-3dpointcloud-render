"""Step 3: read the red overlay text (index, focus, exposure, range, timestamp) with Tesseract.

Adds columns to data/frames_metadata.csv. OCR is imperfect: a few range and
exposure values are wrong. Timestamps that disagree with their neighbours by
more than 4 minutes are interpolated (time_repaired = True), and missing
focus readings are filled from neighbouring frames (focus_filled), which is
what the COLMAP steps use to group frames by camera setting.
"""
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import read_frames, work_parser, write_frames

TEXT_BOX = (slice(60, 390), slice(1540, 2048))   # rows, cols of the red text block
DATE = "2026-11-20"


def ocr(path):
    im = cv2.imread(str(path))[TEXT_BOX].astype(int)
    red = ((im[..., 2] > 110) & (im[..., 1] < 90) & (im[..., 0] < 90)).astype(np.uint8) * 255
    red = cv2.resize(255 - red, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, buf = cv2.imencode(".png", red)
    t = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "6"],
                       input=buf.tobytes(), capture_output=True).stdout.decode()
    d = {}
    m = re.match(r"\s*(\d{3})", t); d["overlay_index"] = m and int(m.group(1))
    m = re.search(r"\d{4}-\d{2}-\d{2}\s+(\d{2}):(\d{2}):(\d{2})", t)
    d["_secs"] = m and int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    m = re.search(r"\(m\)\s*(\d+)", t); d["range_m"] = m and int(m.group(1))
    m = re.search(r"F\s?(\d)", t); d["focus"] = m and "F" + m.group(1)
    m = re.search(r"(\d\.\d{3})\s*ms", t); d["exposure_ms"] = m and float(m.group(1))
    return d


def fill(values):
    out, last = list(values), None
    for i, v in enumerate(out):
        last = v or last
        out[i] = last
    nxt = None
    for i in reversed(range(len(out))):
        nxt = out[i] or nxt
        out[i] = nxt
    for i in range(1, len(out) - 1):          # isolated single-frame flips are OCR errors
        if out[i - 1] == out[i + 1] != out[i]:
            out[i] = out[i - 1]
    return out


def main():
    a = work_parser(__doc__).parse_args()
    rows = read_frames()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(ocr, [a.work / "images" / r["image"] for r in rows]))
    t = np.array([np.nan if d["_secs"] is None else d["_secs"] for d in res], float)
    t = np.interp(np.arange(len(t)), np.where(~np.isnan(t))[0], t[~np.isnan(t)])
    med = np.array([np.median(t[max(0, i - 3):i + 4]) for i in range(len(t))])
    bad = np.abs(t - med) > 240
    idx = np.arange(len(t))
    t[bad] = np.interp(idx[bad], idx[~bad], t[~bad])
    focus = fill([d["focus"] for d in res])
    for r, d, tt, b, f in zip(rows, res, t.astype(int), bad, focus):
        d.pop("_secs")
        r.update(d)
        r["time"] = f"{DATE} {tt // 3600:02d}:{tt % 3600 // 60:02d}:{tt % 60:02d}"
        r["time_repaired"] = bool(b)
        r["focus_filled"] = f
    write_frames(rows)
    print(f"OCR done for {len(rows)} frames, {int(bad.sum())} timestamps repaired")


if __name__ == "__main__":
    main()
