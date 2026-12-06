"""Step 2: write the distinct frames listed in data/frames_metadata.csv to work/images/.

Decodes through a raw pipe rather than an ffmpeg select filter, so it works
with any ffmpeg version and gives pixel-identical frames.
"""
import subprocess

import cv2
import numpy as np

from common import FRAME_SIZE, read_frames, work_parser


def main():
    a = work_parser(__doc__).parse_args()
    out = a.work / "images"
    out.mkdir(parents=True, exist_ok=True)
    want = {int(r["video_frame_number"]): r["image"] for r in read_frames()}
    size = FRAME_SIZE * FRAME_SIZE * 3
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(a.work / "video.mp4"), "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=size)
    n = written = 0
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        if n in want:
            cv2.imwrite(str(out / want[n]), np.frombuffer(buf, np.uint8).reshape(FRAME_SIZE, FRAME_SIZE, 3))
            written += 1
        n += 1
    print(f"decoded {n} video frames, wrote {written} images to {out}")


if __name__ == "__main__":
    main()
