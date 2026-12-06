"""Step 1: find the distinct camera frames in the CNSA video.

The video is a time-lapse: each spacecraft image is held for several video
frames. ffmpeg's mpdecimate drops the exact repeats, then a second pass drops
near-duplicates (mean absolute difference <= 4 grey levels on a 256 x 256
thumbnail). The result is written to data/frames_metadata.csv as
(image, video_frame_number). The committed CSV already holds this list, so
you only need to rerun this to check or change the selection.
"""
import re
import subprocess

import cv2
import numpy as np

from common import FPS, FRAME_SIZE, FRAMES_CSV, work_parser, write_frames

DIFF_THRESHOLD = 4.0


def main():
    a = work_parser(__doc__).parse_args()
    video = a.work / "video.mp4"
    log = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(video), "-vf",
         "mpdecimate=hi=64*12:lo=64*5:frac=0.33,showinfo", "-an", "-f", "null", "-"],
        capture_output=True, text=True).stderr
    times = [float(t) for t in re.findall(r"pts_time:([0-9.]+)", log)]
    candidates = sorted({round(t * FPS) for t in times})
    print(f"mpdecimate kept {len(candidates)} frames")

    want = set(candidates)
    n, keep, last = 0, [], None
    size = FRAME_SIZE * FRAME_SIZE * 3
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=size)
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        if n in want:
            g = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(FRAME_SIZE, FRAME_SIZE, 3),
                             cv2.COLOR_BGR2GRAY)
            s = cv2.resize(g, (256, 256)).astype(np.float32)
            if last is None or np.abs(s - last).mean() > DIFF_THRESHOLD:
                keep.append(n)
                last = s
        n += 1
    rows = [{"image": f"kam_{i + 1:04d}.png", "video_frame_number": f} for i, f in enumerate(keep)]
    write_frames(rows)
    print(f"{len(rows)} distinct frames written to {FRAMES_CSV}")


if __name__ == "__main__":
    main()
