"""Shared paths and helpers for the Kamo'oalewa reconstruction scripts."""
import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FRAMES_CSV = REPO / "data" / "frames_metadata.csv"
FRAME_SIZE = 2048            # the CNSA video is 2048 x 2048
FPS = 30


def work_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--work", type=Path, default=REPO / "work",
                   help="working folder holding video.mp4, images/, masks/, colmap/, dense/ (default: ./work)")
    return p


def read_frames(path=FRAMES_CSV):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_frames(rows, path=FRAMES_CSV):
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
