#!/usr/bin/env python
"""NoSeam quick start: read samples straight from the released tars and write scores.csv.

Usage
-----
  # list what is in the download
  python eval/quickstart.py --root ./NoSeam --protocol P2 --summary

  # score with your detector (edit `score_video` / `score_image` below), then evaluate
  python eval/quickstart.py --root ./NoSeam --protocol P2 --out scores.csv
  python eval/evaluate.py --metadata NoSeam/metadata/P2.csv --scores scores.csv

  # only some cells (missing tars are skipped automatically)
  python eval/quickstart.py --root ./NoSeam --protocol P2 --methods "real (N0)" GHOST Loom_GAP --out scores.csv

In Python:
  from quickstart import iter_samples
  for s in iter_samples("./NoSeam", "P2", methods=["GHOST"]):
      s["key"], s["method"], s["category"], s["media"], s["data"]   # data = raw mp4/png bytes

Only the standard library is needed to iterate; decoding frames uses imageio (pip install imageio[ffmpeg]).
"""
import argparse, csv, io, os, sys, tarfile
from collections import Counter, defaultdict


def read_metadata(root, protocol):
    with open(os.path.join(root, "metadata", f"{protocol}.csv"), newline="") as f:
        return list(csv.DictReader(f))


def iter_samples(root, protocol, methods=None, with_data=True):
    """Yield one dict per sample (the metadata row plus `path` and, if with_data, `data` bytes).

    Tars are read sequentially, one at a time; tars that were not downloaded are skipped.
    """
    rows = read_metadata(root, protocol)
    if methods:
        rows = [r for r in rows if r["method"] in set(methods)]
    by_tar = defaultdict(dict)
    for r in rows:
        by_tar[r["archive"]][r["file"]] = r
    for archive, members in by_tar.items():
        tar_path = os.path.join(root, archive)
        if not os.path.exists(tar_path):
            print(f"[skip] {archive} not downloaded", file=sys.stderr)
            continue
        with tarfile.open(tar_path) as tf:
            for m in tf:
                r = members.get(m.name)
                if r is None or not m.isfile():
                    continue
                s = dict(r, path=f"{tar_path}::{m.name}")
                if with_data:
                    s["data"] = tf.extractfile(m).read()
                yield s


def decode_frames(sample, max_frames=None):
    """Return a list of HxWx3 uint8 RGB frames (a single frame for images)."""
    import imageio.v3 as iio
    ext = ".png" if sample["media"] == "image" else ".mp4"
    frames = iio.imread(io.BytesIO(sample["data"]), extension=ext, index=None if ext == ".mp4" else 0)
    if ext == ".png":
        return [frames[..., :3]]
    frames = list(frames)
    return frames[:max_frames] if max_frames else frames


# ---------------------------------------------------------------- replace with your detector
def score_image(frame):
    """Fake probability for one RGB frame (HxWx3 uint8). Placeholder: returns 0.5."""
    return 0.5


def score_video(frames):
    """Fake probability for a clip. Default: mean of frame scores on 8 evenly spaced frames."""
    n = len(frames)
    idx = sorted({round(i * (n - 1) / 7) for i in range(8)}) if n > 1 else [0]
    return sum(score_image(frames[i]) for i in idx) / len(idx)
# ---------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="local NoSeam download directory")
    ap.add_argument("--protocol", choices=["P1", "P2"], default="P2")
    ap.add_argument("--methods", nargs="*", help="restrict to these method names (as in metadata)")
    ap.add_argument("--summary", action="store_true", help="only print sample counts per cell")
    ap.add_argument("--out", default="scores.csv")
    a = ap.parse_args()

    if a.summary:
        rows = read_metadata(a.root, a.protocol)
        have = Counter(); tot = Counter()
        for r in rows:
            tot[(r["category"], r["method"])] += 1
            if os.path.exists(os.path.join(a.root, r["archive"])):
                have[(r["category"], r["method"])] += 1
        for (cat, meth), n in sorted(tot.items()):
            print(f"{cat:20s} {meth:22s} {n:6d}  {'downloaded' if have[(cat, meth)] else 'missing'}")
        return

    n = 0
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["key", "method", "score"])
        for s in iter_samples(a.root, a.protocol, a.methods):
            frames = decode_frames(s)
            score = score_image(frames[0]) if s["media"] == "image" else score_video(frames)
            w.writerow([s["key"], s["method"], f"{score:.6f}"]); n += 1
            # P2: UniVideo outputs are 61 frames, so the paper also scores real videos on their
            # first 61 frames (P1 ships these clips as the "real first61 (UniVideo)" cell).
            if a.protocol == "P2" and s["category"] == "real" and s["media"] == "video":
                w.writerow([s["key"], "real first61", f"{score_video(frames[:61]):.6f}"])
            if n % 500 == 0:
                print(f"{n} scored", file=sys.stderr)
    print(f"wrote {n} scores to {a.out}")


if __name__ == "__main__":
    main()
