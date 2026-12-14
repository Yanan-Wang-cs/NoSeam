#!/usr/bin/env python3
"""NoSeam evaluation: AUC and recall (TPR) at 1% FPR for every editing cell.

Input
  --metadata  metadata/P1.csv or metadata/P2.csv from the dataset
  --scores    CSV with columns key,method,score: one score per video/image, higher = more likely fake.
              Use the method names of the metadata file, and include the real samples.
              Frame-level detectors: average the frame scores of a video first.

Negatives (as in the paper)
  P2  video cells : real (N0) + real ext-A + real ext-B + real ext-C   (10,051 videos)
      image cells : real image
      UniVideo    : UniVideo outputs have 61 frames; score the real videos on their first 61 frames and
                    pass them with --univideo-real-method (default "real first61"). If absent, the full-length
                    real scores are used and a warning is printed.
  P1  video cells : real (M0); UniVideo: real first61 (UniVideo); image cells: real image

Recall at 1% FPR is read off the ROC curve by linear interpolation at FPR = 0.01.
Group rows follow the paper's main table: head swap / face swap x paste-back / whole-frame video, means over methods,
plus the image editors as one group. Extra cells (P1 full-step VACE, hard-paste controls, LivePortrait) are listed but not grouped.
--bootstrap N adds 95% intervals by resampling identities (src_id) on both sides.
"""
import argparse, csv, sys
from collections import defaultdict
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2

P2_REAL_VIDEO = ["real (N0)", "real ext-A", "real ext-B", "real ext-C"]
# Group rows as in the paper's main table: method means per task and pipeline. Image editors are reported as their own group.
GROUPS = [("Head swap, paste-back", "head", "paste-back"), ("Head swap, whole-frame video", "head", "whole-frame-video"),
          ("Face swap, paste-back", "face", "paste-back"), ("Face swap, whole-frame video", "face", "whole-frame-video"),
          ("Whole-frame image", "head", "whole-frame-image")]
# Released as extra intervention data and not counted in any group: P1 full-step VACE-14B, the two hard-paste
# seam controls, and LivePortrait reenactment.
EXTRA = {"P1": {"VACE"}, "P2": set()}


def roc_points(neg, pos):
    s = np.concatenate([neg, pos]); y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    o = np.argsort(-s, kind="mergesort"); s, y = s[o], y[o]
    keep = np.r_[np.where(np.diff(s))[0], len(s) - 1]          # distinct thresholds
    tp = np.cumsum(y)[keep]; fp = np.cumsum(1 - y)[keep]
    return np.r_[0, fp / len(neg)], np.r_[0, tp / len(pos)]


def auc(neg, pos):
    fpr, tpr = roc_points(neg, pos)
    return float(_trapz(tpr, fpr))


def tpr_at(neg, pos, f=0.01):
    fpr, tpr = roc_points(neg, pos)
    return float(np.interp(f, fpr, tpr))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--univideo-real-method", default="real first61")
    ap.add_argument("--bootstrap", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional CSV with the per-cell results")
    a = ap.parse_args()

    meta = {}
    for r in csv.DictReader(open(a.metadata)):
        meta[(r["method"], r["key"])] = r
    prot = next(iter(meta.values()))["protocol"]
    sc = {}
    for r in csv.DictReader(open(a.scores)):
        sc[(r["method"], r["key"])] = float(r["score"])

    def scores_of(method):
        out = {}
        for (m, k), r in meta.items():
            if m == method and (m, k) in sc:
                out[k] = (sc[(m, k)], r["src_id"])
        return out

    cells = sorted({(r["category"], m) for (m, _), r in meta.items() if r["category"] != "real"})
    if prot == "P2":
        neg_video = {}
        for m in P2_REAL_VIDEO: neg_video.update({f"{m}|{k}": v for k, v in scores_of(m).items()})
        src = {k: r["src_id"] for (m, k), r in meta.items() if m in P2_REAL_VIDEO}
        uv = {f"{a.univideo_real_method}|{k}": (s, src.get(k, k)) for (m, k), s in sc.items() if m == a.univideo_real_method}
    else:
        neg_video = {f"real (M0)|{k}": v for k, v in scores_of("real (M0)").items()}
        uv = {f"real first61 (UniVideo)|{k}": v for k, v in scores_of("real first61 (UniVideo)").items()}
    neg_img = {k: v for k, v in scores_of("real image").items()}
    if not uv:
        if scores_of("UniVideo"):
            print(f"[warn] no first-61-frame real scores ('{a.univideo_real_method}'); UniVideo uses full-length real videos", file=sys.stderr)
        uv = neg_video

    rng = np.random.default_rng(a.seed); rows = []
    for cat, m in cells:
        pos = scores_of(m)
        if not pos: continue
        neg = neg_img if cat == "whole-frame-image" else (uv if m == "UniVideo" else neg_video)
        if len(neg) < 30 or len(pos) < 30:
            print(f"[skip] {m}: {len(neg)} negatives / {len(pos)} positives", file=sys.stderr); continue
        nv, pv = np.array([v[0] for v in neg.values()]), np.array([v[0] for v in pos.values()])
        task = next(rr["task"] for (mm, _), rr in meta.items() if mm == m)
        extra = m in EXTRA.get(prot, set()) or cat not in ("paste-back", "whole-frame-video", "whole-frame-image")
        r = dict(method=m, category=cat, task=task, extra=int(extra), n_real=len(nv), n_fake=len(pv), auc=auc(nv, pv), tpr1=tpr_at(nv, pv))
        if a.bootstrap:
            ni, pi = np.array([v[1] for v in neg.values()]), np.array([v[1] for v in pos.values()])
            ids = np.unique(np.r_[ni, pi]); A, T = [], []
            for _ in range(a.bootstrap):
                s = rng.choice(ids, len(ids)); w = dict(zip(*np.unique(s, return_counts=True)))
                nb = np.repeat(nv, [w.get(i, 0) for i in ni]); pb = np.repeat(pv, [w.get(i, 0) for i in pi])
                if len(nb) > 10 and len(pb) > 10: A.append(auc(nb, pb)); T.append(tpr_at(nb, pb))
            r.update(auc_lo=np.percentile(A, 2.5), auc_hi=np.percentile(A, 97.5), tpr1_lo=np.percentile(T, 2.5), tpr1_hi=np.percentile(T, 97.5))
        rows.append(r)

    print(f"{'category':22s} {'method':26s} {'task':6s} {'real':>6s} {'fake':>6s} {'AUC':>7s} {'TPR@1%':>8s}")
    for r in rows:
        ci = f"  [{r['tpr1_lo']*100:.1f}, {r['tpr1_hi']*100:.1f}]" if "tpr1_lo" in r else ""
        ex = "  (extra, not in groups)" if r["extra"] else ""
        print(f"{r['category']:22s} {r['method']:26s} {r['task']:6s} {r['n_real']:6d} {r['n_fake']:6d} {r['auc']:7.3f} {r['tpr1']*100:7.1f}%{ci}{ex}")
    print()
    for name, task, cat in GROUPS:
        g = [r for r in rows if not r["extra"] and r["task"] == task and r["category"] == cat]
        if g: print(f"group  {name:30s} AUC {np.mean([r['auc'] for r in g]):.3f}  TPR@1% {np.mean([r['tpr1'] for r in g])*100:.1f}%  ({len(g)} cells)")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["method"]); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
