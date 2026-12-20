"""
Classification accuracy of the 1D CNN (+velocity +balance) when it is trained on each post-processed version of the
3D data (raw / step 1 / steps 1+4 / steps 2+3+4), same 5-fold cross-validation as p5_run_experiments.py.

Two stages in separate processes (scipy and torch load different OpenMP runtimes on Windows and
must not run in the same process):
    python docs/assignment02/postprocessing_accuracy.py prepare   # post-process, no torch
    python docs/assignment02/postprocessing_accuracy.py train     # 5-fold training, no scipy
Run from final_project/ (ai_ml_final env). The cache goes to data/output/postprocessed/.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
CACHE = ROOT / "data" / "output" / "postprocessed"
VARIANTS = ["raw", "1 height correction", "1 + 4", "2 + 3 + 4"]


def key(p):
    return f"{p.parent.name}__{p.stem}"


def prepare():
    from scipy.signal import savgol_filter
    import p1_3_analyze_postprocessing as a
    CACHE.mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / "data" / "raw_keypoints").rglob("*.npz")):
        d = a.load_raw(p)
        w = d["world"]
        out = {"raw": w,
               "1 height correction": a.create_height_corrected_target(w),
               "1 + 4": savgol_filter(a.create_height_corrected_target(w), a.SG_WINDOW, a.SG_POLY, axis=0),
               "2 + 3 + 4": a.improved_postprocess(d)[0]}
        np.savez(CACHE / f"{key(p)}.npz", **{v.replace(" ", "_").replace("+", "p"): out[v] for v in VARIANTS})
    print("prepared ->", CACHE)


def train():
    import pandas as pd
    import p5_run_experiments as p5
    cfg = next(c for c in p5.CONFIGS if c[0] == "CNN | +velocity +balance")
    _, _, model_type, joints, norm, vel, L, bal, pel, rot, members = cfg
    paths = {k: list(v) for k, v in p5.raw.items()}
    for name in VARIANTS:
        field = name.replace(" ", "_").replace("+", "p")
        p5.raw = {k: {p: np.load(CACHE / f"{key(p)}.npz")[field] for p in v} for k, v in paths.items()}
        pvs, fold_acc = [], []
        for fold in range(p5.N_FOLDS):
            data = p5.build(fold, joints, norm, vel, L, bal, pel)
            prob = p5.train(model_type, data, fold, bal, rot, members)
            pv = p5.per_video_rows(data["val"][1].numpy(), prob, data["val"][2], fold)
            pvs.append(pv)
            fold_acc.append(pv.window_acc.mean())
        s = p5.scores(pd.concat(pvs, ignore_index=True))
        print(f"{name:22s} video-window {s['video_window_acc']:.3f} (folds +-{np.std(fold_acc):.3f}) | "
              f"video-vote {s['video_vote_acc']:.3f} | class-balanced {s['class_balanced']:.3f}", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "train": train}[sys.argv[1]]()
