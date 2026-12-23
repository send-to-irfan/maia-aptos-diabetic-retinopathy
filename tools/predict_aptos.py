"""Offline inference for the APTOS 2019 late submission (Kaggle code competition, internet OFF).

Run it in a SECOND notebook that has two inputs attached:
  1. the competition data (aptos2019-blindness-detection)
  2. the output of the training notebook (folder `pack/` holding medimg/, configs/, outputs/ with best_f*.pt and metrics.json)

    python pack/tools/predict_aptos.py --pack /kaggle/input/<training-output>/pack \
        --data-root /kaggle/input/<competition> [--sanity 200] [--out /kaggle/working/submission.csv]

It rebuilds the model named in metrics.json (no downloads: pretrained=false), averages all fold models with
flip TTA, applies the thresholds that were tuned on the training folds' out-of-fold predictions, and writes
`id_code,diagnosis` (integers 0-4) for every row of test.csv. Nothing is tuned on test data.
"""
import argparse
import json
import sys
from pathlib import Path


def find_run_dir(pack: Path, name: str) -> Path:
    cands = [p.parent for p in pack.rglob("metrics.json") if p.parent.name == name]
    if not cands:
        raise SystemExit(f"No {name}/metrics.json under {pack}. Did the training notebook finish and get attached as an input?")
    return cands[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="folder with medimg/, configs/, config.yaml, outputs/")
    ap.add_argument("--data-root", required=True, help="competition folder with test.csv and test_images/")
    ap.add_argument("--run-name", default="10_aptos_diabetic_retinopathy")
    ap.add_argument("--out", default="/kaggle/working/submission.csv")
    ap.add_argument("--sanity", type=int, default=0, help="also score N TRAIN images (seen in training: pipeline check only)")
    ap.add_argument("--limit", type=int, default=0, help="only predict the first N test rows (debug)")
    a = ap.parse_args()

    pack = Path(a.pack)
    sys.path.insert(0, str(pack))
    import numpy as np
    import pandas as pd
    import torch

    from medimg.data import make_loader
    from medimg.metrics import qwk, to_grade
    from medimg.models import build_model
    from medimg.train import predict
    from medimg.utils import get_device, load_config

    run = find_run_dir(pack, a.run_name)
    m = json.load(open(run / "metrics.json"))
    thr = m["test"]["thresholds"]
    ckpts = sorted(run.glob("best_f*.pt"))
    if not ckpts:
        raise SystemExit(f"No best_f*.pt weights in {run}. The training notebook must keep the .pt files.")
    print(f"model={m['model']} img_size={m['img_size']} folds={len(ckpts)} thresholds={[round(t, 3) for t in thr]}")

    cfg = load_config(pack / "config.yaml", [f"model.name={m['model']}", f"data.img_size={m['img_size']}",
                                              "model.pretrained=false", "data.num_workers=2", "train.amp=true"])
    device = get_device()
    root = Path(a.data_root)

    def score(df):
        loader = make_loader(df, cfg, False)
        preds = []
        for c in ckpts:
            net = build_model(cfg, 1).to(device)
            net.load_state_dict(torch.load(c, map_location=device))
            preds.append(predict(net, loader, cfg, device))
            del net
        return np.mean(preds, 0)

    def frame(csv, folder, ids_only=True):
        df = pd.read_csv(root / csv)
        df["path"] = [str(root / folder / f"{i}.png") for i in df["id_code"]]
        df["y"] = df["diagnosis"].astype(float) if "diagnosis" in df else 0.0
        return df

    if a.sanity and (root / "train.csv").exists():
        tr = frame("train.csv", "train_images").sample(a.sanity, random_state=0).reset_index(drop=True)
        s = score(tr)
        print(f"SANITY (train images, seen in training, not a real score): QWK={qwk(tr['y'].values, s, thr):.4f}")

    te = frame("test.csv", "test_images")
    if a.limit:
        te = te.head(a.limit).reset_index(drop=True)
    pred = score(te)
    sub = pd.DataFrame({"id_code": te["id_code"], "diagnosis": to_grade(pred, thr).astype(int)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(sub)} rows")
    print("predicted grade counts:", sub["diagnosis"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
