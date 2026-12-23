# Run on Kaggle (APTOS 2019, QWK)

Before you start: on kaggle.com open the competition `aptos2019-blindness-detection` and click **Join / Accept rules**.
In your notebook: Settings -> Accelerator **GPU T4**, Internet **On**, then **Add Input** -> search "APTOS 2019 Blindness Detection" -> add the competition data.

## Cell 1: clone and install
```
%cd /kaggle/working
!rm -rf maia-aptos-diabetic-retinopathy outputs
!git clone https://github.com/send-to-irfan/maia-aptos-diabetic-retinopathy.git
%cd /kaggle/working/maia-aptos-diabetic-retinopathy
!pip install -q -U timm albumentations grad-cam segmentation-models-pytorch
import torch
print("GPU:", torch.cuda.is_available())
```

## Cell 2: find the data folder (must contain train.csv and train_images)
```
import os
root = None
for dp, dn, fn in os.walk("/kaggle/input"):
    if "train.csv" in fn and "train_images" in dn:
        root = dp
        break
print("DATA ROOT:", root)
assert root, "APTOS data not attached or rules not accepted"
```

## Cell 3: smoke test (about 1 minute)
```
!python -m medimg.run --config config.yaml --data-root "{root}" --smoke
```

## Cell 4: baseline (ResNet50, 1 fold)
```
!python -m medimg.run --config config.yaml --data-root "{root}" --baseline
```

## Cell 5: full model, 1 fold first (to measure the time)
```
!python -m medimg.run --config config.yaml --data-root "{root}" --set train.folds=1
```
If one fold finishes comfortably, run the real recipe (5 folds) in a new session with Cell 6.

## Cell 6: full recipe (5-fold ensemble)
```
!python -m medimg.run --config config.yaml --data-root "{root}"
```

## Cell 7: check and zip
```
import glob, json, os, shutil
for p in sorted(glob.glob("outputs/*/metrics.json")):
    m = json.load(open(p))
    t = {k: round(v, 4) for k, v in m["test"].items() if isinstance(v, float)}
    print(os.path.basename(os.path.dirname(p)), "|", m.get("model"), "|", m["n_test"], "test images |", t)
for pt in glob.glob("outputs/*/*.pt"):
    os.remove(pt)
shutil.make_archive("/kaggle/working/results_10", "zip", "outputs")
```
Test set should be about 15% of 3,662 images (about 550). Report the QWK in `metrics.json`.
