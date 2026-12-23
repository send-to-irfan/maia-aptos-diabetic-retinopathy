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

## Cell 7: check, zip results, and pack weights for the late submission
```
import glob, json, os, shutil, zipfile
for p in sorted(glob.glob("outputs/*/metrics.json")):
    m = json.load(open(p))
    t = {k: round(v, 4) for k, v in m["test"].items() if isinstance(v, float)}
    print(os.path.basename(os.path.dirname(p)), "|", m.get("model"), "|", m["n_test"], "test images |", t)

# 1) results zip WITHOUT weights (this is what goes into results/ on GitHub)
with zipfile.ZipFile("/kaggle/working/results_10.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob("outputs/**/*", recursive=True):
        if os.path.isfile(f) and not f.endswith(".pt"):
            z.write(f, os.path.relpath(f, "outputs"))

# 2) pack = weights + code + thresholds, for the offline inference notebook
pack = "/kaggle/working/pack"
shutil.rmtree(pack, ignore_errors=True)
shutil.copytree("outputs", f"{pack}/outputs")
for d in ["medimg", "configs", "tools"]:
    shutil.copytree(d, f"{pack}/{d}", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copy("config.yaml", f"{pack}/config.yaml")
!pip download --no-deps -q timm -d {pack}/wheels
```
Test set should be about 15% of 3,662 images (about 550). The score to report is the QWK in `metrics.json`.
Run **Save Version -> Save & Run All** so `/kaggle/working/pack` is stored as the notebook output.

---

# Late submission (second notebook, Internet OFF)

A late submission is scored on the competition's hidden test set, but it does not appear on the leaderboard or earn medals.
I could not confirm Kaggle's exact late-submission wording for this ended code competition: check the Submit button on the competition page.

New notebook, Settings: GPU T4, **Internet Off**. Add Input: (1) the competition data, (2) the **output of the training notebook** (Add Input -> Notebook Output Files).

## Cell A: locate the inputs
```
import glob, os
pack = os.path.dirname(glob.glob("/kaggle/input/**/pack/config.yaml", recursive=True)[0])
data = os.path.dirname(glob.glob("/kaggle/input/**/test.csv", recursive=True)[0])
print("PACK:", pack)
print("DATA:", data)
import timm; print("timm", timm.__version__)
```

## Cell B (only if timm is older than 0.9): install the packed wheel offline
```
!pip install --no-index --no-deps {pack}/wheels/timm*.whl
```

## Cell C: predict (also prints a pipeline sanity check on 200 training images)
```
!python {pack}/tools/predict_aptos.py --pack {pack} --data-root {data} --sanity 200
```
The sanity QWK is computed on images the model saw in training, so it only proves the pipeline works (it should be high, about 0.9 or more). If it is near 0, stop and send me the output.

## Cell D: check the file
```
import pandas as pd
s = pd.read_csv("/kaggle/working/submission.csv")
print(s.shape, s.columns.tolist()); print(s.head()); print(s["diagnosis"].value_counts().sort_index())
```
Then **Save Version -> Save & Run All**, open the finished version, and submit its `submission.csv` from the competition page.
