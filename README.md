# Diabetic Retinopathy Grading (APTOS 2019, QWK)

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-aptos-diabetic-retinopathy/blob/main/notebooks/train_colab.ipynb)

**Modality:** Retinal fundus
**Dataset:** [aptos2019-blindness-detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
**Task:** regression

5-grade DR severity as ordinal regression scored by quadratic weighted kappa. A real Kaggle competition with a public leaderboard.

## What this project tries to beat
Strong entries used ensembles of high-resolution EfficientNets with regression and threshold optimisation. This config follows that recipe at Colab scale. Accept the competition rules on Kaggle first.

## Method
- Backbone: `tf_efficientnet_b4.ns_jft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

## Results (held-out test split)
<!-- RESULTS -->
_not run yet_
<!-- /RESULTS -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/csv --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- Pretrain on EyePACS/Messidor
- Optimised thresholds
- 5-fold ensemble
- Late submission to the leaderboard

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/maia-portfolio/).
