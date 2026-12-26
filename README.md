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

<!-- METHOD -->
## Methodology and experimental setup
- **Data splitting.** All images are pooled, then a fixed **15% test set** is held out with seed 42 and never used to choose a model. The split is **stratified by label** and made at image level (these datasets have no patient ids, so slices or images from one patient can fall on both sides). Training uses 5-fold cross-validation on the remaining 85%; the 5 fold models are averaged for the test prediction. In the published run this gave 3112 training/validation images and 550 test images.

- **Methodology.** `tf_efficientnet_b4.ns_jft_in1k` (timm, pretrained), input 384 px, Ben Graham colour normalisation. Fine-tuned end to end with AdamW, linear warm-up then cosine decay, mixed precision, gradient clipping, EMA weights and flip test-time augmentation. Augmentation: hflip, vflip, brightness_contrast, rotation up to 180 degrees.

- **Experimental setup** (seed 42, one run per configuration):

| setting | ours | baseline |
|---|---|---|
| backbone | tf_efficientnet_b4.ns_jft_in1k | resnet50.a1_in1k |
| image size | 384 | 384 |
| max epochs (early-stop patience) | 20 (8) | 10 (8) |
| batch size | 16 | 16 |
| learning rate / weight decay | 0.0003 / 0.01 | 0.0003 / 0.01 |
| optimizer | AdamW | AdamW |
| loss | SmoothL1 on the grade (ordinal regression, thresholds tuned on validation data) | SmoothL1 |
| folds | 5 | 1 |
| mixup / EMA / TTA | 0 / 0.999 / on | 0 / 0 / off |

- **Evaluation metrics.** Quadratic weighted kappa (QWK, the competition metric), accuracy and mean absolute error. Thresholds are tuned on out-of-fold validation predictions, never on the test set.

- **Baseline comparison.** Same split, plain ResNet recipe: QWK 0.8954; this recipe: 0.9108, which is **higher** (550 test images). The two recipes also differ in epochs, folds and augmentation, so this is a comparison of recipes, not of backbones alone.

- **Explainability.** No Grad-CAM figure was produced for this run (not saved with the published results).

- **Limitations.** One seed and one held-out split, so small differences are within noise. No external test set. See the notes under the results table for caveats specific to this run.

- **Future work.** Pretrain on EyePACS/Messidor; Optimised thresholds; 5-fold ensemble; Late submission to the leaderboard.
<!-- /METHOD -->

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50.a1_in1k | accuracy=0.7582, qwk=0.8954 |
| **ours** | tf_efficientnet_b4.ns_jft_in1k | accuracy=0.8145, qwk=0.9108 |

![confusion.png](results/10_aptos_diabetic_retinopathy/confusion.png)
![curves.png](results/10_aptos_diabetic_retinopathy/curves.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 550 images, a fixed stratified 15% hold-out of the 3,662 labelled images in the public `train.csv` (seed 42). **This is not the competition's hidden test set, so the QWK is not comparable to leaderboard scores.** The ensemble (5 folds, EfficientNet-B4, 384 px, 20 epochs) beats the ResNet50 baseline (1 fold, 10 epochs) by about 0.015 QWK and 5.6 points of accuracy; part of that gain comes from the longer schedule and the ensemble, not only the backbone. The confusion matrix shows where it is weak: the rare severe grades are often confused with their neighbours (grade 3: 6 of 29 correct, grade 4: 20 of 44), while grade 0 is almost perfect (264 of 271). Grad-CAM was not saved for this run.
<!-- /NOTES -->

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

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
