# APTOS 2019: late submission, step by step

Goal: train a model on Kaggle, then submit its predictions to the (ended) APTOS 2019 competition as a **late submission**
and put the real score in your portfolio.

## What to expect (read first)
- A late submission gets a score from Kaggle but **no leaderboard rank and no medal**. Write it as "late submission, QWK X, unranked".
- The best private score in 2019 was about 0.936 QWK (from one secondary source). Your recipe (EfficientNet-B4, 384px, no 2015 external data) will probably land lower. That is fine: an honest, reproducible number is what counts.
- I could not confirm that Kaggle still shows a Submit button for this competition. **Step 0 checks this before you spend GPU time.**
- This pipeline has never run on real data. If a cell fails, paste the error and I will fix it.

## Step 0: check you can submit (2 minutes)
1. Log in to kaggle.com and open https://www.kaggle.com/c/aptos2019-blindness-detection
2. Click **Join Competition / I Understand and Accept** (rules). Phone verification may be asked.
3. Look for **Submit Predictions** or **Late Submission**. For a code competition it may say "Submit to competition" from a notebook.
   - Button present: continue.
   - No button: you can still train and publish the result as your own held-out QWK (cells 1-7). Tell me and we stop at Part 1.

## Part 1: train (notebook 1, Internet ON)
1. kaggle.com -> **Code -> New Notebook**.
2. Right side **Settings**: Accelerator **GPU T4 x2** (or P100), **Internet On**.
3. **Add Input** -> search `APTOS 2019 Blindness Detection` -> add the competition (Competitions tab).
4. Open `notebooks/kaggle_cells.md` in this repo. Paste each cell as its own cell and run in order:
   - Cell 1: clone and install. Must print `GPU: True`.
   - Cell 2: finds the data. Must print a `DATA ROOT:` path, not None.
   - Cell 3: smoke test (about 1 minute). Must finish without error.
   - Cell 4: ResNet50 baseline (your comparison). Note its QWK.
   - Cell 5: full model, 1 fold. **Note the time.** Send me the QWK and time.
   - Cell 6: full 5-fold run. If 1 fold took X minutes, expect about 5X. Kaggle sessions stop at 9 hours (GPU weekly quota is also limited, about 30 hours).
   - Cell 7: prints the QWK, writes `results_10.zip` (no weights) and `/kaggle/working/pack` (weights + code).
5. Do NOT Save & Run All after a long run (it retrains). Download `pack.zip` and `results_10.zip` from the Output panel, then create a private Kaggle Dataset `aptos-pack` from `pack.zip` (see kaggle_cells.md).
   Tip: for a long run, do cells 1, 2, 6, 7 only in the committed version (the smoke test and 1-fold cells are for checking).
6. From the version's **Output** tab download `results_10.zip`.

## Part 2: predict offline (notebook 2, Internet OFF)
1. **New Notebook**. Settings: GPU on, **Internet Off**.
2. **Add Input**:
   - the APTOS competition data,
   - your `aptos-pack` dataset (Add Input -> Your Datasets).
3. Paste cells A-D from `notebooks/kaggle_cells.md` and run:
   - Cell A prints `PACK:` and `DATA:` paths and the timm version.
   - Cell B only if timm is older than 0.9.
   - Cell C runs prediction. It prints a sanity QWK on 200 training images (expect about 0.9 or higher; it is pipeline check only, not a real score). If it is near 0, stop and send me the output.
   - Cell D must show 1,928 rows (about) and columns `id_code,diagnosis`, with values 0-4.
4. **Save Version -> Save & Run All**. Open the finished version -> Output -> `submission.csv`.

## Part 3: submit
- Competition page -> **Submit Predictions** (or the "Submit to competition" option on the saved notebook version). Choose the notebook 2 version.
- Kaggle scores it in a few minutes. Look for **Private Score** and **Public Score** (QWK). Take a screenshot.
- Submission limit is a few per day, so do not waste them.

## Part 4: put it in your repo and portfolio
1. Unzip `results_10.zip` into `results/` of this repo.
2. `python tools/update_readme.py`
3. In the portfolio repo: `python tools/build_portfolio.py`, then commit and push.
4. In the README add one honest line: "Late submission to APTOS 2019: private QWK X.XXX (unranked; competition closed)". Do not call it a leaderboard rank.

## If you want a higher score (after the first real result)
Only change things judged by validation QWK, never by the Kaggle score.
1. `--set data.img_size=512` (slower, often +0.01).
2. More epochs (`train.epochs=30`).
3. Ensemble a second backbone (train once more with another `model.name`, then average).
4. Pretraining on the 2015 EyePACS data (biggest gain, needs library changes and a lot of GPU time; ask me only if the first score is promising).

## Common problems
| Symptom | Fix |
|---|---|
| `DATA ROOT: None` | competition not added or rules not accepted |
| `GPU: False` | Settings -> Accelerator -> GPU, restart |
| Cell A cannot find `pack` | notebook 1 was not committed ("Save & Run All"), or not added as input |
| timm model name error offline | run Cell B |
| Out of memory | `--set train.batch_size=8` |
| Session hits time limit | run folds fewer: `--set train.folds=3` |
