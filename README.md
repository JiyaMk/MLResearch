## Mental Health Detection from Reddit Text (Classical ML Baselines)

### Setup
1) Create a virtual environment and install dependencies:
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --only-binary=:all: -r requirements.txt
```

### Data
Place labelled CSVs in `Original Reddit Data/Labelled Data/` (already present). CSVs must include `selftext` (or `text`/`body`) and `Label` columns. Labels are auto-normalized (case/spacing variants merged).

### Quick test (single holdout split)
```bash
python -m src.mental_health.main --data "Original Reddit Data/Labelled Data" --out results --test_size 0.2 --seed 42 --mode holdout
```
- Outputs: `results/comparison.csv`, `results/report_*.csv`, `results/confusion_*.csv`

### Paper-ready evaluation (5-fold CV)
```bash
python -m src.mental_health.main --data "Original Reddit Data/Labelled Data" --out results --mode cv --seed 42
```
- Saves `results/cv_results.csv` with mean±std per model (macro‑F1, accuracy)
- Report macro‑F1 mean±std in your paper

### Light hyperparameter tuning (LR / LinearSVM)
```bash
python -m src.mental_health.main --data "Original Reddit Data/Labelled Data" --out results --mode tune --seed 42
```
- Saves `results/tune_lr_svm.csv` (analyzer, n‑grams, C) ranked by CV macro‑F1
- Take top config and rerun holdout/CV for final reporting

### What is happening
- Load labelled posts → clean text (remove URLs/mentions/subs/emojis, normalize case/spacing)
- Convert text to TF‑IDF n‑grams (default: character 3–5, robust for noisy social text)
- Train models: Logistic Regression, Linear SVM, Multinomial NB, Random Forest, XGBoost
- Evaluate:
  - Holdout: single stratified split; per‑class reports and confusion matrices
  - CV: 5 stratified folds; aggregate mean±std macro‑F1 and accuracy

### Interpreting results
- Prefer macro‑F1 to reflect balanced performance across classes
- Inspect `report_*.csv` per class; use `confusion_*.csv` for error analysis
- Try word n‑grams (`features.py`), or combine char+word by ensembling

### Reproducibility
- Use fixed seed (42) and document versions from `requirements.txt`
