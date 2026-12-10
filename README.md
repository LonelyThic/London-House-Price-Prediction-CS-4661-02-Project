# London House Price Prediction

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**CS4661 – Introduction to Data Science · Group Project · Cal State LA · Fall 2026**

Predicting the sale price of London homes with machine learning, based on the Kaggle competition
[London House Price Prediction: Advanced Techniques](https://www.kaggle.com/competitions/london-house-price-prediction-advanced-techniques).
We compare five algorithms on the competition metric, **Mean Absolute Error (MAE)**, and with
**ROC curves and AUC** on a high-value-sale version of the task.

📄 [Final report (PDF)](docs/London_House_Price_Report.pdf) · 📊 [Slides (PowerPoint)](docs/London_House_Price_Slides.pptx)

---

## Results

Every model is trained on sales from **1995–2022** and scored on **all 33,409 sales from 2023**,
using the same features: property, location and date columns plus leak-free previous-sale features.

| Algorithm | Validation MAE | R² (log price) | Median % error | AUC | Accuracy |
|-----------|---------------:|---------------:|---------------:|----:|---------:|
| **Gradient boosting (final model)** | **£198,446** | **0.781** | **11.6%** | **0.966** | **90.1%** |
| Random forest | £205,751 | 0.773 | 11.7% | 0.964 | 89.9% |
| K-nearest neighbors | £235,404 | 0.725 | 14.4% | 0.947 | 87.5% |
| Decision tree | £239,636 | 0.718 | 15.0% | 0.942 | 87.7% |
| Ridge / logistic regression | £319,421 | 0.575 | 28.0% | 0.947 | 85.7% |
| Median price by outcode + type (baseline) | £342,975 | 0.531 | 23.0% | – | – |

AUC and accuracy come from training each algorithm as a classifier for "is the sale at or above £580,000"
(the median 2022 training price). Logistic regression replaces ridge regression for that task.

<p align="center">
  <img src="reports/final/figures/regression_mae.png" width="49%" alt="Validation MAE by algorithm">
  <img src="reports/final/figures/roc_curves.png" width="40%" alt="ROC curves for the five classifiers">
</p>

### Key findings

- **Gradient boosting is the most accurate algorithm** on both MAE and AUC, with the random forest a close second.
- **A home's own sale history matters.** Adding its previous sale price, adjusted with a London price index,
  lowered MAE by about £12k. That is far more than the £1–2k that random seeds alone change the score.
- **Location and size drive prices most.** Shuffling the postcode district raises MAE by £155k and floor area by £148k
  (permutation importance).
- **Errors concentrate at the extremes.** Homes over £2m are 6.1% of sales but 46% of the total error.
- **Some ideas did not help.** Data cleaning and four extra features each changed MAE by less than seed noise,
  so the final model leaves them out.

<p align="center">
  <img src="reports/final/figures/feature_importance.png" width="49%" alt="Permutation feature importance">
  <img src="reports/final/figures/error_by_price_band.png" width="49%" alt="Error by sale price band">
</p>

## Team

| Name | Role | Responsibilities |
|------|------|------------------|
| Steven Yang | Team lead · modeling | Repository and workflow, time-based validation, baselines, previous-sale features and price index, five-algorithm comparison with ROC/AUC, Kaggle submission |
| Herlyn Dsouza | Data cleaning & analysis | Label standardization, missing values, rare-tenure and extreme-price experiments, correlation analysis, unit tests, code review |
| Danielle Garcia | Feature engineering | Distance to central London, floor area per bedroom, historical outcode average price, seasonal month features |
| Jesse Saroca | Visualization | Figures summarizing the feature experiments |

## Repository Structure

```
London-House-Price-Prediction-CS-4661-02-Project/
├── src/                       Shared code used by everyone
│   ├── data.py                  load_train(), load_test(), time_split()
│   ├── features.py              leak-free previous-sale features + London price index
│   ├── baseline.py              median and gradient-boosting baselines
│   ├── models.py                five-algorithm comparison (MAE, R², ROC/AUC, importance)
│   └── submission.py            trains the final model and writes the Kaggle file
├── contributions/             Each member's scripts, notebooks, notes and figures
│   ├── steven/                  baselines, previous-sale features, seed check
│   ├── herlyn/                  data cleaning experiments and unit tests
│   ├── danielle/                feature engineering experiments
│   └── jesse/                   feature result visualizations
├── reports/final/             Final result tables and figures (from src/models.py)
├── docs/                      Final report (PDF) and slides (PowerPoint)
├── data/                      Kaggle CSV files go here (not committed)
├── submissions/               submission.csv (not committed)
├── requirements.txt
└── README.md
```

Each folder under `contributions/` has a `START_HERE.txt` describing its files and results.

## Setup

Requires **Python 3.11 or newer** (check with `python --version`).

```bash
git clone https://github.com/LonelyThic/London-House-Price-Prediction-CS-4661-02-Project.git
cd London-House-Price-Prediction-CS-4661-02-Project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

<details>
<summary>Windows troubleshooting</summary>

- **"Running scripts is disabled on this system"** when activating: run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.
- **"An Application Control policy has blocked this file"**: Windows Smart App Control is blocking the installed
  packages. Turn it off in Windows Security → App & browser control, or use GitHub Codespaces.
- In VS Code, choose the `.venv` interpreter with **Ctrl+Shift+P → Python: Select Interpreter**.

</details>

## Getting the Data

The data is **not** stored in this repo (Kaggle's rules do not allow redistributing it). Download it from the
[competition page](https://www.kaggle.com/competitions/london-house-price-prediction-advanced-techniques/data)
after accepting the rules, or with the Kaggle CLI:

```bash
kaggle competitions download -c london-house-price-prediction-advanced-techniques -p data
unzip data/london-house-price-prediction-advanced-techniques.zip -d data
```

You should end up with:

| File | Rows | Notes |
|------|------|-------|
| `data/train.csv` | 266,325 | Sales from 1995–2023, includes `price` |
| `data/test.csv` | 16,547 | Sales from 2024, no `price` |
| `data/sample_submission.csv` | 16,547 | Kaggle submission format |

## Reproducing the Results

Run these from the repository root:

| Command | What it produces | Time |
|---------|------------------|------|
| `python -m src.models --feature-check` | Five-algorithm comparison, ROC curves, AUC, feature importance, error analysis → `reports/final/` | ~5–15 min |
| `python -m src.submission` | Final model trained on 1995–2023, `submissions/submission.csv` | ~3 min |
| `python -m src.baseline` | Median, gradient-boosting and previous-sale baselines | ~2 min |
| `python -m contributions.steven.baseline_review` | Previous-sale feature review and seed check | ~5–10 min |
| `python -m contributions.herlyn.cleaning_review` | Data cleaning experiments | ~5–10 min |
| `python -m contributions.danielle.feature_review` | Feature engineering tests | ~5 min |
| `python -m unittest discover -s contributions/herlyn/tests` | Unit tests for the data cleaner | seconds |

Notebooks in each `contributions/<name>/notebooks/` folder run from inside the repository with **Run All**.

## Method

- **Validation:** the Kaggle test set contains only 2024 sales, so models are trained on earlier sales and
  validated on the most recent full year (2023). A random split would let models learn from future prices.
- **Previous-sale features:** each sale gets the property's most recent sale from an earlier month, that price
  adjusted by a London price index built only from past training months, and the months since that sale.
  An automated check confirms no leakage in training, validation or test rows.
- **Target:** prices range from £10,000 to £100 million, so regression models predict log(price).
- **Noise check:** key models are refit with three random seeds (42, 1, 7). Differences under about £2k are
  treated as noise rather than improvements.

## Academic Integrity

All code, analysis and writing in this repository is the team's original work. No code was copied from
Kaggle notebooks or other public solutions.

## Reference

Jake Wright. *London House Price Prediction: Advanced Techniques.* Kaggle, 2024.
https://www.kaggle.com/competitions/london-house-price-prediction-advanced-techniques

## License

[MIT](LICENSE)