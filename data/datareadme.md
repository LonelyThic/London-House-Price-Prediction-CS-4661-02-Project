# Data

This folder holds the Kaggle competition files. They are **not committed to Git**:
the data belongs to the competition, and `train.csv` alone is about 40 MB.
Only this README is tracked.

## Get the data

1. Join the competition on Kaggle:
   [London House Price Prediction: Advanced Techniques](https://www.kaggle.com/competitions/london-house-price-prediction-advanced-techniques)
2. Download the files, either from the competition's **Data** tab or with the Kaggle CLI:

   ```bash
   kaggle competitions download -c london-house-price-prediction-advanced-techniques -p data
   ```

3. Unzip so the CSV files sit **directly in this folder**, not in a subfolder:

   ```bash
   unzip data/london-house-price-prediction-advanced-techniques.zip -d data
   ```

   On Windows (PowerShell):

   ```powershell
   Expand-Archive data\london-house-price-prediction-advanced-techniques.zip -DestinationPath data
   ```

The code reads `data/train.csv`, `data/test.csv` and `data/sample_submission.csv`
(see `src/data.py`). If the files end up in a subfolder such as `data/download/`,
move them up one level or you will get `FileNotFoundError: ...data\train.csv`.
The folder name must be lowercase `data` on Mac and Linux; Windows ignores case.

Expected layout:

```
data/
├── datareadme.md
├── train.csv
├── test.csv
└── sample_submission.csv
```

## Files

| File | Rows | Contents |
|---|---|---|
| `train.csv` | 266,325 | London sales from 1995 to 2023, with `price` |
| `test.csv` | 16,547 | London sales from 2024, `price` hidden |
| `sample_submission.csv` | 16,547 | Kaggle submission format: `ID`, `price` |

## Columns

| Column | Description |
|---|---|
| `ID` | Unique sale ID, used in the submission |
| `fullAddress`, `postcode` | Property address (used only to match repeat sales of the same home) |
| `country` | Always England |
| `outcode` | Postcode district, e.g. `SW1A` (167 in the data) |
| `latitude`, `longitude` | Property location |
| `bedrooms`, `bathrooms`, `livingRooms` | Room counts |
| `floorAreaSqM` | Floor area in square metres |
| `tenure` | Freehold, leasehold, etc. |
| `propertyType` | Flat, terraced, semi-detached, etc. (19 labels) |
| `currentEnergyRating` | Energy rating A–G |
| `sale_month`, `sale_year` | When the property sold |
| `price` | Sale price in £ (train only); the prediction target |

## Notes

- **Prices are skewed:** £10,000 to £100,000,000, median £385,000. All models predict `log(price)`.
- **Missing values:** location and date are never missing. In pre-2023 training rows the most
  often missing are energy rating (52,565 rows), bathrooms (42,175) and living rooms (31,809).
- **Time split:** models train on 1995–2022 and validate on all 2023 sales, because the test set is all 2024.
- **Privacy:** the files contain real addresses. Use them only inside this project, and don't
  copy rows into issues, pull requests, slides or the report.