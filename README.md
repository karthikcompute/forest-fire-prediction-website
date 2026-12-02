# Forest Fire Weather Index (FWI) Prediction

A machine learning project that predicts the **Fire Weather Index (FWI)** from weather readings and fire-danger indices, served through a Flask web app. It covers data cleaning, EDA, feature selection, a comparison of regularised regression models, and a simple web form for predictions.

## Dataset
The Algerian Forest Fires dataset (`notebooks/Algerian_forest_fires_dataset_UPDATE.csv`): daily records from two regions of Algeria, Bejaia and Sidi Bel-Abbes, covering June to September 2012. After cleaning there are **243 records**.

| Column | Meaning |
|---|---|
| Temperature, RH, Ws, Rain | Temperature, relative humidity, wind speed, rainfall |
| FFMC, DMC, DC | Fine Fuel, Duff and Drought Moisture Codes |
| ISI, BUI | Initial Spread Index, Buildup Index |
| FWI | Fire Weather Index (**target**) |
| Classes, Region | Fire / no fire, and region (0 = Bejaia, 1 = Sidi Bel-Abbes) |

## Approach
1. **Cleaning:** the file holds two regional tables stacked together, so I removed the extra header rows and missing values, fixed column names and data types, and added a `Region` column.
2. **EDA:** correlation heatmaps and distributions (`notebooks/`).
3. **Feature selection:** dropped features with correlation above 0.85 (`BUI` and `DC`) to reduce multicollinearity.
4. **Modelling:** 75/25 train/test split (182 / 61 records), standardised features, and compared Linear, Lasso, Ridge and ElasticNet regression, including cross-validated versions (5-fold).
5. **Deployment-ready app:** the Ridge model and scaler are saved with pickle and loaded by a Flask app.

## Results
Model comparison on the 61-record test set (`notebooks/Model_Training.ipynb`):

| Model | MAE | R² |
|---|---|---|
| Linear Regression | 0.580 | 0.984 |
| Lasso | 1.133 | 0.949 |
| LassoCV (cv=5) | 0.633 | 0.982 |
| **Ridge** | 0.599 | 0.983 |
| RidgeCV (cv=5) | 0.599 | 0.983 |
| ElasticNet | 1.856 | 0.876 |
| ElasticNetCV (cv=5) | 0.673 | 0.980 |

The app serves a **Ridge** model trained on the 9 inputs in its form (`train_ridge.py`): **MAE 0.56, R² 0.984** on the same test split.

> FWI is calculated from other indices in the dataset (FFMC, DMC, DC, ISI, BUI), so a high R² is expected: the model is largely learning that relationship. This is a learning project, not an operational fire-risk system.

## Run locally
```bash
git clone https://github.com/karthikcompute/forest-fire-prediction-website.git
cd forest-fire-prediction-website
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python application.py
```
Then open **http://127.0.0.1:5000/predictdata**, enter the weather values and click Predict.

To retrain the model and regenerate `models/ridge.pkl` and `models/scaler.pkl`:
```bash
python train_ridge.py
```

## Repository structure
| Path | Purpose |
|---|---|
| `application.py` | Flask app (`/` home page, `/predictdata` prediction form) |
| `templates/` | HTML pages |
| `models/` | Saved Ridge model and scaler |
| `train_ridge.py` | Retrains the final model and prints test scores |
| `notebooks/` | Dataset, EDA and model-comparison notebooks |
| `.ebextensions/` | AWS Elastic Beanstalk configuration |

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Flask, HTML

## Next steps
- Host the app online and add a screenshot to this README.
- Try tree-based models and report cross-validated scores on the full dataset.

---
Built by [Karthik T](https://www.linkedin.com/in/karthik-t-932564369/)
