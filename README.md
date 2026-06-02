# Bank Customer Churn Early-Warning System

AI Retention Platform is a Streamlit dashboard for bank customer churn prediction. It loads saved machine learning pipelines from `saved_models/` and turns churn probabilities into business-friendly risk levels, explanations, and retention actions.

## Features

- Overview dashboard with customer KPIs, churn distribution, churn drivers, and priority customer queue
- Interactive customer churn risk prediction form
- Model performance page with comparison table, ROC-AUC chart, confusion matrix, feature importance, and retention strategy cards
- Saved-model loading with no retraining inside the app

## Active Model Priority

The app selects the first available model in this order:

1. `gradient_boosting_+_smote.pkl`
2. `random_forest_+_smote_tuned.pkl`
3. `random_forest_+_smote.pkl`
4. `gradient_boosting.pkl`
5. `random_forest.pkl`
6. `logistic_regression.pkl`
7. `decision_tree.pkl`

## Run Locally

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Project Files

- `app.py` - product-style Streamlit interface
- `Customer Churn.ipynb` - model training and evaluation notebook
- `Churn_Modelling.csv` - customer churn dataset
- `saved_models/` - trained model pipelines used by the app
- `Bank Customer Churn Prediction.docx` - project report
