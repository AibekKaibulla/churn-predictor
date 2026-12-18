# Customer Churn Predictor

A Streamlit web app that predicts whether a mobile subscriber will leave the operator (churn) by month 12, based on their activity in the first 9 months.

**Live app:** [https://churn-predictor-29urvseytfexsljwqx9tqn.streamlit.app/]

## Model

| | |
|---|---|
| Dataset | [Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), UCI Machine Learning Repository: 3,150 customers, 13 features |
| Task | Binary classification: 1 = left, 0 = stayed (84.3% stayed, 15.7% left) |
| Model | `Pipeline(StandardScaler, KNeighborsClassifier(n_neighbors=5))` |
| Split | 80/20 stratified, `random_state=42` |
| Test results | Accuracy 0.95, F1 for churners 0.84, recall for churners 0.83 |
| Baseline | Logistic Regression, F1 for churners 0.56 |

The scaler is saved inside the pipeline, so the app passes raw input values straight to the model. The app loads `model.joblib` once and never retrains.

## How to use the app

1. Fill in the account details: complaint, account status, tariff plan, age group, subscription length and charge level.
2. Fill in the 9-month usage: seconds of calls, number of calls, failed calls, SMS, distinct numbers called and customer value.
3. Click **Predict**. The app shows **Likely to LEAVE** or **Likely to STAY**, and how many of the 5 most similar training customers left.

Age is not an input: in this dataset it is fixed by the age group (15, 25, 30, 45, 55), so the app fills it in.

### Example inputs

| Field | Customer who leaves | Customer who stays |
|---|---|---|
| Filed a complaint? | Yes | No |
| Account status | Non-active | Active |
| Tariff plan | Pay as you go | Pay as you go |
| Age group | 3 | 3 |
| Subscription length | 32 | 30 |
| Charge amount level | 0 | 0 |
| Seconds of calls | 1080 | 8810 |
| Number of calls | 45 | 109 |
| Failed calls | 26 | 6 |
| Number of SMS | 12 | 129 |
| Distinct numbers called | 14 | 40 |
| Customer value | 93 | 873 |
| **Prediction** | **Likely to LEAVE (5 of 5)** | **Likely to STAY (0 of 5)** |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Rebuild the model

`model.joblib` is already included. To retrain it from the dataset:

```bash
python train_model.py
```

Use the scikit-learn version pinned in `requirements.txt` (1.9.1), since a model saved with one version may not load in another.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `model.joblib` | Trained KNN pipeline |
| `requirements.txt` | Library versions |
| `train_model.py` | Trains and saves the model |
| `Customer Churn.csv` | Dataset used for training |

## Limitations

- The model is weakest on customers who leave without ever filing a complaint.
- The dataset has 300 exact duplicate rows and no customer ID, which may make test scores slightly optimistic.
- Usage is given as 9-month totals, so the model cannot see a customer's usage falling over time.
