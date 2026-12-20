# Customer Churn Prediction

A small machine learning project that predicts whether a telecom customer will leave the company (churn) or stay.

## Problem

Telecom companies lose money when customers leave. It is much cheaper to keep a customer than to find a new one. If we can spot customers who are likely to leave, the company can reach out to them early with offers or support.

## Dataset

- Telco Customer Churn dataset
- 7043 customers (rows)
- Each customer has details like gender, tenure, contract type, internet service, payment method, monthly charges and total charges
- Target column: `Churn` (Yes / No)

## Approach

1. Cleaned the data (fixed `TotalCharges`, handled missing values)
2. Converted text columns into numbers using one-hot encoding
3. Scaled the numeric columns
4. Trained three models and compared them
5. Chose the final model and tuned the decision threshold
6. Built a Streamlit app so anyone can test the model

**Why threshold 0.35 instead of 0.5?**
In churn prediction, missing a customer who will leave is worse than a false alarm. So I lowered the threshold to 0.35 to increase Recall and catch more churners. The trade-off is slightly lower Precision.

## Model Comparison

| Model | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|
| Logistic Regression (threshold 0.5) | 0.57 | 0.66 | 0.61 | 0.81 |
| Random Forest | 0.49 | - | - | 0.79 |
| XGBoost | 0.66 | 0.54 | - | 0.76 |
| **Logistic Regression (final, threshold 0.35)** | **0.71** | **0.54** | **0.62** | **0.77** |

## Final Result

Final model: **Logistic Regression** with threshold **0.35**

- Recall: 0.71
- Precision: 0.54
- F1 score: 0.62
- Accuracy: 0.77

The model catches about 71% of customers who actually churn.

## Live App

Try the app here: https://customer-churn-prediction-cwvwukyjagefd2hkd3g2vt.streamlit.app/

Enter customer details, click **Predict**, and the app shows the churn probability and a risk message.

You can also upload a CSV file for bulk prediction and download the results with churn probability for each customer.

## How to Run

1. Clone the repo
git clone https://github.com/us565011-cyber/customer-churn-prediction.git
cd customer-churn-prediction

2. Install the requirements
pip install -r requirements.txt

3. Run the app
streamlit run app.py

## Tech Used

Python, Pandas, Scikit-learn, Streamlit

## Files

- `app.py` - Streamlit app
- `model.pkl` - trained Logistic Regression model
- `scaler.pkl` - fitted scaler
- `columns.pkl` - list of 30 training columns
- `requirements.txt` - libraries needed
