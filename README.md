# Loan Approval Prediction (Machine Learning)

## Project Overview
This project predicts whether a loan will be approved or rejected using Machine Learning.  
It uses applicant financial and personal details to make predictions.

## Problem
Manual loan approval takes time and can be inconsistent.  
This model helps automate the decision using past loan data.

## Dataset
The dataset contains applicant details such as:
- Income
- Credit history
- Employment
- Loan amount
- Other financial information

Target:
- Loan Approved or Rejected

## Data Preprocessing
- Handled missing values
- Separated numerical and categorical columns
- StandardScaler for numerical features
- OneHotEncoder for categorical features
- Used ColumnTransformer inside a pipeline

## Model Used
XGBoost Classifier

Why XGBoost:
- Handles structured data well
- Performs well on classification tasks
- Works effectively with imbalanced datasets

## Model Performance
Accuracy: 0.91

Confusion Matrix:
[[6364, 626],
 [167, 1843]]

Precision: 0.75  
Recall: 0.92  
F1 Score: 0.82  

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Joblib
- Streamlit (for deployment)

## Model Pipeline
Full pipeline includes:
- Preprocessing
- Encoding
- Scaling
- Model training

Model saved as:
loan_pipeline.pkl

## How to Run
Clone the repository:
git clone https://github.com/Nikhil7795/Loan-Approval-Prediction.git

Install dependencies:
pip install -r requirements.txt  

Run Streamlit app:
streamlit run app.py  

## What I Learned
- Building ML pipelines
- Feature preprocessing
- Handling categorical data
- Model evaluation using multiple metrics
- Training XGBoost model
- Saving and loading pipeline using joblib

## Future Improvements
- Hyperparameter tuning
- Model explainability (SHAP)
- Cloud deployment

## Author
Nikhil Sharma  
Entry Level Machine Learning Engineer
