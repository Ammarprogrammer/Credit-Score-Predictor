💳 Credit Score Prediction Using Machine Learning

📌 Project Overview
This project predicts whether a loan applicant will repay or default on their loan based on their financial and credit information. The goal is to assist financial institutions in assessing credit risk and making data-driven lending decisions.
Machine learning algorithms are applied to historical data to build a predictive model that classifies applicants as “Paid” or “Defaulted.”

🧠 Objective
To develop a credit scoring model that predicts an individual's creditworthiness using past financial data.

⚙️ Tech Stack
Language: Python
Libraries: pandas, NumPy, scikit-learn, seaborn, matplotlib
Algorithm: Logistic Regression

📂 Dataset Features
Column Name	Description
person_age	Age of the applicant (in years).
person_income	Annual income of the applicant.
person_home_ownership	Home ownership type (OWN, RENT, MORTGAGE).
person_emp_length	Years of employment.
loan_intent	Purpose of taking the loan (e.g., Education, Personal, Medical).
loan_grade	Credit grade (A–G) assigned to the loan.
loan_amnt	Amount of loan approved or requested.
loan_int_rate	Interest rate of the loan.
loan_percent_income	Ratio of loan amount to annual income.
cb_person_default_on_file	Previous default history (Y = Yes, N = No).
cb_person_cred_hist_length	Length of applicant’s credit history (years).
loan_status	Target variable (1 = Paid, 0 = Defaulted).

🧹 Data Preprocessing Steps
Handle missing and inconsistent data
Replaced OTHER home ownership with RENT.
Dropped rows where person_age > 70.
Filled missing interest rates with average (5).
Limited employment length to a maximum of 30 years.
Encoding categorical columns
cb_person_default_on_file → Label Encoding (Y/N → 1/0)
person_home_ownership, loan_intent, loan_grade → One-Hot Encoding
Feature scaling
Standardized all numeric features using StandardScaler for uniform model performance.
Train-Test Split
80% training data, 20% testing data.

🤖 Model Training
Used Logistic Regression to predict binary outcomes (Paid or Defaulted).
Evaluated model performance using:
Accuracy
Precision
Recall
F1-Score
Confusion Matrix

📊 Model Evaluation
After training, the model’s predictions were compared to actual loan outcomes:
print(classification_report(Y_test, y_pred))
sns.heatmap(confusion_matrix(Y_test, y_pred), annot=True, fmt='d', cmap='Blues')

This helps visualize true positives, false negatives, and overall accuracy.

🧍‍♂️ User Prediction (Runtime Input)
The model can take real-time user input for prediction, such as:
Enter your income: 60000  
Enter your home_ownership: RENT  
Enter number of years you have been employed: 5  
Enter purpose of loan: EDUCATION  
Enter credit grade: B  
Enter loan amount: 10000  
Enter interest rate: 5  
Enter ratio (loan_amnt/income): 0.16  
Enter if you defaulted before (Y/N): N  
Enter credit history length: 10


The system will output:
Prediction Result: The applicant is likely to be: ✅ PAID
or
Prediction Result: The applicant is likely to be: ❌ DEFAULTED

📈 Results
The logistic regression model achieved high precision and recall on the test dataset.
Provides an interpretable credit scoring model ideal for financial decision-making.
