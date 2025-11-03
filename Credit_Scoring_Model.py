import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report , confusion_matrix
import seaborn as sns

data = pd.read_csv('Machine Learning\credit_risk_dataset.csv')
# Convert OTHER to RENT for similarity
data['person_home_ownership'] = data['person_home_ownership'].replace({'OTHER': 'RENT'})
# drop those rows whose age is greater than 70.
data = data[data['person_age'] <= 70]
data = data.reset_index(drop=True)
#change all employment value which is greater than 30 to 30.
data['person_emp_length'] = data['person_emp_length'].apply(lambda x: 30 if x > 30 else x)
#fill all nan values with roundoff of mean value.
data['loan_int_rate'] = data['loan_int_rate'].fillna(5)
#fill all nan interest with mean.
data['person_emp_length'].fillna(data['person_emp_length'].mean(), inplace=True)

le = LabelEncoder()
data['cb_person_default_on_file'] = le.fit_transform(data['cb_person_default_on_file'])

data_person_home_ownership_encoded = pd.get_dummies(data['person_home_ownership'], prefix="person_home_ownership").astype(int)
data_loan_intent_encoded = pd.get_dummies(data['loan_intent'], prefix="loan_intent").astype(int)
data_loan_grade_encoded = pd.get_dummies(data['loan_grade'], prefix="loan_grade").astype(int)

features = pd.concat(
    [data_person_home_ownership_encoded, data_loan_intent_encoded, data_loan_grade_encoded, data[['person_income', 'person_emp_length'
    , 'loan_amnt', 'loan_int_rate', 'loan_percent_income', 'cb_person_default_on_file', 'cb_person_cred_hist_length']]],
    axis=1
)

Scaler = StandardScaler()
df_scaled = Scaler.fit_transform(features)

X = df_scaled
Y = data['loan_status']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y , test_size=0.2 , random_state=42)

model = LogisticRegression()
model.fit(X_train, Y_train)

y_pred = model.predict(X_test)

print('Classification report')
print(classification_report(Y_test,y_pred))

conf_matrix = confusion_matrix(Y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Defaulted', 'Paid'], yticklabels=['Defaulted', 'Paid'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion matrix')
plt.tight_layout()
plt.show()

import numpy as np

print("\n---- Predict Credit Status ----")

# Take input from user
person_income = float(input('Enter your income: '))
person_home_ownership = input('Enter home ownership (OWN/RENT/MORTGAGE): ').strip().upper()
person_emp_length = float(input('Enter employment length (in years): '))
loan_intent = input('Enter loan intent (EDUCATION/MEDICAL/PERSONAL/etc): ').strip().lower()
loan_grade = input('Enter loan grade (A-G): ').strip().upper()
loan_amnt = float(input('Enter loan amount: '))
loan_int_rate = float(input('Enter interest rate: '))
loan_percent_income = float(input('Enter loan_percent_income: '))
cb_person_default_on_file = input('Ever defaulted before (Y/N): ').strip().upper()
cb_person_cred_hist_length = float(input('Enter credit history length: '))

# Convert Y/N to 0/1 same as training
cb_person_default_on_file = 1 if cb_person_default_on_file == 'Y' else 0

# Create a temporary DataFrame for encoding
user_input = pd.DataFrame([{
    'person_home_ownership': person_home_ownership,
    'loan_intent': loan_intent,
    'loan_grade': loan_grade,
    'person_income': person_income,
    'person_emp_length': person_emp_length,
    'loan_amnt': loan_amnt,
    'loan_int_rate': loan_int_rate,
    'loan_percent_income': loan_percent_income,
    'cb_person_default_on_file': cb_person_default_on_file,
    'cb_person_cred_hist_length': cb_person_cred_hist_length
}])

# Apply same encoding as training
user_person_home_ownership_encoded = pd.get_dummies(user_input['person_home_ownership'], prefix="person_home_ownership").astype(int)
user_loan_intent_encoded = pd.get_dummies(user_input['loan_intent'], prefix="loan_intent").astype(int)
user_loan_grade_encoded = pd.get_dummies(user_input['loan_grade'], prefix="loan_grade").astype(int)

# Combine all columns
user_features = pd.concat(
    [user_person_home_ownership_encoded, user_loan_intent_encoded, user_loan_grade_encoded,
     user_input[['person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate',
                 'loan_percent_income', 'cb_person_default_on_file', 'cb_person_cred_hist_length']]],
    axis=1
)

# Align columns with training dataset
user_features = user_features.reindex(columns=features.columns, fill_value=0)

# Scale input data
user_scaled = Scaler.transform(user_features)

# Predict
prediction = model.predict(user_scaled)[0]

# Output result
result = '✅ PAID' if prediction == 1 else '❌ DEFAULTED'
print(f"\nPrediction Result: The applicant is likely to be: {result}")
