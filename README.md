 pip install pandas scikit-learn numpy
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Load the data
# Assuming the data is in a CSV file named 'customer_data.csv'
# The target column should be 'Churn', where 1 means the customer churned, 0 means they did not.
data = pd.read_csv('customer_churn.csv')

# Display the first few rows of the data
print(data.head())

Names   Age  Total_Purchase  Account_Manager  Years  Num_Sites  \
0  Cameron Williams  42.0        11066.80                0   7.22        8.0   
1     Kevin Mueller  41.0        11916.22                0   6.50       11.0   
2       Eric Lozano  38.0        12884.75                0   6.67       12.0   
3     Phillip White  42.0         8010.76                0   6.71       10.0   
4    Cynthia Norton  37.0         9191.58                0   5.56        9.0   

          Onboard_date                                           Location  \
0  2013-08-30 07:00:40      10265 Elizabeth Mission Barkerburgh, AK 89518   
1  2013-08-13 00:38:46  6157 Frank Gardens Suite 019 Carloshaven, RI 1...   
2  2016-06-29 06:20:07             1331 Keith Court Alyssahaven, DE 90114   
3  2014-04-22 12:43:12       13120 Daniel Mount Angelabury, WY 30645-4695   
4  2016-01-19 15:31:15                765 Tricia Row Karenshire, MH 71730   

                       Company  Churn  
0                   Harvey LLC      1  
1                   Wilson PLC      1  
2  Miller, Johnson and Wallace      1  
3                    Smith Inc      1  
4                   Love-Jones      1  

# Preprocess the data
# Assuming 'Churn' is the target column and other columns are features.
# You might need to encode categorical variables and handle missing data based on your dataset.

# Separate features and target variable
X = data.drop(columns=['Churn'])
y = data['Churn']

# One-hot encoding of categorical variables (if any)
X = pd.get_dummies(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Train a Logistic Regression model
logistic_model = LogisticRegression()
logistic_model.fit(X_train, y_train)


# Predict on the test set
y_pred_logistic = logistic_model.predict(X_test)
# Evaluate Logistic Regression model
print("Logistic Regression Model")
print("Accuracy:", accuracy_score(y_test, y_pred_logistic))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_logistic))
print("Classification Report:\n", classification_report(y_test, y_pred_logistic))

Logistic Regression Model
Accuracy: 0.8222222222222222
Confusion Matrix:
 [[148   0]
 [ 32   0]]
Classification Report:
               precision    recall  f1-score   support

           0       0.82      1.00      0.90       148
           1       0.00      0.00      0.00        32

    accuracy                           0.82       180
   macro avg       0.41      0.50      0.45       180
weighted avg       0.68      0.82      0.74       180

/usr/local/lib/python3.10/dist-packages/sklearn/metrics/_classification.py:1531: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.10/dist-packages/sklearn/metrics/_classification.py:1531: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.10/dist-packages/sklearn/metrics/_classification.py:1531: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))

  #Train a Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

  RandomForestClassifier?i
RandomForestClassifier(random_state=42)

# Predict on the test set
y_pred_rf = rf_model.predict(X_test)

# Evaluate Random Forest model
print("\nRandom Forest Model")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf))
Random Forest Model
Accuracy: 0.8222222222222222
Confusion Matrix:
 [[148   0]
 [ 32   0]]
Classification Report:
               precision    recall  f1-score   support

           0       0.82      1.00      0.90       148
           1       0.00      0.00      0.00        32

    accuracy                           0.82       180
   macro avg       0.41      0.50      0.45       180
weighted avg       0.68      0.82      0.74       180

/usr/local/lib/python3.10/dist-packages/sklearn/metrics/_classification.py:1531: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.10/dist-packages/sklearn/metrics/_classification.py:1531: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))
/usr/local/lib/python3.10/dist-packages/sklearn/metrics/_classification.py:1531: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))

  # Predict probabilities of churn for the Random Forest model
y_proba_rf = rf_model.predict_proba(X_test)[:, 1]

# Flag customers at risk (e.g., probability > 0.5)
threshold = 0.5
at_risk_customers = X_test[y_proba_rf > threshold]

print(f"\nNumber of customers at risk of churning: {len(at_risk_customers)}")

Number of customers at risk of churning: 0
