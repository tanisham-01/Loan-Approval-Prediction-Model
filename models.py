import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
df = pd.read_csv("loan_dataset.csv")  # upload train.csv in Colab
df.head()
df.shape
df.info()
df.describe()
df["Loan_Status"].value_counts()
sns.countplot(x="Loan_Status", data=df)
plt.show()
df.isnull().sum()
cat_cols = ["Gender", "Married", "Self_Employed"]

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)
df["LoanAmount"].fillna(df["LoanAmount"].median(), inplace=True)
df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median(), inplace=True)
df["Credit_History"].fillna(df["Credit_History"].mode()[0], inplace=True)
df.isnull().sum()
df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
df["LoanAmount_Log"] = np.log(df["LoanAmount"])
df["Total_Income_Log"] = np.log(df["Total_Income"])
le = LabelEncoder()

binary_cols = ["Gender", "Married", "Education", "Self_Employed", "Loan_Status"]

for col in binary_cols:
    df[col] = le.fit_transform(df[col])
df = pd.get_dummies(df, columns=["Property_Area"], drop_first=True)
X = df.drop(["Loan_ID", "Loan_Status"], axis=1)
y = df["Loan_Status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print(confusion_matrix(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

feature_importance
plt.figure(figsize=(8,5))
sns.barplot(x="Importance", y="Feature", data=feature_importance.head(10))
plt.title("Top 10 Important Features")
plt.show()


