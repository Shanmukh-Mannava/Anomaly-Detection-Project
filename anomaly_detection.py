import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt

df = pd.read_csv("final_dataset.csv")

drop_cols = ["Unnamed: 0", "cc_num", "first", "last", "street", "trans_num", "merchant", "city", "state", "job"]
df = df.drop(columns=drop_cols, errors="ignore")

df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
df["hour"] = df["trans_date_trans_time"].dt.hour
df["day"] = df["trans_date_trans_time"].dt.day
df["month"] = df["trans_date_trans_time"].dt.month
df = df.drop(columns=["trans_date_trans_time"])


df["dob"] = pd.to_datetime(df["dob"])
df["age"] = 2026 - df["dob"].dt.year
df = df.drop(columns=["dob"])

text_cols = ["category", "gender"]
df = pd.get_dummies(df, columns=text_cols, drop_first=True)
df = df.fillna(0)

X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

"""                                          Model : IsolationForest !!                              """

model1 = IsolationForest(contamination=0.01, random_state=42)
model1.fit(X_train)
print("Isolation Forest model trained!")

pred1 = model1.predict(X_test)
print("Predictions done!")
pred1 = [1 if x == -1 else 0 for x in pred1]

print("\nIsolation Forest Results:")
print(classification_report(y_test, pred1))


cm = confusion_matrix(y_test, pred1)

plt.imshow(cm)
plt.title("Confusion Matrix - Isolation Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j])

plt.show()

"""                                          Model : Logistic Regression (baseline) !!                                   """

model_lr = LogisticRegression(max_iter=1000, class_weight="balanced")
model_lr.fit(X_train, y_train)
pred_lr = model_lr.predict(X_test)
print("Logistic Regression predictions done!")

print("\nLogistic Regression Results:")
print(classification_report(y_test, pred_lr))

cm = confusion_matrix(y_test, pred_lr)

plt.imshow(cm)
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j])

plt.show()


"""                                                Model : XGboost !!                                   """

model2 = XGBClassifier(eval_metric="logloss")
model2.fit(X_train, y_train)
print("XGBoost model trained!")

pred2 = model2.predict(X_test)
print("XGBoost predictions done!")

print("\nXGBoost Results:")
print(classification_report(y_test, pred2))


cm = confusion_matrix(y_test, pred2)

plt.imshow(cm)
plt.title("Confusion Matrix - XGboost")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j])

plt.show()


importances = model2.feature_importances_
feature_names = X.columns

indices = importances.argsort()[-10:]

plt.barh(range(len(indices)), importances[indices])
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])

plt.title("Top 10 Important Features (XGBoost)")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.show()


y_prob = model2.predict_proba(X_test)[:, 1]

precision, recall, _ = precision_recall_curve(y_test, y_prob)

plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()
