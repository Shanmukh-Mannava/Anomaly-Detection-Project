# Credit Card Fraud Detection Model !

## 📌 Overview

This project focuses on detecting fraudulent credit card transactions using machine learning models and techniques. Using both supervised and unsupervised models helps in understanding different approaches to fraud detection and highlights the advantage of supervised learning when labeled data is present.
Addition of another supervised model called Logistic Regression was also done, since it serves as a baseline model to compare the performance with more advanced models like XGBoost.  

---

## 📊 Dataset

The dataset originally contained personal and transaction details such as:

* Last and First Names of the Customers.
* Transaction amount (`amt`).
* Category of transaction.
* Location coordinates.
* Time features.
* Other Customer demographics like DOB.
* Etc..

Target variable:

* `is_fraud` (0 = normal, 1 = fraud)

---

## ⚙️ Data Preprocessing

* Removed irrelevant, high-cardinality and personal data containing columns (e.g., merchant, city, job, first, last).
* Converted raw timestamps into machine readable, useful features (hour, day, month).
* Converted date of birth into age.
* Encoded categorical or text variables using one-hot encoding.
* Handled missing values. (Mainly for Logistic Regression model).
* Applied feature scaling.

---

## 🤖 Models Used

### 1. Isolation Forest

✔ Advantage:
* Chosen because it can detect rare anomalous patterns without relying on labeled data.

❌ Limitations:
* Struggles with highly imbalanced fraud detection.
* Misses many fraud cases (as seen in the classification_report) because it just guesses based on unusual patterns.

* Overall, Isolation Forest helps identify unusual patterns but fails to reliably detect fraud, highlighting the need for more advanced supervised models.

### 2. Logistic Regression

✔ Advantage:
* Baseline supervised model.
* Learns directly from `is_fraud` patterns.
* Used for evaluating and comparing the performance of more advanced models..

❌ Limitations:
* Performance affected by imbalanced data.

* Overall, Logistic Regression offers moderate performance but struggles with complex and imbalanced fraud data, making advanced models like XGBoost more effective.

### 3. XGBoost

✔ Advantage:
* Advanced supervised learning model and also a high performance model.
* Handles complex patterns effectively.
* Gives better precision, recall, and F1-score compared to simpler models.

❌ Limitations:
* Requires proper tuning for optimal performance.
* More computationally expensive.

* Overall, XGBoost is the main model as it effectively captures complex relationships in the data and significantly improves fraud detection performance compared to baseline and unsupervised models.
---

## 📈 Evaluation Metrics Used

* Precision
* Recall
* F1-Score
* Confusion Matrix



# Additional Insights

* Accuracy is not used as a metric because it focuses on overall correctness but ignores minority class (fraud).Therefore, it is not a reliable metric for fraud detection as the dataset is highly imbalanced.

* Due to the highly imbalanced nature of the dataset, special attention was given to recall and F1-score for the fraud class, as detecting         fraudulent transactions is more critical than overall accuracy.

* To improve performance on imbalanced data, class weighting techniques were applied to give more importance to fraud cases.
* While ROC-AUC provides an overall performance measure, the Precision-Recall curve is more informative for this project as it focuses on the minority fraud class in an imbalanced dataset.
---

## 📊 Results

* Isolation Forest:

  * High accuracy for normal transactions.
  * Poor fraud detection (low recall and low F1-Score).

* Logistic Regression:

  * Improved performance over Isolation Forest.
  * Moderate fraud detection capability but struggles with complex patterns.

* XGBoost:

  * Best performance among all models.
  * Higher recall and F1-score for fraud detection.

---

## 📌 Conclusion

In this project, multiple machine learning models (3 models) were used to detect fraudulent transactions. The supervised model called XGBoost significantly outperforms the unsupervised model called Isolation Forest in detecting fraudulent transactions. This shows that supervised models are more suitable for fraud detection, especially in highly imbalanced datasets.

---

## 🚀 Future Improvements

* Hyperparameter tuning
* Use of deep learning models
* Handling class imbalance with SMOTE

---

## 🛠️ Technologies Used

* Python.
* Pandas.
* Scikit-learn (IsolationForest, LogisticRegression).
* XGBoost.
* Matplotlib.
