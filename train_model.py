import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from imblearn.over_sampling import SMOTE

DATA_PATH = "data/creditcard.csv"
os.makedirs("models", exist_ok=True)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Put creditcard.csv inside the data folder.")

df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)

X = df.drop(columns=["Class"])
y = df["Class"]

for col in ["Time", "Amount"]:
    if col in X.columns:
        scaler = StandardScaler()
        X[[col]] = scaler.fit_transform(X[[col]])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
print("Training shape after SMOTE:", X_train.shape)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=150, max_depth=12, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
}

results = {}
for name, model in models.items():
    print("\n" + "="*55)
    print(name)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print("ROC-AUC:", round(roc_auc_score(y_test, prob), 4))
    print("Average Precision:", round(average_precision_score(y_test, prob), 4))

    results[name] = (model, average_precision_score(y_test, prob))

best_name = max(results, key=lambda x: results[x][1])
joblib.dump(
    {"model": results[best_name][0], "feature_columns": list(X.columns), "model_name": best_name},
    "models/fraud_model.joblib"
)
print("\nSaved:", best_name, "-> models/fraud_model.joblib")
