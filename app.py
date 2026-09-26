
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = "models/fraud_model.joblib"

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #9aa0aa;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
    }
    .section-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load model
# -----------------------------
if not os.path.exists(MODEL_PATH):
    st.error(
        "Trained model not found. Please run `python train_model.py` first."
    )
    st.stop()

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_columns = artifact["feature_columns"]
model_name = artifact["model_name"]

st.markdown(
    '<div class="main-title">💳 Credit Card Fraud Detection</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Machine Learning based transaction risk analysis</div>',
    unsafe_allow_html=True
)

st.success(f"Loaded model: {model_name}")

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("About the Project")
    st.write(
        "This application uses a trained machine-learning model "
        "to classify credit-card transactions as Normal or Potential Fraud."
    )

    st.divider()

    st.subheader("Pipeline")
    st.write("1. Transaction data")
    st.write("2. Preprocessing")
    st.write("3. Trained ML model")
    st.write("4. Fraud probability")
    st.write("5. Prediction")

    st.divider()

    st.caption("Model: " + model_name)
    st.caption("Target: Class (0 = Normal, 1 = Fraud)")

# -----------------------------
# Upload
# -----------------------------
st.subheader("📂 Upload Transaction CSV")

uploaded_file = st.file_uploader(
    "Upload a CSV containing the transaction features",
    type=["csv"],
    help="The file should contain Time, V1-V28 and Amount."
)

if uploaded_file is None:
    st.info(
        "Upload `creditcard.csv` or another CSV containing the required "
        "transaction features to begin prediction."
    )
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read the CSV file: {e}")
    st.stop()

# -----------------------------
# Validate features
# -----------------------------
missing = [col for col in feature_columns if col not in df.columns]

if missing:
    st.error(
        "The uploaded CSV is missing required columns: "
        + ", ".join(missing)
    )
    st.stop()

X = df[feature_columns].copy()

# Current trained model expects Time and Amount to be standardized.
# This matches the preprocessing used by the original ready project.
for col in ["Time", "Amount"]:
    if col in X.columns:
        std = X[col].std()
        if pd.notna(std) and std != 0:
            X[col] = (X[col] - X[col].mean()) / std
        else:
            X[col] = 0.0

# -----------------------------
# Predictions
# -----------------------------
try:
    probabilities = model.predict_proba(X)[:, 1]
except Exception:
    predictions = model.predict(X)
    probabilities = predictions.astype(float)

predictions = (probabilities >= 0.5).astype(int)

result_df = df.copy()
result_df["Fraud_Probability"] = probabilities
result_df["Prediction"] = np.where(
    predictions == 1,
    "Potential Fraud",
    "Normal"
)

total = len(result_df)
fraud_count = int((predictions == 1).sum())
normal_count = total - fraud_count
fraud_rate = (fraud_count / total * 100) if total else 0

# -----------------------------
# KPI cards
# -----------------------------
st.subheader("📊 Prediction Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Transactions", f"{total:,}")
c2.metric("Normal", f"{normal_count:,}")
c3.metric("Potential Fraud", f"{fraud_count:,}")
c4.metric("Flagged Rate", f"{fraud_rate:.2f}%")

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3 = st.tabs(
    ["🔍 Predictions", "📈 Analytics", "🧪 Model Evaluation"]
)

# -----------------------------
# Tab 1: Predictions
# -----------------------------
with tab1:
    st.markdown(
        '<div class="section-title">Transaction Predictions</div>',
        unsafe_allow_html=True
    )

    display_df = result_df.copy()

    # Keep the output readable by showing important columns first.
    preferred = [
        "Time",
        "Amount",
        "Class",
        "Fraud_Probability",
        "Prediction"
    ]
    ordered = [c for c in preferred if c in display_df.columns]
    remaining = [c for c in display_df.columns if c not in ordered]
    display_df = display_df[ordered + remaining]

    st.dataframe(
        display_df.head(1000),
        use_container_width=True,
        height=500
    )

    st.caption("Showing up to the first 1,000 rows in the table.")

    csv_output = result_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Predictions CSV",
        data=csv_output,
        file_name="fraud_predictions.csv",
        mime="text/csv"
    )

# -----------------------------
# Tab 2: Analytics
# -----------------------------
with tab2:
    st.markdown(
        '<div class="section-title">Fraud Analytics</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        st.write("### Prediction Distribution")

        counts = pd.Series({
            "Normal": normal_count,
            "Potential Fraud": fraud_count
        })

        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel("Number of Transactions")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.write("### Fraud Probability Distribution")

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(probabilities, bins=30)
        ax.set_xlabel("Fraud Probability")
        ax.set_ylabel("Number of Transactions")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.write("### High-Risk Transactions")

    high_risk = result_df[
        result_df["Fraud_Probability"] >= 0.5
    ].copy()

    if len(high_risk) > 0:
        high_risk = high_risk.sort_values(
            "Fraud_Probability",
            ascending=False
        )

        st.dataframe(
            high_risk[
                [
                    c for c in
                    ["Time", "Amount", "Class",
                     "Fraud_Probability", "Prediction"]
                    if c in high_risk.columns
                ]
            ].head(100),
            use_container_width=True
        )
    else:
        st.success("No transactions crossed the 0.50 fraud-probability threshold.")

# -----------------------------
# Tab 3: Evaluation
# -----------------------------
with tab3:
    st.markdown(
        '<div class="section-title">Model Evaluation</div>',
        unsafe_allow_html=True
    )

    if "Class" not in df.columns:
        st.info(
            "The uploaded file does not contain the actual `Class` column. "
            "Upload a labelled dataset to view evaluation metrics."
        )
    else:
        actual = pd.to_numeric(df["Class"], errors="coerce")

        valid = actual.notna()

        if valid.sum() == 0:
            st.warning("The Class column does not contain valid numeric labels.")
        else:
            y_true = actual[valid].astype(int).values
            y_pred = predictions[valid.values]
            y_prob = probabilities[valid.values]

            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                roc_auc_score,
                average_precision_score,
                confusion_matrix
            )

            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(
                y_true, y_pred, zero_division=0
            )
            recall = recall_score(
                y_true, y_pred, zero_division=0
            )
            f1 = f1_score(
                y_true, y_pred, zero_division=0
            )

            try:
                roc_auc = roc_auc_score(y_true, y_prob)
            except ValueError:
                roc_auc = float("nan")

            try:
                avg_precision = average_precision_score(y_true, y_prob)
            except ValueError:
                avg_precision = float("nan")

            m1, m2, m3 = st.columns(3)
            m1.metric("Accuracy", f"{accuracy:.4f}")
            m2.metric("Precision", f"{precision:.4f}")
            m3.metric("Recall", f"{recall:.4f}")

            m4, m5, m6 = st.columns(3)
            m4.metric("F1 Score", f"{f1:.4f}")
            m5.metric(
                "ROC-AUC",
                "N/A" if np.isnan(roc_auc) else f"{roc_auc:.4f}"
            )
            m6.metric(
                "Average Precision",
                "N/A" if np.isnan(avg_precision)
                else f"{avg_precision:.4f}"
            )

            st.write("### Confusion Matrix")

            cm = confusion_matrix(y_true, y_pred)

            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cbar=False,
                xticklabels=["Normal", "Fraud"],
                yticklabels=["Normal", "Fraud"],
                ax=ax
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.write("### Interpretation")

            tn, fp, fn, tp = cm.ravel()

            i1, i2, i3, i4 = st.columns(4)
            i1.metric("True Negatives", f"{tn:,}")
            i2.metric("False Positives", f"{fp:,}")
            i3.metric("False Negatives", f"{fn:,}")
            i4.metric("True Positives", f"{tp:,}")

            st.caption(
                "False negatives are actual fraudulent transactions that "
                "the model classified as normal."
            )

st.divider()

st.caption(
    "Credit Card Fraud Detection • Machine Learning • Streamlit"
)

