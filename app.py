from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).resolve().parent / "Best Credit Card Fraud Detection Model.pkl"

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Real unseen test-split examples from creditcard.csv (random_state=42, test_size=0.2)
SAMPLE_NORMAL = {
    "Time": 69195.0,
    "V1": 1.054379,
    "V2": -0.764756,
    "V3": 0.160168,
    "V4": 0.665587,
    "V5": 1.113466,
    "V6": 4.771656,
    "V7": -1.536609,
    "V8": 1.306483,
    "V9": 1.565054,
    "V10": -0.349941,
    "V11": -1.238496,
    "V12": 0.608002,
    "V13": -0.249115,
    "V14": -0.933969,
    "V15": -1.407873,
    "V16": -0.191383,
    "V17": -0.180853,
    "V18": 0.22698,
    "V19": 0.53747,
    "V20": 0.050995,
    "V21": -0.097138,
    "V22": -0.029759,
    "V23": -0.171596,
    "V24": 1.047201,
    "V25": 0.698595,
    "V26": -0.217939,
    "V27": 0.10197,
    "V28": 0.040152,
    "Amount": 56.42,
}

SAMPLE_FRAUD = {
    "Time": 48884.0,
    "V1": -2.139051,
    "V2": 1.394368,
    "V3": -0.612035,
    "V4": 1.049327,
    "V5": -1.162102,
    "V6": -0.768219,
    "V7": -1.997237,
    "V8": 0.574997,
    "V9": -0.980832,
    "V10": -2.495619,
    "V11": 2.555589,
    "V12": -3.530436,
    "V13": -1.016234,
    "V14": -3.455197,
    "V15": -0.056363,
    "V16": -2.467737,
    "V17": -7.140326,
    "V18": -1.27128,
    "V19": -0.001722,
    "V20": 0.025427,
    "V21": 0.696955,
    "V22": 0.740003,
    "V23": -0.155115,
    "V24": -0.050607,
    "V25": 0.268368,
    "V26": -0.469433,
    "V27": -0.405814,
    "V28": -0.152171,
    "Amount": 19.73,
}

# Actual evaluation results from credit.ipynb
CV_COMPARISON = pd.DataFrame(
    {
        "Model": ["KNN (Selected)", "Decision Tree", "Logistic Regression"],
        "Baseline 5-Fold Mean F1": [0.8357, 0.7234, 0.1126],
        "GridSearch Best CV F1": [0.8506, 0.7620, 0.1197],
    }
)


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading fraud detection model...")
def load_model(path: str):
    return joblib.load(path)


def predict_transactions(model, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Run single predict_proba call and derive class predictions."""
    proba = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    preds = (proba >= 0.5).astype(int)
    return preds, proba


def load_values_into_state(values: dict[str, float]) -> None:
    for col in FEATURE_COLUMNS:
        st.session_state[f"input_{col}"] = float(values[col])


def init_session_state() -> None:
    for col in FEATURE_COLUMNS:
        key = f"input_{col}"
        if key not in st.session_state:
            st.session_state[key] = 0.0


# ---------------------------------------------------------------------------
# Initialize App
# ---------------------------------------------------------------------------
init_session_state()

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`.\n\n"
        "Make sure `Best Credit Card Fraud Detection Model.pkl` is in the same folder as `app.py`."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Failed to load model: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛡️ Fraud Detector")
    st.caption("Powered by the trained scikit-learn Pipeline from `credit.ipynb`.")
    st.divider()

    st.subheader("Deployed Model")
    st.markdown(
        """
        - **Algorithm:** K-Nearest Neighbors (`KNN`)
        - **Hyperparameters:** `n_neighbors=3`, `p=1`, `weights='uniform'`
        - **Preprocessing:** Median Imputer + StandardScaler
        - **Input Features:** 30 (`Time`, `V1`–`V28`, `Amount`)
        """
    )

    st.divider()
    st.subheader("Test Set Performance")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", "99.96%")
    c2.metric("CV F1", "0.8506")
    c3, c4 = st.columns(2)
    c3.metric("Fraud Prec.", "0.97")
    c4.metric("Fraud Recall", "0.74")
    st.caption("Evaluated on 56,746 deduplicated test transactions (56,656 normal, 90 fraud).")

    st.divider()
    st.info(
        "Because the dataset is heavily imbalanced (473 fraud vs. 283,253 normal), "
        "model selection prioritized **F1 Score** rather than raw accuracy."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Credit Card Fraud Detection")
st.write(
    "Analyze an individual transaction or upload a CSV batch to flag potentially fraudulent "
    "credit card activity using the optimized KNN classification pipeline."
)

tab_single, tab_batch, tab_info = st.tabs(
    ["Single Transaction", "Batch CSV Prediction", "Model Overview"]
)

# ---------------------------------------------------------------------------
# Tab 1: Single Transaction
# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("Quick Presets")
    p1, p2, p3, _ = st.columns([1.2, 1.2, 1.0, 2.6])
    with p1:
        if st.button("Load Normal Sample", width="stretch"):
            load_values_into_state(SAMPLE_NORMAL)
    with p2:
        if st.button("Load Fraud Sample", width="stretch"):
            load_values_into_state(SAMPLE_FRAUD)
    with p3:
        if st.button("Reset to Zero", width="stretch"):
            load_values_into_state({col: 0.0 for col in FEATURE_COLUMNS})

    with st.expander("Paste a comma-separated row (30 values: Time, V1–V28, Amount)"):
        raw_row = st.text_area(
            "Comma-separated feature values",
            placeholder="0.0, -1.359807, -0.072781, ..., 149.62",
            label_visibility="collapsed",
        )
        if st.button("Apply Pasted Values"):
            parts = [p.strip() for p in raw_row.replace("\t", ",").split(",") if p.strip()]
            if len(parts) != len(FEATURE_COLUMNS):
                st.warning(f"Expected {len(FEATURE_COLUMNS)} values, got {len(parts)}.")
            else:
                try:
                    parsed = {col: float(val) for col, val in zip(FEATURE_COLUMNS, parts)}
                    load_values_into_state(parsed)
                    st.success("Values loaded into the form below.")
                except ValueError:
                    st.error("All 30 pasted values must be valid numbers.")

    st.divider()
    with st.form("single_prediction_form"):
        st.subheader("Transaction Details")
        top1, top2 = st.columns(2)
        with top1:
            st.number_input(
                "Time (seconds elapsed since first transaction)",
                key="input_Time",
                format="%.2f",
            )
        with top2:
            st.number_input(
                "Amount (transaction amount)",
                key="input_Amount",
                format="%.2f",
                min_value=0.0,
            )

        with st.expander("PCA Features (V1 – V28)", expanded=True):
            cols = st.columns(4)
            for idx in range(1, 29):
                col_name = f"V{idx}"
                with cols[(idx - 1) % 4]:
                    st.number_input(col_name, key=f"input_{col_name}", format="%.6f")

        submitted = st.form_submit_button("Predict Transaction", type="primary", width="stretch")

    if submitted:
        row_data = {col: st.session_state[f"input_{col}"] for col in FEATURE_COLUMNS}
        input_df = pd.DataFrame([row_data])

        with st.spinner("Running prediction..."):
            preds, probs = predict_transactions(model, input_df)

        pred_label = int(preds[0])
        fraud_prob = float(probs[0])
        normal_prob = 1.0 - fraud_prob

        st.divider()
        res_col1, res_col2, res_col3 = st.columns([2, 1, 1])
        with res_col1:
            if pred_label == 1:
                st.error("### Fraudulent Transaction Detected")
                st.write("This transaction closely matches known fraud patterns in the training set.")
            else:
                st.success("### Normal Transaction")
                st.write("This transaction appears consistent with legitimate spending behavior.")
        with res_col2:
            st.metric("Fraud Probability", f"{fraud_prob * 100:.1f}%")
        with res_col3:
            st.metric("Normal Probability", f"{normal_prob * 100:.1f}%")

        st.caption(
            "Note: Because the model is a uniform-weighted 3-Nearest Neighbors classifier "
            "(`n_neighbors=3`), probabilities take discrete values: 0%, 33.3%, 66.7%, or 100%."
        )
        prob_chart = pd.DataFrame(
            {"Probability": [normal_prob, fraud_prob]},
            index=["Normal (0)", "Fraud (1)"],
        )
        st.bar_chart(prob_chart, horizontal=True)

# ---------------------------------------------------------------------------
# Tab 2: Batch CSV Prediction
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Upload Transactions CSV")
    st.write(
        "Upload a `.csv` file containing the 30 required columns (`Time`, `V1`–`V28`, `Amount`). "
        "If a `Class` column (`0`/`1`) is also present, evaluation metrics will be computed automatically."
    )

    sample_template = pd.DataFrame([SAMPLE_NORMAL, SAMPLE_FRAUD])
    st.download_button(
        label="Download Sample CSV Template (2 rows)",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            st.stop()

        missing_cols = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required column(s): {', '.join(missing_cols)}")
        elif batch_df.empty:
            st.warning("The uploaded CSV file contains no rows.")
        else:
            st.write(f"Loaded **{len(batch_df):,}** rows and **{len(batch_df.columns)}** columns.")
            if len(batch_df) > 2000:
                st.warning(
                    "Large batch detected. Because KNN computes Manhattan distances (`p=1`) "
                    "against 226,980 training samples, scoring thousands of rows may take a while."
                )

            if st.button("Run Batch Prediction", type="primary"):
                with st.spinner(f"Scoring {len(batch_df):,} transaction(s)..."):
                    preds, probs = predict_transactions(model, batch_df)

                result_df = batch_df.copy()
                result_df["Predicted_Class"] = preds
                result_df["Prediction"] = np.where(preds == 1, "Fraud", "Normal")
                result_df["Fraud_Probability"] = np.round(probs, 4)

                total = len(result_df)
                fraud_count = int((preds == 1).sum())
                normal_count = total - fraud_count
                fraud_rate = (fraud_count / total) * 100.0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Transactions", f"{total:,}")
                m2.metric("Normal", f"{normal_count:,}")
                m3.metric("Flagged Fraud", f"{fraud_count:,}")
                m4.metric("Flagged Rate", f"{fraud_rate:.2f}%")

                if (
                    "Class" in result_df.columns
                    and result_df["Class"].notna().any()
                    and result_df["Class"].dropna().isin([0, 1]).all()
                ):
                    valid_mask = result_df["Class"].notna()
                    y_true = result_df.loc[valid_mask, "Class"].astype(int)
                    y_hat = result_df.loc[valid_mask, "Predicted_Class"].astype(int)

                    st.subheader("Evaluation vs. Actual `Class`")
                    e1, e2, e3, e4 = st.columns(4)
                    e1.metric("Accuracy", f"{accuracy_score(y_true, y_hat):.4f}")
                    e2.metric("Precision", f"{precision_score(y_true, y_hat, zero_division=0):.4f}")
                    e3.metric("Recall", f"{recall_score(y_true, y_hat, zero_division=0):.4f}")
                    e4.metric("F1 Score", f"{f1_score(y_true, y_hat, zero_division=0):.4f}")

                    cm = confusion_matrix(y_true, y_hat, labels=[0, 1])
                    cm_df = pd.DataFrame(
                        cm,
                        index=["Actual Normal (0)", "Actual Fraud (1)"],
                        columns=["Predicted Normal (0)", "Predicted Fraud (1)"],
                    )
                    st.dataframe(cm_df, width="stretch")

                show_only_fraud = st.checkbox("Show only flagged fraudulent transactions", value=False)
                display_df = (
                    result_df[result_df["Predicted_Class"] == 1]
                    if show_only_fraud
                    else result_df
                )
                st.subheader("Prediction Results")
                st.dataframe(display_df.head(500), width="stretch")
                if len(display_df) > 500:
                    st.caption("Showing first 500 rows. Download the CSV for all scored records.")

                st.download_button(
                    label="Download Scored CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_predictions.csv",
                    mime="text/csv",
                )

# ---------------------------------------------------------------------------
# Tab 3: Model Overview
# ---------------------------------------------------------------------------
with tab_info:
    st.subheader("Pipeline Architecture")
    st.code(
        """Pipeline([
    ("pre", ColumnTransformer([
        ("numerical", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), ['Time', 'V1', ..., 'V28', 'Amount'])
    ])),
    ("classifier", KNeighborsClassifier(n_neighbors=3, p=1, weights="uniform"))
])""",
        language="python",
    )

    st.subheader("Cross-Validation F1 Score Comparison")
    st.write(
        "Comparison of the three models trained and tuned in `credit.ipynb` "
        "(evaluated on 283,726 deduplicated transactions with 5-fold cross-validation):"
    )
    st.dataframe(CV_COMPARISON, width="stretch", hide_index=True)
    st.bar_chart(
        CV_COMPARISON.set_index("Model")[["Baseline 5-Fold Mean F1", "GridSearch Best CV F1"]]
    )

    st.subheader("Final Test Classification Report (KNN, `n_neighbors=3`, `p=1`)")
    report_df = pd.DataFrame(
        {
            "Class": ["Normal Transaction (0)", "Fraud Transaction (1)", "Macro Avg", "Weighted Avg"],
            "Precision": [1.00, 0.97, 0.99, 1.00],
            "Recall": [1.00, 0.74, 0.87, 1.00],
            "F1-Score": [1.00, 0.84, 0.92, 1.00],
            "Support": [56656, 90, 56746, 56746],
        }
    )
    st.dataframe(report_df, width="stretch", hide_index=True)
