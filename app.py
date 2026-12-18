"""Streamlit web app for Bank Customer Churn Prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import INPUT_COLUMNS, load_bundle, predict_batch, predict_single

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRESETS: dict[str, dict] = {
    "Low Risk": {
        "Geography": "France",
        "Gender": "Male",
        "CreditScore": 720,
        "Age": 32,
        "Tenure": 6,
        "Balance": 45000.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 85000.0,
    },
    "Medium Risk": {
        "Geography": "Spain",
        "Gender": "Female",
        "CreditScore": 610,
        "Age": 43,
        "Tenure": 3,
        "Balance": 95000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 62000.0,
    },
    "High Risk": {
        "Geography": "Germany",
        "Gender": "Female",
        "CreditScore": 520,
        "Age": 52,
        "Tenure": 2,
        "Balance": 135000.0,
        "NumOfProducts": 3,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 115000.0,
    },
}

DEFAULT_INPUT = PRESETS["Low Risk"]


@st.cache_resource(show_spinner="Loading churn model...")
def get_model_bundle() -> dict:
    return load_bundle()


def _apply_preset(preset: dict) -> None:
    for key, value in preset.items():
        st.session_state[f"input_{key}"] = value
    st.session_state["last_result"] = None


def _ensure_defaults(geographies: list[str], genders: list[str]) -> None:
    for key, value in DEFAULT_INPUT.items():
        state_key = f"input_{key}"
        if state_key not in st.session_state:
            if key == "Geography" and value not in geographies:
                value = geographies[0]
            elif key == "Gender" and value not in genders:
                value = genders[0]
            st.session_state[state_key] = value
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None


def _build_template_csv() -> bytes:
    sample_df = pd.DataFrame(
        [
            PRESETS["Low Risk"],
            PRESETS["Medium Risk"],
            PRESETS["High Risk"],
        ]
    )[INPUT_COLUMNS]
    return sample_df.to_csv(index=False).encode("utf-8")


def main() -> None:
    try:
        bundle = get_model_bundle()
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    geographies: list[str] = bundle["geographies"]
    genders: list[str] = bundle["genders"]
    _ensure_defaults(geographies, genders)

    # Sidebar
    with st.sidebar:
        st.header("Model Info")
        mode_label = (
            "Pipeline (`model.keras` + `preprocessor.joblib`)"
            if bundle["mode"] == "pipeline"
            else "Legacy (`model.h5` + `.pkl` encoders)"
        )
        st.caption(f"**Artifact mode:** {mode_label}")

        metrics = bundle.get("metrics")
        if metrics:
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
            m2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        else:
            st.caption("Recorded training notebook val accuracy: **86.1%** (Epoch 7, `val_loss: 0.3424`).")

        st.divider()
        st.subheader("Decision Threshold")
        threshold = st.slider(
            "Churn probability cutoff",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Customers at or above this probability are flagged as Likely to Churn.",
        )

        st.divider()
        st.subheader("Quick Sample Profiles")
        for label in ("Low Risk", "Medium Risk", "High Risk"):
            if st.button(f"Load {label} Example", use_container_width=True):
                _apply_preset(PRESETS[label])
                st.rerun()

        if st.button("Reset to Default", use_container_width=True):
            _apply_preset(DEFAULT_INPUT)
            st.rerun()

        st.divider()
        st.caption("Built with TensorFlow/Keras, scikit-learn, and Streamlit.")

    # Main header
    st.title("Customer Churn Prediction")
    st.markdown(
        "Predict whether a bank customer is likely to leave using an Artificial Neural Network (ANN). "
        "Use **Single Customer** for interactive checks or **Batch CSV** to score multiple customers at once."
    )

    tab_single, tab_batch = st.tabs(["Single Customer", "Batch CSV Prediction"])

    # --- Tab 1: Single Customer ---
    with tab_single:
        col_form, col_result = st.columns([1.3, 1.0], gap="large")

        with col_form:
            with st.form("churn_form"):
                st.subheader("Customer Profile")
                c1, c2 = st.columns(2)

                with c1:
                    geography = st.selectbox(
                        "Geography",
                        options=geographies,
                        key="input_Geography",
                    )
                    gender = st.selectbox(
                        "Gender",
                        options=genders,
                        key="input_Gender",
                    )
                    credit_score = st.number_input(
                        "Credit Score",
                        min_value=300,
                        max_value=850,
                        step=1,
                        key="input_CreditScore",
                        help="Typical credit score range is 300 to 850.",
                    )
                    age = st.slider(
                        "Age",
                        min_value=18,
                        max_value=92,
                        key="input_Age",
                    )
                    tenure = st.slider(
                        "Tenure (Years)",
                        min_value=0,
                        max_value=10,
                        key="input_Tenure",
                    )

                with c2:
                    balance = st.number_input(
                        "Account Balance ($)",
                        min_value=0.0,
                        max_value=500000.0,
                        step=1000.0,
                        format="%.2f",
                        key="input_Balance",
                    )
                    estimated_salary = st.number_input(
                        "Estimated Salary ($)",
                        min_value=0.0,
                        max_value=500000.0,
                        step=1000.0,
                        format="%.2f",
                        key="input_EstimatedSalary",
                    )
                    num_of_products = st.slider(
                        "Number of Products",
                        min_value=1,
                        max_value=4,
                        key="input_NumOfProducts",
                    )
                    has_cr_card = st.selectbox(
                        "Has Credit Card",
                        options=[0, 1],
                        format_func=lambda v: "Yes" if v == 1 else "No",
                        key="input_HasCrCard",
                    )
                    is_active_member = st.selectbox(
                        "Is Active Member",
                        options=[0, 1],
                        format_func=lambda v: "Yes" if v == 1 else "No",
                        key="input_IsActiveMember",
                    )

                submitted = st.form_submit_button(
                    "Predict Churn",
                    type="primary",
                    use_container_width=True,
                )

            if submitted:
                record = {
                    "CreditScore": int(credit_score),
                    "Geography": geography,
                    "Gender": gender,
                    "Age": int(age),
                    "Tenure": int(tenure),
                    "Balance": float(balance),
                    "NumOfProducts": int(num_of_products),
                    "HasCrCard": int(has_cr_card),
                    "IsActiveMember": int(is_active_member),
                    "EstimatedSalary": float(estimated_salary),
                }
                try:
                    st.session_state["last_result"] = predict_single(
                        record,
                        bundle,
                        threshold=threshold,
                    )
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

        with col_result:
            st.subheader("Prediction Result")
            result = st.session_state.get("last_result")

            if result is None:
                st.info("Adjust the customer profile on the left and click **Predict Churn**.")
            else:
                prob = result["probability"]
                pct = result["percentage"]
                risk = result["risk_level"]

                r1, r2 = st.columns(2)
                r1.metric("Churn Probability", f"{pct:.1f}%")
                r2.metric("Risk Level", risk)

                st.progress(min(max(prob, 0.0), 1.0))

                if result["will_churn"]:
                    st.error(
                        f"**Likely to Churn** (probability {pct:.1f}% >= threshold {threshold * 100:.0f}%)"
                    )
                elif risk == "Medium":
                    st.warning(
                        f"**Monitor Customer** — below threshold ({threshold * 100:.0f}%), but risk is moderate."
                    )
                else:
                    st.success(
                        f"**Likely to Stay** (probability {pct:.1f}% < threshold {threshold * 100:.0f}%)"
                    )

                st.markdown("#### Profile Observations")
                for note in result["insights"]:
                    st.markdown(f"- {note}")
                st.caption(
                    "Note: Observations above are simple dataset rule-of-thumb checks, not SHAP feature attributions."
                )

    # --- Tab 2: Batch CSV ---
    with tab_batch:
        st.subheader("Score Multiple Customers via CSV")
        st.markdown(
            f"Upload a CSV containing these required columns: `{', '.join(INPUT_COLUMNS)}`."
        )

        st.download_button(
            label="Download Sample CSV Template",
            data=_build_template_csv(),
            file_name="sample_customers.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                scored_df = predict_batch(batch_df, bundle, threshold=threshold)
                scored_df = scored_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)
            except Exception as exc:
                st.error(f"Could not score CSV: {exc}")
            else:
                total = len(scored_df)
                churn_count = int((scored_df["prediction"] == "Likely to Churn").sum())
                high_risk_count = int((scored_df["risk_level"] == "High").sum())
                avg_prob = float(scored_df["churn_percentage"].mean()) if total else 0.0

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Customers", f"{total:,}")
                k2.metric("Predicted to Churn", f"{churn_count:,}")
                k3.metric("High Risk (>=60%)", f"{high_risk_count:,}")
                k4.metric("Avg Churn Risk", f"{avg_prob:.1f}%")

                st.dataframe(scored_df, use_container_width=True)

                st.download_button(
                    label="Download Predictions CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="churn_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )


if __name__ == "__main__":
    main()
