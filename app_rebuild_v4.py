from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import sqlite3
import json
from datetime import datetime

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "final_catboost_model.pkl"
THRESHOLD_PATH = APP_DIR / "fatal_injury_threshold.pkl"

# ANN Deep Learning artifacts
ANN_MODEL_PATH = APP_DIR / "accident_ann_model.keras"
ANN_PREPROCESSOR_PATH = APP_DIR / "ann_preprocessor.pkl"
ANN_ENCODER_PATH = APP_DIR / "ann_label_encoder.pkl"

SCHEMA_PATH = APP_DIR / "accident_app_schema.pkl"
DATA_PATH = APP_DIR / "accident_data.csv"
MODEL_COMPARISON_PATH = APP_DIR / "model_comparison_results.csv"
FATAL_THRESHOLD_PATH = APP_DIR / "fatal_threshold_analysis.csv"
FAIRNESS_PATH = APP_DIR / "fairness_check_results.csv"
MONITORING_PATH = APP_DIR / "accident_model_monitoring.csv"
HISTORY_DB_PATH = APP_DIR / "prediction_history.db"

# ==========================================
# ACCIDENT PREDICTION HISTORY DATABASE
# ==========================================

def init_history_db():
    conn = sqlite3.connect(HISTORY_DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_date TEXT,
            predicted_severity TEXT,
            confidence REAL,
            risk_score INTEGER,
            risk_category TEXT,
            accident_details TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_prediction_history(
    values, prediction, probabilities
):
    confidence = float(np.max(probabilities)) * 100

    probability_by_class = dict(
        zip(CLASSES, probabilities)
    )

    risk_score = int(round(
        probability_by_class.get("Fatal injury", 0) * 100
        + probability_by_class.get("Serious Injury", 0) * 50
    ))

    if risk_score >= 60:
        risk_category = "High"
    elif risk_score >= 30:
        risk_category = "Medium"
    else:
        risk_category = "Low"

    conn = sqlite3.connect(HISTORY_DB_PATH)

    conn.execute("""
        INSERT INTO prediction_history (
            prediction_date,
            predicted_severity,
            confidence,
            risk_score,
            risk_category,
            accident_details
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        str(prediction),
        confidence,
        risk_score,
        risk_category,
        json.dumps(values)
    ))

    conn.commit()
    conn.close()


init_history_db()

st.set_page_config(page_title="Road Accident Severity Investigator", layout="wide")
BANNER_PATH = APP_DIR / "ail_premium_banner.png"

if BANNER_PATH.exists():
    st.image(str(BANNER_PATH), use_container_width=True)

    st.markdown("""
    <div style="
        height: 3px;
        background: linear-gradient(90deg, transparent, #22D3EE, #2DD4BF, transparent);
        border-radius: 10px;
        margin: 12px 0 22px 0;
    "></div>
    """, unsafe_allow_html=True)

else:
    st.warning("Banner image not found. Please place ail_premium_banner.png in the project folder.")

# ==========================================
# ACCIDENT INTELLIGENCE LABORATORY THEME
# Premium Navy + Teal
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

/* Main content area */
.main .block-container {
    padding-top: 0.7rem;
    padding-bottom: 1rem;
    max-width: 1600px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

/* Main headings */
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Paragraphs and labels */
p, label, .stCaption {
    color: #CBD5E1;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #172235;
    border: 1px solid #263B50;
    padding: 18px;
    border-radius: 12px;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #22D3EE !important;
    font-weight: 700;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #0F766E;
    color: white;
    border: 1px solid #2DD4BF;
    border-radius: 9px;
    padding: 0.5rem 1rem;
    font-weight: 600;
    transition: 0.2s ease;
}

/* Button hover */
.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #115E59;
    border-color: #22D3EE;
    color: white;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #172235;
    color: #F8FAFC;
    border-radius: 8px;
}

/* Tabs */
/* Premium navigation tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 14px;
    border-bottom: 1px solid #263449;
}

.stTabs [data-baseweb="tab"] {
    color: #94A3B8;
    font-weight: 600;
    padding: 12px 16px;
    border-radius: 8px 8px 0 0;
    transition: 0.2s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #22D3EE;
    background-color: #172235;
}

.stTabs [aria-selected="true"] {
    color: #22D3EE !important;
    border-bottom: 3px solid #22D3EE !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
    overflow: hidden;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #111C2E;
    border: 1px solid #263449;
    border-radius: 10px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Horizontal dividers */
hr {
    border-color: #263449;
}

/* Links */
a {
    color: #22D3EE !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #111C2E;
    border: 1px dashed #2DD4BF;
    border-radius: 10px;
    padding: 12px;
}

/* =================================
   PREMIUM AIL DASHBOARD COMPONENTS
   ================================= */

/* Chart containers */
[data-testid="stPlotlyChart"],
[data-testid="stVegaLiteChart"],
[data-testid="stPyplot"] {
    background-color: #111C2E;
    border: 1px solid #263B50;
    border-radius: 14px;
    padding: 10px;
}

/* Section headings */
h2 {
    border-left: 4px solid #22D3EE;
    padding-left: 12px;
    margin-top: 25px;
}

/* Subheadings */
h3 {
    color: #2DD4BF !important;
}

/* Expander hover */
[data-testid="stExpander"]:hover {
    border-color: #22D3EE;
}

/* Metric card hover */
[data-testid="stMetric"]:hover {
    border-color: #22D3EE;
    transform: translateY(-2px);
    transition: 0.2s ease;
}

/* Download buttons */
.stDownloadButton > button {
    width: 100%;
    min-height: 42px;
}

/* Section separators */
hr {
    border-color: #263B50;
    margin-top: 22px;
    margin-bottom: 22px;
}

/* Premium dataframe styling */
[data-testid="stDataFrame"] {
    border: 1px solid #263B50;
    border-radius: 12px;
    overflow: hidden;
    background-color: #111C2E;
}

/* Table header styling */
[data-testid="stDataFrame"] th {
    background-color: #172235 !important;
    color: #22D3EE !important;
    font-weight: 700 !important;
}

/* Table cell styling */
[data-testid="stDataFrame"] td {
    color: #E2E8F0 !important;
}

/* AIL What-if analysis styling */

[data-testid="stSlider"],
[data-testid="stSelectbox"] {
    background-color: #111C2E;
    border: 1px solid #263B50;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 10px;
}

/* Slider accent */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: #22D3EE;
}

/* Selectbox styling */
.stSelectbox div[data-baseweb="select"] {
    background-color: #172235;
    border: 1px solid #263B50;
    border-radius: 9px;
}
</style>
""", unsafe_allow_html=True)

st.title("Road Accident Severity Investigator")
st.caption("Educational prototype only. Not for real-world emergency, legal, or safety decisions.")

st.warning(
    "The model has weak fatal-injury detection. Predictions are experimental "
    "and must not guide emergency response or professional decisions."
)


@st.cache_resource
def load_artifacts():
    model_obj = joblib.load(MODEL_PATH)
    schema_obj = joblib.load(SCHEMA_PATH)
    fatal_threshold = joblib.load(THRESHOLD_PATH)

    return model_obj, schema_obj, fatal_threshold



# Load ANN Deep Learning artifacts separately

@st.cache_resource
def load_ann_artifacts():
    import tensorflow as tf
    import joblib

    ann_model = tf.keras.models.load_model(
        ANN_MODEL_PATH
    )

    ann_preprocessor = joblib.load(
        ANN_PREPROCESSOR_PATH
    )

    ann_encoder = joblib.load(
        ANN_ENCODER_PATH
    )

    return ann_model, ann_preprocessor, ann_encoder



@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    if "Time" in data.columns:
        parsed = pd.to_datetime(data["Time"], format="%H:%M:%S", errors="coerce")
        data["Accident_hour"] = parsed.dt.hour
        data["Accident_minute"] = parsed.dt.minute
        data["Time_of_day"] = pd.cut(
            data["Accident_hour"],
            bins=[-1, 5, 11, 17, 23],
            labels=["Night", "Morning", "Afternoon", "Evening"]
        ).astype("object")
    return data



try:
    model, schema, FATAL_THRESHOLD = load_artifacts()
    accidents = load_data()

    # ANN is deliberately NOT loaded at startup.
    # TensorFlow is loaded only if the ANN prediction function is called.

except Exception as exc:
    st.error(f"Could not load project files: {exc}")

    st.info(
        "Keep app_rebuild_v4.py, final_catboost_model.pkl, "
        "fatal_injury_threshold.pkl, accident_app_schema.pkl, "
        "and accident_data.csv in the same folder."
    )
    st.stop()


INPUT_COLUMNS = schema["columns"]
CLASSES = list(model.classes_)
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def predict_one(values):
    row = pd.DataFrame(
        [{
            c: values.get(
                c,
                schema["example_values"].get(c)
            )
            for c in INPUT_COLUMNS
        }],
        columns=INPUT_COLUMNS
    )

    probabilities = model.predict_proba(row)[0]

    fatal_index = CLASSES.index("Fatal injury")

    if probabilities[fatal_index] >= FATAL_THRESHOLD:
        prediction = "Fatal injury"
    else:
        prediction = CLASSES[np.argmax(probabilities)]

    return row, prediction, probabilities


# ANN Deep Learning prediction function

def predict_ann(values):

    # Load TensorFlow and the ANN artifacts only when ANN inference is requested.
    ann_model, ann_preprocessor, ann_encoder = load_ann_artifacts()

    row = pd.DataFrame(
        [{
            c: values.get(
                c,
                schema["example_values"].get(c)
            )
            for c in INPUT_COLUMNS
        }],
        columns=INPUT_COLUMNS
    )

    processed_row = ann_preprocessor.transform(row)

    processed_row = np.asarray(
        processed_row,
        dtype=np.float32
    )

    probabilities = ann_model.predict(
        processed_row,
        verbose=0
    )[0]

    predicted_index = np.argmax(probabilities)

    prediction = ann_encoder.inverse_transform(
        [predicted_index]
    )[0]

    return prediction, probabilities



def add_time_fields(data):
    result = data.copy()
    if "Time" in result.columns:
        parsed = pd.to_datetime(result["Time"], format="%H:%M:%S", errors="coerce")
        if "Accident_hour" not in result.columns:
            result["Accident_hour"] = parsed.dt.hour
        if "Accident_minute" not in result.columns:
            result["Accident_minute"] = parsed.dt.minute
        if "Time_of_day" not in result.columns:
            result["Time_of_day"] = pd.cut(
                result["Accident_hour"], bins=[-1, 5, 11, 17, 23],
                labels=["Night", "Morning", "Afternoon", "Evening"]
            ).astype("object")
    return result


def input_form(form_key, defaults=None):
    defaults = defaults or schema["example_values"]
    values = {}

    with st.form(form_key):
        st.subheader("Enter accident details")
        cols = st.columns(3)

        for i, col in enumerate(INPUT_COLUMNS):
            target = cols[i % 3]

            with target:
                if col in schema["categories"]:
                    options = list(schema["categories"][col])
                    default = str(defaults.get(col, options[0]))

                    if default not in options:
                        default = options[0]

                    values[col] = st.selectbox(
                        col.replace("_", " "), options,
                        index=options.index(default),
                        key=f"{form_key}_{col}"
                    )

                elif col in schema["numeric_defaults"]:
                    values[col] = st.number_input(
                        col.replace("_", " "),
                        value=float(defaults.get(
                            col, schema["numeric_defaults"][col]
                        )),
                        min_value=0.0,
                        step=1.0,
                        key=f"{form_key}_{col}"
                    )

                else:
                    values[col] = st.text_input(
                        col.replace("_", " "),
                        str(defaults.get(col, "")),
                        key=f"{form_key}_{col}"
                    )

        submitted = st.form_submit_button("Predict severity")

    # Data Quality Checker
    if submitted:
        st.subheader("Data Quality Check")

        missing_fields = [
            col for col, value in values.items()
            if value is None or str(value).strip() == ""
        ]

        if missing_fields:
            st.warning("Some input fields are empty:")
            st.write(", ".join(missing_fields))
        else:
            st.success("No empty input fields detected.")

        unusual_fields = []

        for col, value in values.items():
            if col in schema["numeric_defaults"]:
                if pd.isna(value) or float(value) < 0:
                    unusual_fields.append(col)

        if unusual_fields:
            st.error(
                "Please check these unusual numerical values: "
                + ", ".join(unusual_fields)
            )
        else:
            st.info("No negative or missing numerical values detected.")

    return submitted, values


def show_prediction(values, label="Prediction"):
    row, prediction, probabilities = predict_one(values)

    st.subheader(label)
    st.metric("Predicted severity", str(prediction))

    # Severity-weighted Accident Risk Score
    probability_by_class = dict(zip(CLASSES, probabilities))

    risk_score = (
        probability_by_class.get("Fatal injury", 0) * 100
        + probability_by_class.get("Serious Injury", 0) * 50
        + probability_by_class.get("Slight Injury", 0) * 0
    )

    risk_score = int(round(risk_score))

    if risk_score >= 60:
        risk_category = "High"
    elif risk_score >= 30:
        risk_category = "Medium"
    else:
        risk_category = "Low"

    st.markdown("### Accident Risk Assessment")

    risk_col1, risk_col2 = st.columns(2)

    with risk_col1:
        st.metric("Accident Risk Score", f"{risk_score}/100")

    with risk_col2:
        st.metric("Risk Category", risk_category)

    st.progress(risk_score / 100)

    st.caption(
        "The score is a severity-weighted index calculated from "
        "CatBoost class probabilities. Fatal injury = 100, "
        "Serious Injury = 50 and Slight Injury = 0. "
        "Category thresholds are illustrative, not clinically "
        "or operationally validated."
    )



    # Prediction confidence indicator
    confidence = float(np.max(probabilities)) * 100

    st.subheader("Prediction Confidence Alert")

    if confidence >= 80:
        st.success(f"High model confidence: {confidence:.2f}%")
    elif confidence >= 60:
        st.warning(f"Medium model confidence: {confidence:.2f}%")
    else:
        st.info(f"Low model confidence: {confidence:.2f}%")

    st.caption(
        "This indicator represents the highest predicted class probability. "
        "It is not a guarantee of prediction correctness."
    )

    prob_df = pd.DataFrame({
        "Severity": CLASSES,
        "Model probability (%)": np.round(probabilities * 100, 2)
    }).sort_values("Model probability (%)", ascending=False)

    st.dataframe(prob_df, use_container_width=True, hide_index=True)

    return row, prediction, probabilities


def shap_explanation(row, prediction):
    st.markdown("## 🔍 Explainable AI – SHAP Analysis")
    st.caption(
        "Understand which accident features influenced the model's prediction. "
        "These contributions explain model behaviour, not actual accident causes."
    )

    try:
        import shap

        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]

        transformed = preprocessor.transform(row)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        explainer = shap.TreeExplainer(classifier)
        values = np.asarray(explainer.shap_values(transformed))

        class_index = list(classifier.classes_).index(prediction)

        if values.ndim == 3:
            if values.shape[0] == 1:
                class_values = values[0, :, class_index]
            elif values.shape[-1] == len(classifier.classes_):
                class_values = values[0, :, class_index]
            else:
                class_values = values[class_index, 0, :]

        elif values.ndim == 2:
            class_values = values[0]

        else:
            st.info("This SHAP version returned an unsupported shape.")
            return None

        names = preprocessor.get_feature_names_out()

        explanation = pd.DataFrame({
            "Feature": names,
            "SHAP value": class_values
        })

        explanation["Absolute SHAP value"] = (
            explanation["SHAP value"].abs()
        )

        explanation = explanation.nlargest(
            10, "Absolute SHAP value"
        ).copy()

        explanation = explanation.sort_values(
            "Absolute SHAP value", ascending=False
        )

        st.markdown(
            f"### 🎯 Factors influencing: {prediction}"
        )

        positive = explanation[
            explanation["SHAP value"] > 0
        ].sort_values("Absolute SHAP value", ascending=False)

        negative = explanation[
            explanation["SHAP value"] < 0
        ].sort_values("Absolute SHAP value", ascending=False)

        max_value = max(
            float(explanation["Absolute SHAP value"].max()),
            1e-12
        )

        def display_features(data, color, empty_message):
            if data.empty:
                st.info(empty_message)
                return

            for _, item in data.iterrows():
                feature = (
                    str(item["Feature"])
                    .replace("categorical__", "")
                    .replace("remainder__", "")
                    .replace("numeric__", "")
                    .replace("_", " ")
                )


                value = float(item["SHAP value"])
                strength = min(
                    abs(value) / max_value, 1.0
                )

                st.markdown(f"**{feature}**")

                st.markdown(
                    f"""
                    <div style="
                        width: 100%;
                        height: 10px;
                        background: #263449;
                        border-radius: 10px;
                        overflow: hidden;
                    ">
                        <div style="
                            width: {strength * 100:.1f}%;
                            height: 100%;
                            background: {color};
                            border-radius: 10px;
                        "></div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.caption(
                    f"SHAP contribution: {value:+.5f}"
                )

        positive_col, negative_col = st.columns(2)

        with positive_col:
            with st.container(border=True):
                st.markdown("### 🟢 Supports prediction")
                st.caption(
                    "Positive contributions toward the predicted class."
                )

                display_features(
                    positive,
                    "#2DD4BF",
                    "No positive contributions among the top features."
                )

        with negative_col:
            with st.container(border=True):
                st.markdown("### 🔴 Opposes prediction")
                st.caption(
                    "Negative contributions away from the predicted class."
                )

                display_features(
                    negative,
                    "#F87171",
                    "No negative contributions among the top features."
                )

        with st.expander("View complete SHAP values"):
            st.dataframe(
                explanation[["Feature", "SHAP value"]],
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Interpretation: Positive SHAP values push the model output "
            "toward the selected class; negative values push it away. "
            "They do not establish causation."
        )

       

        return explanation.sort_values(
            "Absolute SHAP value", ascending=False
        )

    except Exception as exc:
        st.warning(
            f"SHAP explanation could not be displayed: {exc}"
        )
        return None



def simple_prediction_explanation(prediction, probabilities, explanation=None):
    st.subheader("Simple-language Prediction Explanation")

    confidence = float(np.max(probabilities)) * 100

    st.write(
        f"The model predicts **{prediction}** based on the accident "
        "details entered."
    )

    st.write(
        f"The highest predicted class probability is **{confidence:.2f}%**."
    )

    if explanation is not None and not explanation.empty:
        top_features = explanation.head(3)["Feature"].tolist()

        st.write("The main features influencing this prediction include:")

        for feature in top_features:
            clean_name = str(feature).replace("categorical__", "").replace(
                "remainder__", ""
            ).replace("_", " ")

            st.write(f"- {clean_name}")

    st.caption(
        "This is a model-based explanation, not proof of the actual cause "
        "of an accident. SHAP shows how features influenced the model output."
    )



def show_investigation_summary(row, prediction, probabilities, explanation):
    """Create a professional, transparent accident investigation report."""

    st.markdown("## 📋 AI Accident Investigation Report")

    st.caption(
        "A model-based investigation summary of the accident details, "
        "predicted severity, probabilities and SHAP findings."
    )

    # Prepare model probability results
    probability_df = pd.DataFrame({
        "Severity": CLASSES,
        "Probability (%)": np.round(probabilities * 100, 2)
    })

    severity_order = {
        "Fatal injury": 0,
        "Serious Injury": 1,
        "Slight Injury": 2
    }

    probability_df["_order"] = probability_df["Severity"].map(severity_order)

    probability_df = (
        probability_df
        .sort_values("_order")
        .drop(columns="_order")
    )

    confidence = float(np.max(probabilities)) * 100

    severity_colors = {
        "Fatal injury": "#F87171",
        "Serious Injury": "#FBBF24",
        "Slight Injury": "#2DD4BF"
    }

    severity_color = severity_colors.get(prediction, "#22D3EE")

    # Main prediction result
    with st.container(border=True):
        st.markdown("### 🎯 Investigation Result")

        st.markdown(
            f"""
            <div style="
                background: #172235;
                border-left: 5px solid {severity_color};
                border-radius: 12px;
                padding: 22px;
                margin: 8px 0;
            ">
                <div style="color:#94A3B8;font-size:14px;">
                    PREDICTED ACCIDENT SEVERITY
                </div>
                <div style="
                    color:{severity_color};
                    font-size:30px;
                    font-weight:800;
                    margin-top:8px;
                ">
                    {prediction}
                </div>
                <div style="color:#CBD5E1;font-size:14px;margin-top:8px;">
                    Highest predicted class probability: {confidence:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Probability cards
    st.markdown("### 📊 Severity Probability Distribution")

    probability_columns = st.columns(len(CLASSES))

    for index, (_, item) in enumerate(
        probability_df.iterrows()
    ):
        severity = item["Severity"]
        percentage = float(item["Probability (%)"])
        color = severity_colors.get(severity, "#22D3EE")

        with probability_columns[index]:
            with st.container(border=True):
                st.caption(severity)
                st.markdown(
                    f"<h2 style='color:{color};margin:0;'>"
                    f"{percentage:.2f}%</h2>",
                    unsafe_allow_html=True
                )
                st.progress(min(percentage / 100, 1.0))

    # Accident details
    st.markdown("### 🚗 Accident Information")

    with st.expander("View entered accident details"):
        details_df = row.T.copy()
        details_df.columns = ["Entered value"]

        st.dataframe(
            details_df,
            use_container_width=True
        )

    # SHAP findings
    st.markdown("### 🔍 Explainable AI Findings")

    if explanation is None or explanation.empty:
        st.info(
            "The prediction is available, but a SHAP summary "
            "could not be generated."
        )
        supporting = pd.DataFrame()
        opposing = pd.DataFrame()

    else:
        supporting = explanation[
            explanation["SHAP value"] > 0
        ].nlargest(5, "SHAP value")

        opposing = explanation[
            explanation["SHAP value"] < 0
        ].nsmallest(3, "SHAP value")

        support_col, oppose_col = st.columns(2)

        with support_col:
            with st.container(border=True):
                st.markdown("#### 🟢 Supports prediction")

                if supporting.empty:
                    st.caption("No positive contributions identified.")
                else:
                    for _, item in supporting.iterrows():
                        feature = (
                            str(item["Feature"])
                            .replace("categorical__", "")
                            .replace("remainder__", "")
                            .replace("numeric__", "")
                            .replace("_", " ")
                        )
                        st.write(f"**{feature}**")
                        st.caption(
                            f"SHAP contribution: "
                            f"+{item['SHAP value']:.5f}"
                        )

        with oppose_col:
            with st.container(border=True):
                st.markdown("#### 🔴 Opposes prediction")

                if opposing.empty:
                    st.caption("No negative contributions identified.")
                else:
                    for _, item in opposing.iterrows():
                        feature = str(item["Feature"]).replace(
                            "_", " "
                        )
                        st.write(f"**{feature}**")
                        st.caption(
                            f"SHAP contribution: "
                            f"{item['SHAP value']:.5f}"
                        )

    # Downloadable investigation report
    st.markdown("### 📥 Investigation Report Downloads")

    report = [
        "ROAD ACCIDENT INVESTIGATION SUMMARY",
        "=" * 42,
        f"Predicted severity: {prediction}",
        f"Highest predicted class probability: {confidence:.2f}%",
        "",
        "MODEL PROBABILITIES:"
    ]

    report.extend([
        f"- {r['Severity']}: {r['Probability (%)']:.2f}%"
        for _, r in probability_df.iterrows()
    ])

    report.extend([
        "",
        "TOP FEATURES SUPPORTING THE PREDICTED CLASS:"
    ])

    if not supporting.empty:
        report.extend([
            f"- {r['Feature']}: +{r['SHAP value']:.6f}"
            for _, r in supporting.iterrows()
        ])
    else:
        report.append("- No positive contributions identified.")

    report.extend([
        "",
        "TOP FEATURES PUSHING AGAINST THE PREDICTED CLASS:"
    ])

    if not opposing.empty:
        report.extend([
            f"- {r['Feature']}: {r['SHAP value']:.6f}"
            for _, r in opposing.iterrows()
        ])
    else:
        report.append("- No negative contributions identified.")

    report.extend([
        "",
        "LIMITATIONS:",
        "This is an experimental model-based prediction.",
        "SHAP explains model behaviour, not actual accident causation.",
        "This system must not guide emergency or professional decisions."
    ])

    # Generate downloadable PDF investigation report
    from io import BytesIO
    from datetime import datetime
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle
    )

    pdf_buffer = BytesIO()

    pdf_doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.7 * cm
    )

    pdf_styles = getSampleStyleSheet()
    pdf_story = []

    pdf_story.append(
        Paragraph(
            "ROAD ACCIDENT INVESTIGATION REPORT",
            pdf_styles["Title"]
        )
    )

    pdf_story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            pdf_styles["Normal"]
        )
    )

    pdf_story.append(Spacer(1, 16))

    # Prediction summary
    pdf_story.append(
        Paragraph("1. Prediction Summary", pdf_styles["Heading2"])
    )

    pdf_story.append(
        Paragraph(
            f"<b>Predicted Severity:</b> {escape(str(prediction))}<br/>"
            f"<b>Model Confidence:</b> {confidence:.2f}%",
            pdf_styles["Normal"]
        )
    )

    # Risk score
    pdf_probability_map = dict(zip(CLASSES, probabilities))

    pdf_risk_score = round(
        pdf_probability_map.get("Fatal injury", 0) * 100
        + pdf_probability_map.get("Serious Injury", 0) * 50
    )

    if pdf_risk_score >= 60:
        pdf_risk_category = "High"
    elif pdf_risk_score >= 30:
        pdf_risk_category = "Medium"
    else:
        pdf_risk_category = "Low"

    pdf_story.append(Spacer(1, 10))
    pdf_story.append(
        Paragraph("2. Accident Risk Assessment", pdf_styles["Heading2"])
    )

    pdf_story.append(
        Paragraph(
            f"<b>Risk Score:</b> {pdf_risk_score}/100<br/>"
            f"<b>Risk Category:</b> {pdf_risk_category}",
            pdf_styles["Normal"]
        )
    )

    # Probability table
    pdf_story.append(Spacer(1, 12))
    pdf_story.append(
        Paragraph("3. Severity Probabilities", pdf_styles["Heading2"])
    )

    probability_data = [
        ["Severity", "Probability"]
    ]

    for _, item in probability_df.iterrows():
        probability_data.append([
            str(item["Severity"]),
            f"{item['Probability (%)']:.2f}%"
        ])

    probability_table = Table(
        probability_data,
        colWidths=[9 * cm, 6 * cm]
    )

    probability_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))

    pdf_story.append(probability_table)

    # Accident details
    pdf_story.append(Spacer(1, 12))
    pdf_story.append(
        Paragraph("4. Accident Details", pdf_styles["Heading2"])
    )

    detail_data = [["Feature", "Entered Value"]]

    for feature, value in row.iloc[0].items():
        detail_data.append([
            Paragraph(escape(str(feature)), pdf_styles["Normal"]),
            Paragraph(escape(str(value)), pdf_styles["Normal"])
        ])

    detail_table = Table(
        detail_data,
        colWidths=[7 * cm, 9 * cm],
        repeatRows=1
    )

    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))

    pdf_story.append(detail_table)

    # SHAP findings
    pdf_story.append(Spacer(1, 12))
    pdf_story.append(
        Paragraph("5. Explainable AI Findings (SHAP)", pdf_styles["Heading2"])
    )

    pdf_story.append(
        Paragraph("Factors supporting the prediction:", pdf_styles["Heading3"])
    )

    if not supporting.empty:
        for _, item in supporting.iterrows():
            feature = escape(str(item["Feature"]))
            value = float(item["SHAP value"])
            pdf_story.append(
                Paragraph(
                    f"- {feature}: +{value:.5f}",
                    pdf_styles["Normal"]
                )
            )
    else:
        pdf_story.append(
            Paragraph("No positive contributions identified.", pdf_styles["Normal"])
        )

    pdf_story.append(Spacer(1, 6))
    pdf_story.append(
        Paragraph("Factors opposing the prediction:", pdf_styles["Heading3"])
    )

    if not opposing.empty:
        for _, item in opposing.iterrows():
            feature = escape(str(item["Feature"]))
            value = float(item["SHAP value"])
            pdf_story.append(
                Paragraph(
                    f"- {feature}: {value:.5f}",
                    pdf_styles["Normal"]
                )
            )
    else:
        pdf_story.append(
            Paragraph("No negative contributions identified.", pdf_styles["Normal"])
        )

    # Limitations
    pdf_story.append(Spacer(1, 15))
    pdf_story.append(
        Paragraph("6. Limitations and Disclaimer", pdf_styles["Heading2"])
    )

    pdf_story.append(
        Paragraph(
            "This is an experimental model-based prediction. "
            "Model probabilities are not guarantees. SHAP explains "
            "model behaviour and does not establish actual accident causes. "
            "This system must not guide emergency or professional decisions.",
            pdf_styles["Normal"]
        )
    )

    pdf_doc.build(pdf_story)

    pdf_report_bytes = pdf_buffer.getvalue()
    pdf_buffer.close()


    download_col1, download_col2, download_col3 = st.columns(3)

    with download_col1:
        st.download_button(
            "📄 Download Investigation Report",
            data="\n".join(report).encode("utf-8"),
            file_name="accident_investigation_summary.txt",
            mime="text/plain",
            use_container_width=True
        )

    with download_col2:
        if explanation is not None and not explanation.empty:
            st.download_button(
                "📊 Download SHAP Explanation CSV",
                data=explanation.to_csv(index=False).encode("utf-8"),
                file_name="accident_shap_explanation.csv",
                mime="text/csv",
                use_container_width=True
            )

    with download_col3:
        st.download_button(
            "📕 Download PDF Report",
            data=pdf_report_bytes,
            file_name="accident_investigation_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    st.caption(
        "Educational prototype only. Model probabilities are not "
        "guarantees, and SHAP contributions do not establish accident causes."
    )




def global_shap():
    st.subheader("Global SHAP Feature Importance")
    try:
        import shap
        sample = accidents[INPUT_COLUMNS].dropna(how="all").sample(
            n=min(150, len(accidents)), random_state=42
        )
        transformed = model.named_steps["preprocessor"].transform(sample)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        explainer = shap.TreeExplainer(model.named_steps["classifier"])
        values = np.asarray(explainer.shap_values(transformed))
        if values.ndim == 3:
            if values.shape[-1] == len(CLASSES):
                importance = np.mean(np.abs(values), axis=(0, 2))
            elif values.shape[0] == len(CLASSES):
                importance = np.mean(np.abs(values), axis=(0, 1))
            else:
                st.info("Could not interpret SHAP output shape.")
                return
        else:
            importance = np.mean(np.abs(values), axis=0)
        names = model.named_steps["preprocessor"].get_feature_names_out()
        result = pd.DataFrame({"Feature": names, "Mean absolute SHAP value": importance})
        result = result.nlargest(15, "Mean absolute SHAP value").sort_values("Mean absolute SHAP value")
        st.caption("Importance over a sample of historical records. This describes model behavior, not accident causes.")
        st.bar_chart(result.set_index("Feature")["Mean absolute SHAP value"])
        st.dataframe(result.sort_values("Mean absolute SHAP value", ascending=False),
                     use_container_width=True, hide_index=True)
    except Exception as exc:
        st.warning(f"Global SHAP could not be displayed: {exc}")


# ==========================================
# AI-BASED ROAD SAFETY RECOMMENDATIONS
# ==========================================

def generate_safety_recommendations(values):

    recommendations = []

    weather = str(
        values.get("Weather_conditions", "")
    ).lower()

    road_surface = str(
        values.get("Road_surface_type", "")
    ).lower()

    light = str(
        values.get("Light_conditions", "")
    ).lower()

    hour = int(values.get("Accident_hour", 12) or 12)

    vehicles = int(
        values.get("Number_of_vehicles_involved", 1) or 1
    )

    casualties = int(
        values.get("Number_of_casualties", 0) or 0
    )

    # Weather-based suggestions
    if any(word in weather for word in ["rain", "storm"]):
        recommendations.append(
            "🌧️ Wet-weather conditions: Reduce speed, "
            "increase following distance and avoid sudden braking."
        )

    elif "fog" in weather:
        recommendations.append(
            "🌫️ Foggy conditions: Use appropriate fog lights, "
            "maintain a safe distance and drive slowly."
        )

    # Road surface suggestions
    if any(word in road_surface for word in ["wet", "slippery"]):
        recommendations.append(
            "🛣️ Road surface: Maintain tyre grip, "
            "avoid sudden steering and brake gently."
        )

    # Lighting and night-time suggestions
    if any(word in light for word in ["dark", "night", "unlit"]):
        recommendations.append(
            "🌙 Low-light conditions: Improve road visibility, "
            "use appropriate headlights and reduce speed."
        )

    elif hour >= 19 or hour <= 5:
        recommendations.append(
            "🌃 Night-time travel: Stay alert, "
            "use headlights and watch for pedestrians."
        )

    # Multiple vehicles
    if vehicles >= 3:
        recommendations.append(
            "🚗 Multiple vehicles: Maintain safe following "
            "distance and avoid unsafe lane changes."
        )

    # Casualty count
    if casualties >= 2:
        recommendations.append(
            "🚑 Multiple casualties recorded: "
            "Ensure prompt professional medical assessment "
            "and emergency assistance where needed."
        )

    # Default recommendation
    if not recommendations:
        recommendations.append(
            "✅ General safety: Follow speed limits, "
            "wear seat belts and maintain safe driving distance."
        )

    return recommendations


tabs = st.tabs([
    "Predict & What-if",
    "Dashboard",
    "Risk Pattern Explorer",
    "Similar Cases & Batch",
    "ANN vs CatBoost",
    "Computer Vision",
    "Prediction History"
])

with tabs[0]:
    submitted, values = input_form("main_prediction", schema["example_values"])

    if submitted:
        st.session_state["saved_prediction_values"] = values

        # Save prediction to history database
        _, history_prediction, history_probabilities = predict_one(values)

        save_prediction_history(
            values,
            history_prediction,
            history_probabilities
        )

        st.success("Prediction saved to history successfully!")


    if "saved_prediction_values" in st.session_state:
        values = st.session_state["saved_prediction_values"]
        row, prediction, probabilities = show_prediction(values)

        st.markdown("### Explain this prediction")
        st.caption("SHAP is calculated only when you request it, to reduce memory use.")
        if st.button("Run SHAP Explanation", key="run_prediction_shap"):
            explanation_table = shap_explanation(row, prediction)
        else:
            explanation_table = None
            st.info("Click **Run SHAP Explanation** to calculate feature contributions.")

        simple_prediction_explanation(
            prediction, probabilities, explanation_table
        )

        show_investigation_summary(
            row, prediction, probabilities, explanation_table
        )

        # AI-Based Road Safety Recommendations
        st.divider()
        st.markdown("## 🛡️ AI-Based Safety Recommendations")

        safety_recommendations = generate_safety_recommendations(
            values
        )

        st.caption(
            "Suggestions are generated from entered accident conditions. "
            "They are general safety guidance, not confirmed accident causes."
        )

        for recommendation in safety_recommendations:
            st.info(recommendation)

        st.divider()

        st.markdown("## 🛣️ What-if Simulation")
        st.caption("Modify accident conditions and compare the original prediction with a new hypothetical scenario.")

        with st.container(border=True):
            st.markdown("### ⚙️ Simulation Controls")

            whatif = dict(values)

            w1, w2, w3 = st.columns(3)

            with w1:
                st.markdown("**🌦️ Weather Conditions**")
                if "Weather_conditions" in schema["categories"]:
                    weather_options = schema["categories"]["Weather_conditions"]
                    whatif["Weather_conditions"] = st.selectbox(
                        "What-if weather",
                        weather_options,
                        index=weather_options.index(values["Weather_conditions"]),
                        key="whatif_weather"
                    )

            with w2:
                st.markdown("**🕒 Accident Time**")
                whatif["Accident_hour"] = st.slider(
                    "What-if accident hour",
                    0, 23,
                    int(values.get("Accident_hour", 12)),
                    key="whatif_hour"
                )

            with w3:
                st.markdown("**🚗 Vehicles Involved**")
                whatif["Number_of_vehicles_involved"] = st.slider(
                    "What-if vehicles involved",
                    1, 10,
                    int(values.get("Number_of_vehicles_involved", 2)),
                    key="whatif_vehicles"
                )

        _, changed_prediction, changed_probabilities = predict_one(whatif)

        st.markdown("### 📊 Prediction Comparison")

        result1, result2 = st.columns(2)

        with result1:
            st.metric("Original Prediction", prediction)

        with result2:
            st.metric("What-if Prediction", changed_prediction)

        st.markdown("### Severity Probability Analysis")


        severity_colors = {
            "Fatal injury": "#F87171",
            "Serious Injury": "#FBBF24",
            "Slight Injury": "#2DD4BF"
        }

        for severity, original_probability, changed_probability in zip(
            CLASSES, probabilities, changed_probabilities
        ):
            color = severity_colors.get(severity, "#22D3EE")

            original_pct = float(original_probability) * 100
            changed_pct = float(changed_probability) * 100
            difference = changed_pct - original_pct

            st.markdown(f"### {severity}")

            col1, col2 = st.columns(2)

            with col1:
                st.caption("Original probability")
                st.markdown(
                    f'<div style="background:#263449;border-radius:20px;height:12px;">'
                    f'<div style="background:{color};width:{original_pct}%;height:12px;'
                    f'border-radius:20px;"></div></div>',
                    unsafe_allow_html=True
                )
                st.write(f"{original_pct:.2f}%")

            with col2:
                st.caption("What-if probability")
                st.markdown(
                    f'<div style="background:#263449;border-radius:20px;height:12px;">'
                    f'<div style="background:{color};width:{changed_pct}%;height:12px;'
                    f'border-radius:20px;"></div></div>',
                    unsafe_allow_html=True
                )
                st.write(f"{changed_pct:.2f}%")

            if difference > 0:
                st.warning(f"Probability increased by {difference:.2f} percentage points")
            elif difference < 0:
                st.success(f"Probability decreased by {abs(difference):.2f} percentage points")
            else:
                st.info("No change in probability")

            st.divider()


        original_percentages = probabilities * 100
        changed_percentages = changed_probabilities * 100

        difference_percentages = (
            changed_percentages - original_percentages
        )

        comparison = pd.DataFrame({
            "Severity": CLASSES,
            "Original (%)": np.round(original_percentages, 2),
            "What-if (%)": np.round(changed_percentages, 2),
            "Change (percentage points)": np.round(
                difference_percentages, 2
            )
        })


        with st.expander("View detailed probability table"):
            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )
    else:
        st.info("Fill the form and select Predict severity to see the prediction, SHAP explanation, and what-if comparison.")

with tabs[1]:
    st.header("Dataset Data Quality Summary")
    missing = int(accidents.isna().sum().sum())
    duplicates = int(accidents.duplicated().sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total rows", f"{len(accidents):,}")
    m2.metric("Total columns", f"{accidents.shape[1]:,}")
    m3.metric("Missing values", f"{missing:,}")
    m4.metric("Duplicate rows", f"{duplicates:,}")
    st.subheader("Missing values by column")
    missing_by_col = accidents.isna().sum().sort_values(ascending=False)
    st.dataframe(missing_by_col[missing_by_col > 0].rename("Missing count").to_frame(),
                 use_container_width=True)
    st.divider()
    st.header("Model Performance & Evaluation")
    st.caption(
        "Values below are loaded from the original project CSV evaluation artifacts. "
        "They are historical experiment results, not live outcomes."
    )

    # Model comparison results recovered from the original project folder.

    # Professional Model Performance Comparison
    if MODEL_COMPARISON_PATH.exists():
        try:
            metrics = pd.read_csv(MODEL_COMPARISON_PATH)

            st.subheader("Historical Model Experiments")
            st.caption(
                "These results represent earlier model experiments. "
                "They are not directly comparable with the final CatBoost test evaluation."
            )

            st.dataframe(
                metrics,
                use_container_width=True,
                hide_index=True
            )

            def plot_horizontal_metrics(data, columns, title, xlabel):
                plot_data = data.set_index("Model")[columns].apply(
                    pd.to_numeric, errors="coerce"
                ).dropna(how="all")

                if plot_data.empty:
                    st.info(f"No valid values available for {title}.")
                    return

                plot_data = plot_data.fillna(0)

                fig, ax = plt.subplots(
                    figsize=(9, max(2.5, len(plot_data) * 0.65)),
                    dpi=100
                )

                fig.patch.set_facecolor("#0e1117")
                ax.set_facecolor("#0e1117")

                colors = [
                    "#38bdf8", "#818cf8", "#34d399",
                    "#fbbf24", "#f472b6"
                ]

                positions = np.arange(len(plot_data))
                bar_height = 0.75 / len(columns)

                for i, col in enumerate(columns):
                    offset = (
                        i - (len(columns) - 1) / 2
                    ) * bar_height

                    bars = ax.barh(
                        positions + offset,
                        plot_data[col].values,
                        height=bar_height * 0.9,
                        label=col,
                        color=colors[i % len(colors)]
                    )

                    ax.bar_label(
                        bars,
                        fmt="%.2f",
                        padding=4,
                        color="white",
                        fontsize=8
                    )

                ax.set_yticks(positions)
                ax.set_yticklabels(
                    plot_data.index.astype(str),
                    color="white",
                    fontsize=9
                )

                max_value = plot_data.max().max()
                percentage_scale = max_value <= 1.05

                if percentage_scale:
                    ax.set_xlim(0, 1.15)
                    ax.xaxis.set_major_formatter(
                        plt.FuncFormatter(
                            lambda x, _: f"{x * 100:.0f}%"
                        )
                    )
                else:
                    ax.set_xlim(0, max(1, max_value * 1.2))
                    ax.xaxis.set_major_formatter(
                        plt.FuncFormatter(lambda x, _: f"{x:.0f}%")
                    )

                ax.set_title(
                    title,
                    color="white",
                    fontsize=12,
                    fontweight="bold",
                    pad=12
                )

                ax.set_xlabel(xlabel, color="white", fontsize=9)
                ax.tick_params(colors="white", labelsize=8)
                ax.grid(axis="x", color="#444444", alpha=0.4)
                ax.set_axisbelow(True)

                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_visible(False)

                ax.legend(
                    loc="lower right",
                    facecolor="#202631",
                    labelcolor="white",
                    fontsize=8
                )

                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            # Accuracy comparison
            if {"Model", "Accuracy"}.issubset(metrics.columns):
                st.markdown("### Accuracy Comparison")

                plot_horizontal_metrics(
                    metrics,
                    ["Accuracy"],
                    "Historical Model Accuracy",
                    "Accuracy"
                )

            # Class-wise recall
            recall_cols = [
                c for c in metrics.columns
                if "Recall" in c
            ]

            if recall_cols:
                st.markdown("### Class-wise Recall Comparison")

                plot_horizontal_metrics(
                    metrics,
                    recall_cols,
                    "Recall by Injury Severity",
                    "Recall"
                )

            # Class-wise F1-score
            f1_cols = [
                c for c in metrics.columns
                if c.endswith("F1")
            ]

            if f1_cols:
                st.markdown("### Class-wise F1-score Comparison")

                plot_horizontal_metrics(
                    metrics,
                    f1_cols,
                    "F1-score by Injury Severity",
                    "F1-score"
                )

        except Exception as exc:
            st.error(
                f"Could not read model comparison results: {exc}"
            )

    else:
        st.warning(
            "model_comparison_results.csv was not found beside this app."
        )


    # Final CatBoost model evaluation on held-out test data
    st.divider()
    st.subheader("Final CatBoost Model - Test Evaluation")

    catboost_metrics_path = APP_DIR / "catboost_test_metrics.csv"
    catboost_cm_path = APP_DIR / "catboost_confusion_matrix.csv"

    if catboost_metrics_path.exists() and catboost_cm_path.exists():
        try:
            cat_metrics = pd.read_csv(
                catboost_metrics_path,
                index_col=0
            )

            cat_cm = pd.read_csv(
                catboost_cm_path,
                index_col=0
            )

            st.caption(
                "Results from the saved CatBoost model evaluated on "
                "the held-out test dataset using a fatal-injury threshold of 0.35."
            )

            # Display overall accuracy
            if "accuracy" in cat_metrics.index:
                accuracy_value = float(
                    cat_metrics.loc["accuracy"].iloc[0]
                )
                st.metric(
                    "CatBoost Test Accuracy",
                    f"{accuracy_value * 100:.2f}%"
                )

            # Display class-wise evaluation
            st.markdown("### Class-wise Classification Report")

            display_metrics = cat_metrics.loc[
                cat_metrics.index.isin([
                    "Fatal injury",
                    "Serious Injury",
                    "Slight Injury",
                    "macro avg",
                    "weighted avg"
                ]),
                ["precision", "recall", "f1-score", "support"]
            ].copy()

            st.dataframe(
                display_metrics.round(3),
                width="stretch"
            )

            # Display CatBoost confusion matrix
            st.markdown("### CatBoost Confusion Matrix")

            st.caption(
                "Rows represent actual severity and columns represent predicted severity."
            )

            st.dataframe(
                cat_cm,
                width="stretch"
            )

        except Exception as exc:
            st.error(
                f"Could not load CatBoost evaluation results: {exc}"
            )

    else:
        st.warning(
            "CatBoost evaluation CSV files were not found in the project folder."
        )



    st.warning(
        "Fatal-injury detection is weak in the recovered experiments. "
        "Do not use these predictions for real-world emergency decisions."
    )

    # Fatal-injury threshold trade-off.
    st.divider()
    st.subheader("Fatal-injury threshold analysis")
    if FATAL_THRESHOLD_PATH.exists():
        try:
            threshold_df = pd.read_csv(FATAL_THRESHOLD_PATH)
            st.dataframe(threshold_df, use_container_width=True, hide_index=True)

            if "Threshold" in threshold_df.columns:
                chart_cols = [
                    c for c in [
                        "Fatal_Precision",
                        "Fatal_Recall",
                        "Fatal_F1"
                    ]
                    if c in threshold_df.columns
                ]

                if chart_cols:
                    plot_df = threshold_df[
                        ["Threshold"] + chart_cols
                    ].copy()

                    plot_df = plot_df.apply(
                        pd.to_numeric, errors="coerce"
                    ).dropna(subset=["Threshold"])

                    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=100)

                    fig.patch.set_facecolor("#0e1117")
                    ax.set_facecolor("#0e1117")

                    colors = ["#38bdf8", "#34d399", "#fbbf24"]

                    for i, col in enumerate(chart_cols):
                        ax.plot(
                            plot_df["Threshold"],
                            plot_df[col],
                            marker="o",
                            markersize=5,
                            linewidth=2,
                            label=col.replace("Fatal_", ""),
                            color=colors[i % len(colors)]
                        )

                    ax.set_title(
                        "Fatal Injury: Threshold Performance",
                        color="white",
                        fontsize=12,
                        fontweight="bold",
                        pad=12
                    )

                    ax.set_xlabel("Classification Threshold", color="white")
                    ax.set_ylabel("Performance Score", color="white")

                    ax.tick_params(colors="white")
                    ax.grid(color="#444444", alpha=0.4)

                    ax.set_ylim(0, 1.05)

                    ax.legend(
                        facecolor="#202631",
                        labelcolor="white"
                    )

                    for spine in ax.spines.values():
                        spine.set_visible(False)

                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                if chart_cols:
                    st.line_chart(threshold_df.set_index("Threshold")[chart_cols])
            st.caption(
                "Lower thresholds increase fatal-case recall but can create many false positives. "
                "This is an experimental trade-off, not a recommended operational threshold."
            )
        except Exception as exc:
            st.error(f"Could not read fatal threshold results: {exc}")
    else:
        st.info("fatal_threshold_analysis.csv was not found beside this app.")

    # Fairness results.

    # Professional Fairness Analysis Dashboard
    st.divider()
    st.subheader("Historical Fairness Analysis by Driver Sex")
    st.caption(
        "These results belong to an earlier model experiment, not the final CatBoost model. "
        "Group counts alone cannot establish model fairness."
    )

    st.caption(
        "Comparison of actual and predicted fatal cases across driver groups. "
        "These counts alone cannot establish model fairness."
    )

    if FAIRNESS_PATH.exists():
        try:
            fairness_df = pd.read_csv(FAIRNESS_PATH)

            required_cols = [
                "Driver_Sex",
                "Rows",
                "Actual_Fatal_Cases",
                "Predicted_Fatal_Cases"
            ]

            missing = [
                c for c in required_cols
                if c not in fairness_df.columns
            ]

            if missing:
                st.error(
                    "Missing fairness columns: " + ", ".join(missing)
                )
            else:
                for col in required_cols[1:]:
                    fairness_df[col] = pd.to_numeric(
                        fairness_df[col], errors="coerce"
                    ).fillna(0)

                # Fairness KPI cards
                total_rows = int(fairness_df["Rows"].sum())
                actual_fatal = int(
                    fairness_df["Actual_Fatal_Cases"].sum()
                )
                predicted_fatal = int(
                    fairness_df["Predicted_Fatal_Cases"].sum()
                )

                k1, k2, k3 = st.columns(3)

                k1.metric("Total records", f"{total_rows:,}")
                k2.metric("Actual fatal cases", f"{actual_fatal:,}")
                k3.metric("Predicted fatal cases", f"{predicted_fatal:,}")

                st.divider()

                # Group-wise fairness comparison
                st.markdown("### Actual vs Predicted Fatal Cases")

                fig, ax = plt.subplots(figsize=(8, 3.5), dpi=100)

                fig.patch.set_facecolor("#0e1117")
                ax.set_facecolor("#0e1117")

                positions = np.arange(len(fairness_df))
                width = 0.35

                actual_bars = ax.bar(
                    positions - width / 2,
                    fairness_df["Actual_Fatal_Cases"],
                    width,
                    label="Actual Fatal Cases",
                    color="#38bdf8"
                )

                predicted_bars = ax.bar(
                    positions + width / 2,
                    fairness_df["Predicted_Fatal_Cases"],
                    width,
                    label="Predicted Fatal Cases",
                    color="#f59e0b"
                )

                ax.set_xticks(positions)
                ax.set_xticklabels(
                    fairness_df["Driver_Sex"].astype(str),
                    color="white"
                )

                ax.set_ylabel("Number of Cases", color="white")
                ax.set_title(
                    "Fatal Cases by Driver Group",
                    color="white",
                    fontsize=12,
                    fontweight="bold",
                    pad=12
                )

                ax.tick_params(colors="white")
                ax.bar_label(actual_bars, padding=3, color="white")
                ax.bar_label(predicted_bars, padding=3, color="white")

                ax.grid(axis="y", color="#444444", alpha=0.4)
                ax.set_axisbelow(True)

                ax.legend(
                    facecolor="#202631",
                    labelcolor="white"
                )

                for spine in ax.spines.values():
                    spine.set_visible(False)

                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

                # Fairness results table
                st.markdown("### Group-wise Results")

                st.dataframe(
                    fairness_df[required_cols],
                    use_container_width=True,
                    hide_index=True
                )

                # Important model limitation
                st.warning(
                    "The evaluation reports zero predicted fatal cases "
                    "across all driver groups. The model missed the actual "
                    "fatal cases in this evaluation subset. This is a serious "
                    "model limitation and does not demonstrate fairness."
                )

        except Exception as exc:
            st.error(
                f"Could not read fairness results: {exc}"
            )
    else:
        st.info(
            "fairness_check_results.csv was not found beside this app."
        )

    # Monitoring demonstration.
    
    # Professional Model Monitoring Dashboard
    st.divider()
    st.subheader("Historical Model Monitoring Snapshot")
    st.caption(
        "Demonstration monitoring results from previously recorded predictions. "
        "These metrics are not live CatBoost monitoring and do not establish model drift."
    )

    if MONITORING_PATH.exists():
        try:
            monitoring_df = pd.read_csv(MONITORING_PATH)

            total_records = len(monitoring_df)

            status_counts = (
                monitoring_df["Monitoring_Status"]
                .astype(str).str.strip().str.lower()
                .value_counts()
                if "Monitoring_Status" in monitoring_df.columns
                else pd.Series(dtype=int)
            )

            low_count = sum(
                count for status, count in status_counts.items()
                if "low" in status
            )

            confidence_cols = [
                c for c in monitoring_df.columns
                if "confidence" in c.lower()
                and pd.api.types.is_numeric_dtype(monitoring_df[c])
            ]

            avg_confidence = (
                monitoring_df[confidence_cols[0]].mean()
                if confidence_cols and total_records > 0
                else None
            )

            # Monitoring KPI cards
            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Records monitored",
                f"{total_records:,}"
            )

            m2.metric(
                "Low-confidence records",
                f"{low_count:,}"
            )

            m3.metric(
                "Average confidence",
                f"{avg_confidence:.2f}%"
                if avg_confidence is not None
                else "Not available"
            )

            st.divider()

            # Monitoring status
            st.markdown("#### Monitoring status")


            if status_counts.empty:
                st.info("No monitoring status information is available.")
            else:
                st.markdown("#### Monitoring status chart")

                status_df = status_counts.rename_axis(
                    "Monitoring Status"
                ).reset_index(name="Number of Records")

                fig, ax = plt.subplots(figsize=(7, 3))


                # Create a compact monitoring chart

                # Compact dark-theme monitoring chart
                fig, ax = plt.subplots(figsize=(6, 1.8), dpi=100)

                fig.patch.set_facecolor("#0e1117")
                ax.set_facecolor("#0e1117")

                bars = ax.barh(
                    status_df["Monitoring Status"].astype(str),
                    status_df["Number of Records"],
                    height=0.4,
                    color="#38bdf8"
                )

                ax.set_title(
                    "Prediction Monitoring Status",
                    color="white",
                    fontsize=11,
                    fontweight="bold",
                    pad=10
                )

                ax.set_xlabel(
                    "Number of Records",
                    color="white",
                    fontsize=9
                )

                ax.tick_params(colors="white", labelsize=8)

                max_count = max(
                    1,
                    int(status_df["Number of Records"].max())
                )
                ax.set_xlim(0, max_count * 1.35)

                ax.bar_label(
                    bars,
                    padding=4,
                    color="white",
                    fontsize=9
                )

                ax.grid(
                    axis="x",
                    color="#444444",
                    alpha=0.5
                )

                ax.set_axisbelow(True)

                for spine in ax.spines.values():
                    spine.set_visible(False)

                fig.tight_layout()

                st.pyplot(fig, use_container_width=False)
                plt.close(fig)


            # Monitoring records
            with st.expander("View monitoring records"):
                st.dataframe(
                    monitoring_df,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as exc:
            st.error(f"Could not read monitoring results: {exc}")

    else:
        st.info(
            "accident_model_monitoring.csv was not found beside this app."
        )


    st.subheader("Confusion Matrix")

    st.caption(
        "Evaluation using held-out test data. "
        "Rows represent actual severity and columns represent predicted severity."
    )

    CONFUSION_PATH = APP_DIR / "confusion_matrix_results.csv"

    if CONFUSION_PATH.exists():
        try:
            from sklearn.metrics import confusion_matrix, classification_report
            from sklearn.metrics import ConfusionMatrixDisplay

            results_df = pd.read_csv(CONFUSION_PATH)

            class_order = [
                "Fatal injury",
                "Serious Injury",
                "Slight Injury"
            ]

            cm = confusion_matrix(
                results_df["Actual"],
                results_df["Predicted"],
                labels=class_order
            )


            # Compact professional confusion matrix
            fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=100)

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=class_order
            )

            display.plot(
                cmap="YlGnBu",
                values_format="d",
                ax=ax,
                colorbar=False
            )

            # Professional styling
            fig.patch.set_facecolor("#0e1117")
            ax.set_facecolor("#0e1117")

            ax.set_title(
                "Historical Random Forest - Confusion Matrix",
                fontsize=10,
                fontweight="bold",
                color="white",
                pad=12
            )

            ax.set_xlabel(
                "Predicted Severity",
                fontsize=9,
                color="white",
                labelpad=8
            )

            ax.set_ylabel(
                "Actual Severity",
                fontsize=9,
                color="white",
                labelpad=8
            )

            ax.tick_params(
                axis="both",
                labelsize=8,
                colors="white"
            )

            # Improve cell numbers
            for text in ax.texts:
                text.set_fontsize(9)
                text.set_fontweight("bold")

            # Remove unnecessary borders
            for spine in ax.spines.values():
                spine.set_visible(False)

            plt.tight_layout(pad=1.2)

            st.pyplot(fig, use_container_width=False)
            plt.close(fig)


            st.markdown("### Classification Report")

            report = classification_report(
                results_df["Actual"],
                results_df["Predicted"],
                labels=class_order,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(report).transpose()

            st.dataframe(
                report_df.round(3),
                use_container_width=True
            )

        except Exception as exc:
            st.error(f"Could not display confusion matrix: {exc}")

    else:
        st.warning(
            "confusion_matrix_results.csv was not found in the app folder."
        )
    st.divider()
    st.subheader("Global SHAP Feature Importance")
    st.caption("This calculation uses a sample of historical records and runs only when requested.")
    if st.button("Calculate Global SHAP", key="calculate_global_shap"):
        global_shap()

with tabs[2]:
    st.header("Risk Pattern Explorer")
    st.caption("Explore patterns in historical accident records. These charts show associations, not proven causes or future risk.")
    filtered = accidents.copy()
    f1, f2 = st.columns(2)
    with f1:
        days = ["All"] + sorted(filtered["Day_of_week"].dropna().astype(str).unique().tolist())
        selected_day = st.selectbox("Filter by day", days, key="risk_day")
    with f2:
        weathers = ["All"] + sorted(filtered["Weather_conditions"].dropna().astype(str).unique().tolist())
        selected_weather = st.selectbox("Filter by weather", weathers, key="risk_weather")
    if selected_day != "All":
        filtered = filtered[filtered["Day_of_week"].astype(str) == selected_day]
    if selected_weather != "All":
        filtered = filtered[filtered["Weather_conditions"].astype(str) == selected_weather]
    st.metric("Accident records in selection", f"{len(filtered):,}")
    st.subheader("Accident records by day")
    day_counts = filtered["Day_of_week"].value_counts().reindex(DAY_ORDER).dropna()
    st.bar_chart(day_counts)
    st.subheader("Accident records by hour")
    timed = add_time_fields(filtered)
    hour_counts = timed["Accident_hour"].dropna().astype(int).value_counts().reindex(range(24), fill_value=0)
    st.bar_chart(hour_counts)
    st.subheader("Recorded severity by weather condition")
    if {"Weather_conditions", "Accident_severity"}.issubset(filtered.columns):
        st.bar_chart(pd.crosstab(filtered["Weather_conditions"], filtered["Accident_severity"]))
    st.subheader("Accidents by Day and Hour")
    heat = pd.crosstab(timed["Day_of_week"], timed["Accident_hour"]).reindex(
        index=DAY_ORDER, columns=range(24), fill_value=0
    )
    fig, ax = plt.subplots(figsize=(15, 4.5))
    image = ax.imshow(heat.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(heat.index)), labels=heat.index)
    ax.set_xticks(range(24), labels=list(range(24)))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week")
    ax.set_title("Historical Accident Counts by Day and Hour")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            count = int(heat.iloc[i, j])
            text_color = "white" if count > heat.values.max() * 0.55 else "black"
            ax.text(j, i, str(count), ha="center", va="center", color=text_color, fontsize=7)
    fig.colorbar(image, ax=ax, label="Accident records")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


with tabs[3]:
    st.header("Similar Accident Cases")
    st.caption(
        "Historical accident records matching selected details. "
        "These are examples, not predictions or proof of cause."
    )

    similar_cols = [
        c for c in [
            "Day_of_week",
            "Weather_conditions",
            "Type_of_vehicle",
            "Types_of_Junction"
        ]
        if c in schema["categories"] and c in accidents.columns
    ]

    selected = {}
    ccols = st.columns(max(1, len(similar_cols)))

    for i, col in enumerate(similar_cols):
        opts = ["Any"] + list(schema["categories"][col])
        selected[col] = ccols[i].selectbox(
            col.replace("_", " "),
            opts,
            key=f"similar_{col}"
        )

    candidates = accidents.copy()

    for col, val in selected.items():
        if val != "Any":
            candidates = candidates[
                candidates[col].astype(str) == val
            ]

    st.metric(
        "Matching historical records",
        f"{len(candidates):,}"
    )

    show_cols = [
        c for c in [
            "Day_of_week",
            "Time",
            "Weather_conditions",
            "Type_of_vehicle",
            "Types_of_Junction",
            "Road_surface_type",
            "Accident_severity",
            "Number_of_vehicles_involved",
            "Number_of_casualties"
        ]
        if c in candidates.columns
    ]

    if not candidates.empty:
        st.subheader("Historical accident examples")
        st.dataframe(
            candidates[show_cols].head(10),
            use_container_width=True
        )
    else:
        st.info(
            "No matching historical accidents found. "
            "Try changing the filters."
        )

    st.divider()
    st.subheader("Batch CSV predictions")
    st.caption("Upload a CSV containing the model input columns. Extra columns are ignored; required input columns must be present.")
    uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"], key="batch_csv")

    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)

            if batch.empty:
                st.warning("The uploaded CSV file is empty.")

            else:
                missing_cols = [
                    c for c in INPUT_COLUMNS
                    if c not in batch.columns
                ]

                if missing_cols:
                    st.error(
                        "Missing required model columns: "
                        + ", ".join(missing_cols)
                    )

                else:
                    batch_input = batch[INPUT_COLUMNS].copy()

                    predictions = []
                    top_probabilities = []

                    for _, row in batch_input.iterrows():
                        _, prediction, probabilities = predict_one(
                            row.to_dict()
                        )

                        predictions.append(prediction)
                        top_probabilities.append(
                            round(float(max(probabilities)) * 100, 2)
                        )

                    batch["Predicted_severity"] = predictions
                    batch["Top_probability_percent"] = top_probabilities

                    st.success(
                        f"Successfully processed {len(batch)} accident records."
                    )

                    st.dataframe(
                        batch.head(20),
                        width="stretch"
                    )

                    st.download_button(
                        "Download predictions CSV",
                        batch.to_csv(index=False).encode("utf-8"),
                        file_name="accident_batch_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as exc:
            st.error(f"Could not process batch file: {exc}")


# ANN vs CatBoost Model Comparison Tab

with tabs[4]:

    st.header("ANN vs CatBoost - Model Comparison")

    st.caption(
        "Comparison of Machine Learning and Deep Learning "
        "models evaluated on the same held-out test dataset."
    )

    comparison = pd.DataFrame({
        "Model": ["CatBoost", "ANN"],
        "Accuracy": [70.37, 57.59],
        "Fatal Recall": [29.0, 10.0],
        "Serious Recall": [49.6, 61.0],
        "Slight Recall": [74.5, 58.0],
        "Macro F1": [43.6, 35.0]
    })

    st.subheader("Performance Comparison")

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


    st.subheader("Model Performance Comparison")

    metrics_to_plot = [
        "Accuracy",
        "Fatal Recall",
        "Serious Recall",
        "Slight Recall",
        "Macro F1"
    ]

    catboost_scores = comparison.loc[
        comparison["Model"] == "CatBoost",
        metrics_to_plot
    ].iloc[0].values

    ann_scores = comparison.loc[
        comparison["Model"] == "ANN",
        metrics_to_plot
    ].iloc[0].values

    positions = np.arange(len(metrics_to_plot))
    bar_height = 0.34

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=120)

    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b25")

    bars1 = ax.barh(
        positions - bar_height / 2,
        catboost_scores,
        bar_height,
        label="CatBoost (Machine Learning)",
        color="#38bdf8"
    )

    bars2 = ax.barh(
        positions + bar_height / 2,
        ann_scores,
        bar_height,
        label="ANN (Deep Learning)",
        color="#a78bfa"
    )

    for bars in [bars1, bars2]:
        for bar in bars:
            width = bar.get_width()

            ax.text(
                width + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold"
            )

    ax.set_yticks(positions)
    ax.set_yticklabels(
        metrics_to_plot,
        color="white",
        fontsize=10
    )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Performance Score (%)", color="white")
    ax.set_title(
        "CatBoost vs ANN Performance",
        color="white",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.tick_params(axis="x", colors="white")
    ax.grid(axis="x", color="#475569", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#475569")

    ax.legend(
        loc="lower right",
        facecolor="#202938",
        edgecolor="#475569",
        labelcolor="white",
        fontsize=9
    )

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)


    st.subheader("Key Findings")

    st.success(
        "CatBoost achieved better overall accuracy and macro F1 "
        "than ANN in this experiment."
    )

    st.info(
        "ANN achieved higher recall for Serious Injury, "
        "while CatBoost achieved higher recall for Fatal Injury "
        "and Slight Injury."
    )

    st.warning(
        "Fatal Injury detection remains weak in both models. "
        "These models are experimental and must not be used "
        "for real-world emergency decisions."
    )


    # ==========================================
    # INTERACTIVE MODEL PERFORMANCE MONITOR
    # ==========================================

    st.divider()
    st.subheader("📊 Interactive Model Performance Monitor")

    st.caption(
        "Select a model to inspect its recorded evaluation metrics."
    )

    selected_model = st.selectbox(
        "Select Model",
        ["CatBoost", "ANN"],
        key="performance_model_selector"
    )

    selected_metrics = comparison[
        comparison["Model"] == selected_model
    ].iloc[0]

    st.markdown(f"### {selected_model} Performance Overview")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        "Accuracy",
        f"{selected_metrics['Accuracy']:.2f}%"
    )

    metric_col2.metric(
        "Fatal Injury Recall",
        f"{selected_metrics['Fatal Recall']:.2f}%"
    )

    metric_col3.metric(
        "Serious Injury Recall",
        f"{selected_metrics['Serious Recall']:.2f}%"
    )

    metric_col4, metric_col5 = st.columns(2)

    metric_col4.metric(
        "Slight Injury Recall",
        f"{selected_metrics['Slight Recall']:.2f}%"
    )

    metric_col5.metric(
        "Macro F1 Score",
        f"{selected_metrics['Macro F1']:.2f}%"
    )

    st.markdown("### Model Assessment")

    if selected_model == "CatBoost":
        st.success(
            "CatBoost achieved higher overall accuracy and macro F1 "
            "in the recorded comparison."
        )
        st.info(
            "Its fatal injury recall is 29%, so it still misses "
            "many fatal-injury cases."
        )

    else:
        st.info(
            "ANN achieved higher Serious Injury recall "
            "than CatBoost in this experiment."
        )
        st.warning(
            "ANN achieved only 10% Fatal Injury recall "
            "and 35% Macro F1."
        )

    st.caption(
        "These are saved experimental evaluation results, "
        "not live monitoring or guarantees of future performance."
    )



# ==========================================
# COMPUTER VISION - VEHICLE DETECTION
# ==========================================

@st.cache_resource
def load_vehicle_model():
    from ultralytics import YOLO

    model_path = APP_DIR / "accident_vehicle_detection.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            "accident_vehicle_detection.pt was not found "
            "in the project folder."
        )

    return YOLO(str(model_path))


with tabs[5]:

    st.header("Computer Vision - Vehicle Detection")

    st.caption(
        "Upload a road traffic image to detect and count "
        "cars, motorcycles, buses and trucks using YOLO."
    )

    st.info(
        "This feature detects vehicles. It does not independently "
        "confirm whether an accident has occurred."
    )

    uploaded_image = st.file_uploader(
        "Upload a road traffic image",
        type=["jpg", "jpeg", "png"],
        key="vehicle_detection_upload"
    )

    if uploaded_image is not None:

        from PIL import Image

        image = Image.open(uploaded_image).convert("RGB")

        st.markdown("### Uploaded Image")
        st.image(image, use_container_width=True)

        if st.button("Detect Vehicles", key="run_vehicle_detection"):

            try:
                with st.spinner("Loading YOLO and detecting vehicles..."):

                    vehicle_model = load_vehicle_model()

                    results = vehicle_model.predict(
                        source=image,
                        conf=0.25,
                        verbose=False
                    )

                    result = results[0]

                    # Convert annotated image from BGR to RGB
                    annotated_image = result.plot()[:, :, ::-1]

                    # Vehicle classes in the COCO model
                    vehicle_classes = {
                        "car",
                        "motorcycle",
                        "bus",
                        "truck"
                    }

                    detections = []

                    for box in result.boxes:

                        class_id = int(box.cls[0])
                        class_name = result.names[class_id]
                        confidence = float(box.conf[0]) * 100

                        if class_name in vehicle_classes:

                            detections.append({
                                "Vehicle": class_name.title(),
                                "Confidence (%)": round(confidence, 2)
                            })

                st.success("Vehicle detection completed!")

                st.markdown("### Detection Results")

                st.image(
                    annotated_image,
                    caption="YOLO Vehicle Detection",
                    use_container_width=True
                )

                total_vehicles = len(detections)

                st.metric(
                    "Total Vehicles Detected",
                    total_vehicles
                )

                if detections:

                    detection_df = pd.DataFrame(detections)

                    vehicle_counts = (
                        detection_df["Vehicle"]
                        .value_counts()
                        .rename_axis("Vehicle Type")
                        .reset_index(name="Count")
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("#### Vehicle-wise Count")
                        st.dataframe(
                            vehicle_counts,
                            use_container_width=True,
                            hide_index=True
                        )

                    with col2:
                        st.markdown("#### Detection Details")
                        st.dataframe(
                            detection_df,
                            use_container_width=True,
                            hide_index=True
                        )

                    st.download_button(
                        "Download Detection Results CSV",
                        data=detection_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="vehicle_detection_results.csv",
                        mime="text/csv"
                    )

                else:
                    st.warning(
                        "No supported vehicles were detected "
                        "in this image."
                    )

            except Exception as exc:
                st.error(
                    f"Vehicle detection failed: {exc}"
                )

    else:
        st.info(
            "Please upload a JPG, JPEG or PNG image "
            "to start vehicle detection."
        )



# ==========================================
# PREDICTION HISTORY TAB
# ==========================================

with tabs[6]:

    st.markdown("## 📜 Accident Prediction History")

    st.caption(
        "View and download previously saved accident severity predictions."
    )

    try:
        conn = sqlite3.connect(HISTORY_DB_PATH)

        history_df = pd.read_sql_query(
            """
            SELECT
                id,
                prediction_date,
                predicted_severity,
                confidence,
                risk_score,
                risk_category
            FROM prediction_history
            ORDER BY id DESC
            """,
            conn
        )

        conn.close()

        if history_df.empty:
            st.info("No prediction history available yet.")

        else:
            # Summary metrics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Total Predictions", len(history_df))

            with col2:
                st.metric(
                    "High Risk Predictions",
                    int((history_df["risk_category"] == "High").sum())
                )

            with col3:
                st.metric(
                    "Average Confidence",
                    f"{history_df['confidence'].mean():.2f}%"
                )

            st.divider()

            # Severity filter
            severity_options = [
                "All",
                *sorted(history_df["predicted_severity"].dropna().unique())
            ]

            selected_severity = st.selectbox(
                "Filter by predicted severity",
                severity_options
            )

            filtered_df = history_df.copy()

            if selected_severity != "All":
                filtered_df = filtered_df[
                    filtered_df["predicted_severity"] == selected_severity
                ]

            st.markdown("### Saved Prediction Records")

            st.dataframe(
                filtered_df,
                use_container_width=True,
                hide_index=True
            )

            # CSV download
            st.download_button(
                "📥 Download Prediction History CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="accident_prediction_history.csv",
                mime="text/csv",
                use_container_width=True
            )

    except Exception as exc:
        st.error(f"Could not load prediction history: {exc}")


