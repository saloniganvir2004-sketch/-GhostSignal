import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

API = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="GhostSignal | Intelligence",
    page_icon="◈",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #e8eef8;
}

.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp small,
.stMarkdown,
[data-testid="stCaptionContainer"] {
    color: #cbd5e1;
}

h1, h2, h3, h4, h5 {
    color: #f1f5f9 !important;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

[data-testid="stMetric"] {
    background: #15243a;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263b58;
}

[data-testid="stMetricLabel"] p {
    color: #a9bdd6 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

[data-testid="stMetricDelta"] {
    color: #6ee7b7 !important;
}

.stSelectbox label,
.stRadio label,
.stTextInput label {
    color: #e2e8f0 !important;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #17263d;
    color: #f8fafc;
}

.stButton button {
    background: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 8px;
}

.stButton button:hover {
    background: #1d4ed8;
    color: #ffffff;
    border: none;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 8px;
}

hr {
    border-color: #334155;
}

</style>

<style>
/* Consistent dark interface */
.stApp {
    background: #0b1220;
    color: #e2e8f0;
}

/* Alerts */
[data-testid="stAlert"] {
    background: #172b43 !important;
    border: 1px solid #35516f !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div {
    color: #e2e8f0 !important;
}

/* Download buttons */
div[data-testid="stDownloadButton"] button {
    background: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
}
div[data-testid="stDownloadButton"] button p {
    color: #ffffff !important;
}

/* Other buttons */
.stButton button {
    color: #ffffff !important;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 8px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111c30;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0;
}
</style>

""", unsafe_allow_html=True)



def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1220",
        plot_bgcolor="#111c30",
        font=dict(color="#e2e8f0"),
        margin=dict(l=35, r=25, t=45, b=35)
    )
    return fig

@st.cache_data(ttl=60)
def load_data():
    response = requests.get(f"{API}/api/v1/dashboard", timeout=180)
    response.raise_for_status()
    return response.json()


st.sidebar.title("◈ GhostSignal")
st.sidebar.caption("INDUSTRIAL EQUIPMENT INTELLIGENCE")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Equipment Monitoring",
        "Sensor Forensics",
        "Equipment Health Analytics",
        "CSV Upload",
        "Model Performance"
    ]
)

st.sidebar.divider()
if st.sidebar.button("Refresh data", width="stretch"):
    st.cache_data.clear()
    st.rerun()

try:
    data = load_data()
    df = pd.DataFrame(data["results"])

    if df.empty:
        st.error("No prediction data available.")
        st.stop()

    df["status"] = df["status"].astype(str)
    df["engine_id"] = pd.to_numeric(df["engine_id"], errors="coerce")
    df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce")

    st.title("◈ GhostSignal")
    st.caption("INDUSTRIAL EQUIPMENT INTELLIGENCE")



    if page == "Sensor Forensics":
        st.subheader("Sensor Intelligence")
        st.caption("Machine-specific behavioural analysis against a healthy baseline.")

        try:
            baseline_response = requests.get(
                f"{API}/api/v1/intelligence/baseline", timeout=20
            )
            baseline_response.raise_for_status()
            baseline = baseline_response.json()

            a, b, c = st.columns(3)
            a.metric("Baseline observations", f'{baseline["observations"]:,}')
            b.metric("Monitored sensors", baseline["sensor_count"])
            c.metric("Baseline status", baseline["status"].upper())

            st.divider()
            st.markdown("### Analyse equipment sensor behaviour")
            st.info(
                "Upload a CSV containing engine_id, cycle and all 15 trained "
                "sensor columns. The analysis compares readings against the "
                "healthy equipment reference baseline."
            )

            forensic_file = st.file_uploader(
                "Upload sensor dataset",
                type=["csv"],
                key="forensic_upload"
            )

            if forensic_file is not None:
                forensic_preview = pd.read_csv(forensic_file)
                st.write(
                    f'{len(forensic_preview):,} readings | '
                    f'{len(forensic_preview.columns)} columns'
                )
                st.dataframe(forensic_preview.head(5), width="stretch")

                if st.button("Run Sensor Forensics", type="primary"):
                    with st.spinner("Analysing sensor behaviour..."):
                        forensic_file.seek(0)
                        response = requests.post(
                            f"{API}/api/v1/intelligence/analyze",
                            files={"file": (
                                forensic_file.name,
                                forensic_file.getvalue(),
                                "text/csv"
                            )},
                            timeout=120
                        )

                    if response.status_code != 200:
                        st.error(response.text)
                    else:
                        result = response.json()
                        st.success("Sensor analysis completed.")

                        x, y, z = st.columns(3)
                        x.metric("Risk classification", result["risk_level"])
                        y.metric(
                            "Abnormal readings",
                            result["abnormal_readings"]
                        )
                        z.metric(
                            "Longest abnormal run",
                            result["longest_abnormal_run"]
                        )

                        st.metric(
                            "Overall sensor deviation",
                            result["overall_deviation"]
                        )

                        sensor_df = pd.DataFrame(result["sensor_details"])

                        st.markdown("### Sensor Forensics")
                        fig = px.bar(
                            sensor_df.head(15).sort_values("mean_deviation"),
                            x="mean_deviation",
                            y="sensor",
                            orientation="h",
                            title="Sensor deviation from healthy baseline",
                            template="plotly_dark"
                        )
                        st.plotly_chart(style_chart(fig), width="stretch")

                        st.markdown("### Sensor-level evidence")
                        st.dataframe(
                            sensor_df,
                            width="stretch",
                            hide_index=True
                        )

                        st.markdown("### Maintenance investigation priorities")
                        for recommendation in result["investigation_recommendations"]:
                            st.warning(recommendation)

                        st.download_button(
                            "Download Sensor Forensics Report",
                            sensor_df.to_csv(index=False).encode("utf-8"),
                            file_name="ghostsignal_sensor_forensics.csv",
                            mime="text/csv"
                        )

                        st.caption(
                            "This is baseline-deviation analysis, not a confirmed "
                            "mechanical fault diagnosis. Investigate alerts before "
                            "taking maintenance action."
                        )

        except Exception as exc:
            st.error(f"Sensor intelligence connection failed: {exc}")

    elif page == "CSV Upload":

        st.subheader("Custom Equipment Data Analysis")
        st.write(
            "Upload your equipment sensor data for intelligent analysis."
        )

        st.info(
            "Required columns: engine_id, cycle, and all 15 trained sensor columns. "
            "Each engine needs at least 30 observations. Sensor units and meanings "
            "must be compatible with the training data."
        )

        uploaded = st.file_uploader("Upload equipment CSV", type=["csv"])

        if uploaded is not None:
            try:
                preview = pd.read_csv(uploaded)
                st.subheader("Dataset Preview")
                st.write(f"Rows: {len(preview):,} | Columns: {len(preview.columns)}")
                st.dataframe(preview.head(10), width="stretch")

                if st.button("Analyse uploaded data", type="primary"):
                    with st.spinner("Running GhostSignal inference..."):
                        uploaded.seek(0)
                        response = requests.post(
                            f"{API}/api/v1/upload/analyze",
                            files={"file": (
                                uploaded.name,
                                uploaded.getvalue(),
                                "text/csv"
                            )},
                            timeout=300
                        )

                    if response.status_code != 200:
                        st.error(response.json().get("detail", response.text))
                    else:
                        result = response.json()
                        custom_df = pd.DataFrame(result["results"])

                        st.success("Custom dataset analysis completed.")

                        a, b, c, d = st.columns(4)
                        a.metric("Engines", result["total_engines"])
                        b.metric("Windows", result["total_windows"])
                        c.metric("Anomalies", result["anomaly_count"])
                        d.metric("Normal", result["normal_count"])

                        st.subheader("Anomaly Score Distribution")
                        fig = px.histogram(
                            custom_df,
                            x="anomaly_score",
                            color="status",
                            template="plotly_dark"
                        )
                        fig.add_vline(
                            x=result["threshold"],
                            line_dash="dash",
                            annotation_text="Threshold"
                        )
                        st.plotly_chart(style_chart(fig), width="stretch")

                        st.subheader("Uploaded Dataset Predictions")
                        st.dataframe(
                            custom_df.drop(columns=["top_sensors"]),
                            width="stretch",
                            hide_index=True
                        )

                        st.download_button(
                            "Download custom prediction report",
                            custom_df.drop(columns=["top_sensors"]).to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="ghostsignal_custom_predictions.csv",
                            mime="text/csv"
                        )

                        st.warning(
                            "Predictions are generated using the configured equipment model. "
                            "They are experimental and are not validated for "
                            "arbitrary industrial equipment."
                        )

            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    elif page == "Dashboard":

        st.subheader("System Overview")

        a, b, c, d = st.columns(4)
        a.metric("Engines", data["total_engines"])
        b.metric("Analysis Windows", f'{data["total_windows"]:,}')
        c.metric("Anomalies", data["anomaly_count"])
        d.metric("Normal Windows", data["normal_count"])

        st.divider()
        left, right = st.columns(2)

        with left:
            st.subheader("Anomaly Score Distribution")
            fig = px.histogram(
                df, x="anomaly_score", color="status",
                nbins=40, template="plotly_dark"
            )
            fig.add_vline(
                x=data["threshold"], line_dash="dash",
                annotation_text="Detection threshold"
            )
            st.plotly_chart(style_chart(fig), width="stretch")

        with right:
            st.subheader("Prediction Distribution")
            counts = df["status"].value_counts().reset_index()
            counts.columns = ["Status", "Windows"]
            fig = px.pie(
                counts, names="Status", values="Windows",
                hole=.65, template="plotly_dark"
            )
            st.plotly_chart(style_chart(fig), width="stretch")

        st.subheader("Recent Predictions")
        st.dataframe(df.tail(20), width="stretch", hide_index=True)

    elif page == "Equipment Monitoring":
        st.subheader("Individual Equipment Monitoring")

        engines = sorted(df["engine_id"].dropna().unique())
        selected = st.selectbox("Select engine", engines)
        engine_df = df[df["engine_id"] == selected].sort_values("end_cycle")

        if len(engine_df) == 1:
            st.info("Only one analysis window is available for this engine. A historical trend cannot yet be established.")

        row = engine_df.iloc[-1]
        x, y, z = st.columns(3)
        x.metric("Latest Status", row["status"])
        y.metric("Latest Anomaly Score", f'{row["anomaly_score"]:.4f}')
        z.metric("Analysis Windows", len(engine_df))

        st.subheader("Anomaly Trend")
        if "end_cycle" in engine_df and len(engine_df) > 1:
            fig = px.line(
                engine_df, x="end_cycle", y="anomaly_score",
                markers=True, template="plotly_dark"
            )
            fig.add_hline(y=data["threshold"], line_dash="dash")
            st.plotly_chart(style_chart(fig), width="stretch")

        st.subheader("Engine Analysis Records")
        st.dataframe(engine_df, width="stretch", hide_index=True)

    elif page == "Equipment Health Analytics":
        st.subheader("Remaining Useful Life Analysis")

        if "remaining_useful_life" not in df.columns:
            st.warning("RUL information is not available in the API response.")
        else:
            rul_df = df.dropna(subset=["remaining_useful_life"]).copy()

            if rul_df.empty:
                st.warning("No RUL records available.")
            else:
                st.metric("Windows with RUL labels", len(rul_df))

                fig = px.scatter(
                    rul_df,
                    x="remaining_useful_life",
                    y="anomaly_score",
                    color="status",
                    opacity=.65,
                    template="plotly_dark",
                    labels={
                        "remaining_useful_life": "Remaining Useful Life (cycles)",
                        "anomaly_score": "Anomaly Score"
                    }
                )
                st.plotly_chart(style_chart(fig), width="stretch")

                st.subheader("RUL Summary")
                st.dataframe(
                    rul_df["remaining_useful_life"].describe().to_frame(),
                    width="stretch"
                )

    elif page == "Model Performance":
        st.subheader("Model Evaluation")

        if not {"actual_label", "predicted_label"}.issubset(df.columns):
            st.warning("Actual and predicted labels are required.")
        else:
            valid = df.dropna(subset=["actual_label", "predicted_label"])
            actual = valid["actual_label"].astype(int)
            predicted = valid["predicted_label"].astype(int)

            p, r, f, a = st.columns(4)
            p.metric("Precision", f"{precision_score(actual, predicted, zero_division=0):.3f}")
            r.metric("Recall", f"{recall_score(actual, predicted, zero_division=0):.3f}")
            f.metric("F1 Score", f"{f1_score(actual, predicted, zero_division=0):.3f}")
            a.metric("Accuracy", f"{accuracy_score(actual, predicted):.3f}")

            st.subheader("Confusion Matrix")
            matrix = confusion_matrix(actual, predicted, labels=[0, 1])
            fig = px.imshow(
                matrix, text_auto=True,
                x=["Predicted Normal", "Predicted Anomaly"],
                y=["Actual Normal", "Actual Anomaly"],
                color_continuous_scale="Blues",
                template="plotly_dark"
            )
            st.plotly_chart(style_chart(fig), width="stretch")

            if actual.nunique() == 2 and "anomaly_score" in valid:
                auc_value = roc_auc_score(actual, valid["anomaly_score"])
                st.metric("ROC-AUC", f"{auc_value:.4f}")

            st.warning(
                "These metrics evaluate window-level labels on FD001. "
                "They do not establish real-world industrial reliability."
            )

    st.divider()
    st.caption(
        "GhostSignal | Industrial Equipment Intelligence | "
        "Health indicators are experimental, not calibrated failure probabilities."
    )

    st.download_button(
        "Download prediction report (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="ghostsignal_predictions.csv",
        mime="text/csv"
    )

except requests.exceptions.RequestException:
    st.error("Cannot connect to the FastAPI backend. Start the backend first.")
except Exception as exc:
    st.error(f"Dashboard error: {exc}")


st.markdown("""
<style>
/* GHOSTSIGNAL READABILITY FIX */

/* Alerts and information boxes */
[data-testid="stAlert"],
[data-testid="stAlert"] *,
.stAlert,
.stAlert p {
    color: #172033 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #ffffff !important;
    color: #172033 !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploader"] *,
[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] small {
    color: #26364a !important;
}
[data-testid="stFileUploader"] section {
    background-color: #ffffff !important;
}

/* Input fields */
[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #172033 !important;
}
input, textarea {
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
}

/* Dropdown menus */
[role="listbox"],
[role="option"],
[role="option"] * {
    color: #172033 !important;
    background-color: #ffffff !important;
}

/* Tables and dataframes */
[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {
    color: #26364a !important;
}

/* Warning, success and error messages */
[data-testid="stAlert"] p,
[data-testid="stAlert"] div {
    opacity: 1 !important;
}

/* Keep normal dashboard text readable */
.stMarkdown, .stCaption {
    opacity: 1;
}
</style>
""", unsafe_allow_html=True)
