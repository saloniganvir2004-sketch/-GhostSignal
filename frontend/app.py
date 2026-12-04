from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from backend.custom_inference import CustomCSVInference
from backend.evaluation import evaluate_predictions
from backend.inference import GhostSignalInference
from backend.intelligence import analyze_sensor_behavior


MODEL_DIR = ROOT / "models"
BASELINE_PATH = MODEL_DIR / "healthy_baseline.json"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_ROWS = 100_000

st.set_page_config(
    page_title="GhostSignal | Equipment Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e8eef8; }
    h1, h2, h3, h4 { color: #f1f5f9 !important; }
    .stApp p, .stApp label, .stApp span, .stApp li,
    [data-testid="stCaptionContainer"] { color: #cbd5e1; }
    [data-testid="stSidebar"] { background: #111c30; }
    [data-testid="stSidebar"] * { color: #e2e8f0; }
    [data-testid="stMetric"] {
        background: #15243a; padding: 16px; border-radius: 10px;
        border: 1px solid #263b58;
    }
    [data-testid="stMetricLabel"] p { color: #a9bdd6 !important; }
    [data-testid="stMetricValue"] { color: #fff !important; }
    .stButton button, [data-testid="stDownloadButton"] button {
        background: #2563eb; color: #fff; border: 0; border-radius: 8px;
    }
    [data-testid="stAlert"] { background: #172b43; }
    [data-testid="stFileUploader"] {
        background: #fff; color: #172033; border-radius: 10px;
    }
    [data-testid="stFileUploader"] * { color: #26364a; }
    [data-baseweb="input"], [data-baseweb="select"] > div {
        background: #fff; color: #172033;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #334155; border-radius: 8px;
    }
    hr { border-color: #334155; }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1220",
        plot_bgcolor="#111c30",
        font=dict(color="#e2e8f0"),
        margin=dict(l=35, r=25, t=45, b=35),
    )
    return fig


@st.cache_resource(show_spinner="Loading the GhostSignal model...")
def get_inference_engine():
    """Load model and scaler once per running app process."""
    return GhostSignalInference()


@st.cache_resource(show_spinner="Preparing CSV analysis...")
def get_csv_analyzer():
    return CustomCSVInference(engine=get_inference_engine())


@st.cache_data(show_spinner=False)
def get_model_config():
    config_path = MODEL_DIR / "config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def get_healthy_baseline():
    if not BASELINE_PATH.exists():
        raise FileNotFoundError("The healthy reference baseline is missing.")
    with BASELINE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner="Evaluating NASA C-MAPSS FD001 benchmark...")
def get_fd001_benchmark():
    """Benchmark results are generated only when the user opens that page."""
    return get_inference_engine().evaluate_fd001()


def read_uploaded_csv(uploaded_file):
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("The uploaded CSV is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Maximum upload size is 25 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError(f"Could not read the CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("The uploaded CSV contains no data rows.")
    if len(frame) > MAX_UPLOAD_ROWS:
        raise ValueError(f"Maximum supported upload is {MAX_UPLOAD_ROWS:,} rows.")
    return frame


def show_empty_state(message, next_step=None):
    st.info(message)
    if next_step:
        st.caption(next_step)


def show_customer_disclaimer():
    st.caption(
        "Experimental decision-support output only. The model was trained on "
        "NASA C-MAPSS FD001 data; uploaded sensor units and operating conditions "
        "must be compatible. Results are not confirmed fault diagnoses, calibrated "
        "failure probabilities, or safety-critical maintenance instructions."
    )


# Streamlit session state is isolated per browser session. Customer results are
# deliberately kept in session memory only; they are not written to shared files.
st.session_state.setdefault("customer_analysis", None)
st.session_state.setdefault("forensics_analysis", None)

st.sidebar.title("◈ GhostSignal")
st.sidebar.caption("EQUIPMENT INTELLIGENCE")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Equipment Monitoring",
        "Sensor Forensics",
        "Equipment Health Analytics",
        "CSV Upload",
        "Model Performance",
    ],
)
st.sidebar.divider()
st.sidebar.caption("New workspace")
st.sidebar.caption("Customer results are session-only and are cleared when the session ends.")
if st.sidebar.button("Clear this session's results", use_container_width=True):
    st.session_state["customer_analysis"] = None
    st.session_state["forensics_analysis"] = None
    st.rerun()

st.title("◈ GhostSignal")
st.caption("INDUSTRIAL EQUIPMENT INTELLIGENCE")
st.divider()

customer = st.session_state.get("customer_analysis")
customer_df = (
    pd.DataFrame(customer["results"])
    if customer and customer.get("results")
    else pd.DataFrame()
)

if page == "Dashboard":
    st.subheader("Equipment Overview")
    if customer_df.empty:
        show_empty_state(
            "No equipment data has been analysed in this session.",
            "Go to CSV Upload to analyse a compatible equipment dataset. "
            "The dashboard will populate only after a successful upload.",
        )
        st.markdown("#### Available capabilities")
        a, b, c = st.columns(3)
        a.markdown("**Equipment monitoring**\n\nReview analysed engines and anomaly trends.")
        b.markdown("**Sensor forensics**\n\nCompare sensor readings with the configured reference baseline.")
        c.markdown("**Health analytics**\n\nExplore experimental health indicators and anomaly scores.")
    else:
        total_engines = int(customer_df["engine_id"].nunique())
        total_windows = len(customer_df)
        anomalies = int((customer_df["predicted_label"] == 1).sum())
        normal = total_windows - anomalies
        a, b, c, d = st.columns(4)
        a.metric("Engines analysed", total_engines)
        b.metric("Analysis windows", f"{total_windows:,}")
        c.metric("Anomalous windows", anomalies)
        d.metric("Normal windows", normal)

        left, right = st.columns(2)
        with left:
            st.markdown("#### Anomaly score distribution")
            fig = px.histogram(customer_df, x="anomaly_score", color="status", nbins=35)
            fig.add_vline(
                x=customer["threshold"],
                line_dash="dash",
                annotation_text="Model threshold",
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)
        with right:
            st.markdown("#### Prediction distribution")
            counts = customer_df["status"].value_counts().rename_axis("Status").reset_index(name="Windows")
            fig = px.pie(counts, names="Status", values="Windows", hole=0.62)
            st.plotly_chart(style_chart(fig), use_container_width=True)

        st.markdown("#### Latest analysis windows")
        st.dataframe(customer_df.tail(20), use_container_width=True, hide_index=True)
        show_customer_disclaimer()


elif page == "CSV Upload":
    st.subheader("Analyse Equipment Data")
    st.write(
        "Upload a CSV containing engine identifiers, cycle numbers, and the "
        "15 sensor measurements expected by the current model."
    )
    st.warning(
        "Compatibility requirement: the current model and scaler were trained "
        "on NASA C-MAPSS FD001. Sensor names alone are not sufficient; units, "
        "measurement definitions, sampling cadence and operating conditions "
        "must also be compatible. Do not use unrelated industrial data as if "
        "the predictions were validated."
    )
    with st.expander("Required CSV columns"):
        st.code(
            "engine_id, cycle, " + ", ".join(get_model_config()["active_sensors"]),
            language="text",
        )
        st.write(
            "Each engine requires at least 30 records. Engine IDs and cycle "
            "numbers must be positive integers, with no duplicate or missing "
            "cycle numbers within an engine."
        )

    uploaded = st.file_uploader(
        "Choose equipment CSV",
        type=["csv"],
        key="customer_csv_upload",
        help="Maximum file size: 25 MB.",
    )
    if uploaded is not None:
        try:
            preview = read_uploaded_csv(uploaded)
            st.markdown("#### Dataset preview")
            st.caption(f"{len(preview):,} rows · {len(preview.columns)} columns")
            st.dataframe(preview.head(10), use_container_width=True, hide_index=True)
            if st.button("Analyse uploaded equipment", type="primary"):
                with st.spinner("Validating data and running model inference..."):
                    result = get_csv_analyzer().analyze(preview)
                    st.session_state["customer_analysis"] = result
                st.success("Analysis completed. Your session dashboard has been updated.")
                st.rerun()
        except Exception as exc:
            st.error(str(exc))

    if customer:
        st.divider()
        st.markdown("#### Current session analysis")
        result_df = pd.DataFrame(customer["results"])
        a, b, c, d = st.columns(4)
        a.metric("Engines", customer["total_engines"])
        b.metric("Windows", customer["total_windows"])
        c.metric("Anomalous", customer["anomaly_count"])
        d.metric("Normal", customer["normal_count"])

        fig = px.histogram(result_df, x="anomaly_score", color="status", nbins=35)
        fig.add_vline(x=customer["threshold"], line_dash="dash", annotation_text="Threshold")
        st.plotly_chart(style_chart(fig), use_container_width=True)
        st.dataframe(
            result_df.drop(columns=["top_sensors"], errors="ignore"),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download prediction results",
            result_df.drop(columns=["top_sensors"], errors="ignore").to_csv(index=False).encode("utf-8"),
            file_name="ghostsignal_prediction_results.csv",
            mime="text/csv",
        )
        show_customer_disclaimer()


elif page == "Equipment Monitoring":
    st.subheader("Equipment Monitoring")
    if customer_df.empty:
        show_empty_state(
            "No equipment is available yet.",
            "Analyse a compatible CSV first. Equipment will appear here after a successful analysis.",
        )
    else:
        engines = sorted(customer_df["engine_id"].dropna().unique().tolist())
        selected_engine = st.selectbox("Select equipment ID", engines)
        engine_df = customer_df[customer_df["engine_id"] == selected_engine].sort_values("end_cycle")
        latest = engine_df.iloc[-1]
        a, b, c = st.columns(3)
        a.metric("Latest classification", latest["status"])
        b.metric("Latest anomaly score", f'{latest["anomaly_score"]:.4f}')
        c.metric("Analysis windows", len(engine_df))
        if len(engine_df) > 1:
            fig = px.line(engine_df, x="end_cycle", y="anomaly_score", markers=True)
            fig.add_hline(y=customer["threshold"], line_dash="dash", annotation_text="Model threshold")
            st.plotly_chart(style_chart(fig), use_container_width=True)
        else:
            st.info("Only one analysis window is available; a trend cannot yet be shown.")
        st.dataframe(engine_df.drop(columns=["top_sensors"], errors="ignore"), use_container_width=True)
        show_customer_disclaimer()


elif page == "Sensor Forensics":
    st.subheader("Sensor Forensics")
    st.write("Investigate sensor-level deviations against the configured healthy reference profile.")
    try:
        baseline = get_healthy_baseline()
        a, b = st.columns(2)
        a.metric("Reference observations", f'{baseline["observations"]:,}')
        b.metric("Reference sensors", len(baseline["sensors"]))
        st.caption(
            "Reference profile provenance: NASA C-MAPSS FD001 training records "
            "classified as healthy by the project's RUL threshold. This is not "
            "a baseline learned from your equipment."
        )
    except Exception as exc:
        st.error(f"Healthy reference profile could not be loaded: {exc}")
        baseline = None

    forensic_upload = st.file_uploader(
        "Upload sensor readings for forensics",
        type=["csv"],
        key="forensics_csv_upload",
    )
    if forensic_upload is not None and baseline is not None:
        try:
            forensic_df = read_uploaded_csv(forensic_upload)
            st.caption(f"{len(forensic_df):,} readings · {len(forensic_df.columns)} columns")
            st.dataframe(forensic_df.head(8), use_container_width=True, hide_index=True)
            if st.button("Run sensor forensics", type="primary"):
                with st.spinner("Comparing readings with the reference profile..."):
                    analysis = analyze_sensor_behavior(forensic_df, baseline)
                    st.session_state["forensics_analysis"] = analysis
                st.success("Sensor deviation analysis completed.")
                st.rerun()
        except Exception as exc:
            st.error(str(exc))

    forensic_result = st.session_state.get("forensics_analysis")
    if forensic_result:
        st.divider()
        a, b, c = st.columns(3)
        a.metric("Heuristic deviation category", forensic_result["risk_level"])
        b.metric("Abnormal readings", forensic_result["abnormal_readings"])
        c.metric("Longest abnormal run", forensic_result["longest_abnormal_run"])
        st.metric("Mean maximum sensor deviation", forensic_result["overall_deviation"])
        sensor_df = pd.DataFrame(forensic_result["sensor_details"])
        fig = px.bar(
            sensor_df.sort_values("mean_deviation").tail(15),
            x="mean_deviation",
            y="sensor",
            orientation="h",
            title="Sensor deviation from configured reference",
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)
        st.dataframe(sensor_df, use_container_width=True, hide_index=True)
        st.markdown("#### Investigation prompts")
        for item in forensic_result["investigation_recommendations"]:
            st.warning(item)
        st.download_button(
            "Download sensor forensics report",
            sensor_df.to_csv(index=False).encode("utf-8"),
            file_name="ghostsignal_sensor_forensics.csv",
            mime="text/csv",
        )
        st.caption(
            "Deviation categories are heuristic and do not identify a confirmed "
            "mechanical fault. Reference compatibility must be established before "
            "interpreting the results."
        )


elif page == "Equipment Health Analytics":
    st.subheader("Equipment Health Analytics")
    if customer_df.empty:
        show_empty_state(
            "No health analysis is available yet.",
            "Upload and analyse compatible equipment data to populate health indicators and anomaly trends.",
        )
    else:
        st.warning(
            "The health indicator is a mathematical transformation of reconstruction "
            "error. It is not calibrated remaining useful life, a failure probability, "
            "or a certified equipment-health measurement."
        )
        a, b = st.columns(2)
        a.metric("Engines analysed", customer["total_engines"])
        b.metric("Analysis windows", customer["total_windows"])
        if "health_indicator" in customer_df.columns:
            fig = px.scatter(
                customer_df,
                x="end_cycle",
                y="health_indicator",
                color="status",
                hover_data=["engine_id", "anomaly_score"],
                title="Experimental health indicator by cycle",
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)
        per_engine = (
            customer_df.groupby("engine_id")
            .agg(
                windows=("anomaly_score", "count"),
                mean_anomaly_score=("anomaly_score", "mean"),
                latest_anomaly_score=("anomaly_score", "last"),
                latest_health_indicator=("health_indicator", "last"),
            )
            .reset_index()
        )
        st.dataframe(per_engine, use_container_width=True, hide_index=True)


elif page == "Model Performance":
    st.subheader("Model Performance")
    st.write(
        "This page reports a separate benchmark evaluation on NASA C-MAPSS FD001. "
        "Benchmark records are not customer equipment records and do not populate "
        "the customer dashboard."
    )
    st.warning(
        "Benchmark results are experimental and do not demonstrate reliability "
        "on arbitrary industrial machinery."
    )
    if st.button("Run FD001 benchmark evaluation", type="primary"):
        try:
            with st.spinner("Running benchmark inference..."):
                benchmark = get_fd001_benchmark()
            benchmark_df = pd.DataFrame(benchmark["results"])
            metrics = evaluate_predictions(
                benchmark_df["actual_label"].astype(int).to_numpy(),
                benchmark_df["predicted_label"].astype(int).to_numpy(),
                benchmark_df["anomaly_score"].astype(float).to_numpy(),
            )
            st.session_state["fd001_benchmark_metrics"] = metrics
            st.session_state["fd001_benchmark_summary"] = {
                "engines": benchmark["total_engines"],
                "windows": benchmark["total_windows"],
                "threshold": benchmark["threshold"],
                "anomalies": benchmark["anomaly_count"],
            }
            st.session_state["fd001_benchmark_frame"] = benchmark_df
        except Exception as exc:
            st.error(f"Benchmark evaluation failed: {exc}")

    metrics = st.session_state.get("fd001_benchmark_metrics")
    if metrics:
        summary = st.session_state["fd001_benchmark_summary"]
        st.caption(
            f"NASA C-MAPSS FD001 · {summary['engines']} test engines · "
            f"{summary['windows']:,} windows · threshold {summary['threshold']:.4f}"
        )
        p, r, f, a = st.columns(4)
        p.metric("Precision", f"{metrics['precision']:.3f}")
        r.metric("Recall", f"{metrics['recall']:.3f}")
        f.metric("F1 score", f"{metrics['f1_score']:.3f}")
        a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        if metrics["roc_auc"] is not None:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        matrix = [
            [metrics["true_negatives"], metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]],
        ]
        fig = px.imshow(
            matrix,
            text_auto=True,
            x=["Predicted normal", "Predicted anomaly"],
            y=["Actual normal", "Actual anomaly"],
            color_continuous_scale="Blues",
            title="FD001 confusion matrix",
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)
        st.caption(
            f"False-positive rate: {metrics['false_positive_rate']:.4f} · "
            f"False-negative rate: {metrics['false_negative_rate']:.4f}"
        )
        st.download_button(
            "Download FD001 benchmark results",
            st.session_state["fd001_benchmark_frame"].to_csv(index=False).encode("utf-8"),
            file_name="ghostsignal_fd001_benchmark.csv",
            mime="text/csv",
        )
    else:
        show_empty_state(
            "Benchmark evaluation has not been run in this session.",
            "Select 'Run FD001 benchmark evaluation' to calculate technical model metrics.",
        )

st.divider()
st.caption(
    "GhostSignal · Experimental equipment-intelligence prototype · "
    "Customer uploads are held in the current browser session only and are not persisted."
)

st.markdown("<div style='text-align:center; color:gray; font-size:0.78rem; padding:1rem 0;'>Developed by Saloni Ganvir · GhostSignal</div>", unsafe_allow_html=True)
