from pathlib import Path
import io
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "student_exam_predictor.joblib"

FEATURES = [
    "attendance_pct", "study_hours_week", "assignment_avg", "mid_exam_mark",
    "lab_hours_week", "part_time_job", "internet_access", "distance_km",
    "al_stream", "sleep_hours"
]
NUMERIC_RANGES = {
    "attendance_pct": (0.0, 100.0),
    "study_hours_week": (0.0, 100.0),
    "assignment_avg": (0.0, 100.0),
    "mid_exam_mark": (0.0, 100.0),
    "lab_hours_week": (0.0, 100.0),
    "distance_km": (0.0, 500.0),
    "sleep_hours": (0.0, 24.0),
}

st.set_page_config(
    page_title="Student Exam Result Predictor",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python train_model.py --data data/student_results.csv`."
        )
    return joblib.load(MODEL_PATH)

def validate_row(values):
    for column, (minimum, maximum) in NUMERIC_RANGES.items():
        value = values[column]
        if pd.isna(value) or not minimum <= float(value) <= maximum:
            raise ValueError(f"{column} must be between {minimum:g} and {maximum:g}.")
    for column in ("part_time_job", "internet_access", "al_stream"):
        if not str(values[column]).strip():
            raise ValueError(f"{column} cannot be empty.")

def predict_frame(model, frame):
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    X = frame[FEATURES].copy()
    probabilities = model.predict_proba(X)
    classes = list(model.named_steps["classifier"].classes_)
    fail_index = classes.index(0)
    pass_index = classes.index(1)
    fail_prob = probabilities[:, fail_index]
    pass_prob = probabilities[:, pass_index]
    predicted = model.predict(X)
    results = frame.copy()
    results["predicted_result"] = ["Fail" if x == 0 else "Pass" for x in predicted]
    results["fail_probability_pct"] = (fail_prob * 100).round(1)
    results["pass_probability_pct"] = (pass_prob * 100).round(1)
    results["risk_level"] = pd.cut(
        fail_prob,
        bins=[-0.000001, 0.30, 0.60, 1.000001],
        labels=["Low", "Moderate", "High"]
    ).astype(str)
    return results

st.title("🎓 Student Exam Result Predictor")
st.caption("Early-warning support for lecturers")
st.info(
    "This tool provides an estimate from historical data. It must not be used as "
    "the sole basis for academic decisions. Review the student's circumstances and "
    "offer support before drawing conclusions."
)

try:
    model = load_model()
except Exception as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("About this system")
    st.write("Enter student information or upload a CSV for batch predictions.")
    st.write("Risk bands are indicative and should be reviewed with faculty.")

single_tab, batch_tab = st.tabs(["Individual prediction", "Batch prediction"])

with single_tab:
    st.subheader("Student details")
    student_id = st.text_input("Student ID", placeholder="e.g. S10001")

    c1, c2 = st.columns(2)
    with c1:
        attendance_pct = st.number_input("Attendance (%)", 0.0, 100.0, 75.0, 1.0)
        study_hours_week = st.number_input("Study hours per week", 0.0, 100.0, 10.0, 0.5)
        assignment_avg = st.number_input("Assignment average", 0.0, 100.0, 60.0, 1.0)
        mid_exam_mark = st.number_input("Mid-exam mark", 0.0, 100.0, 50.0, 1.0)
        lab_hours_week = st.number_input("Lab hours per week", 0.0, 100.0, 6.0, 0.5)
    with c2:
        part_time_job = st.selectbox("Part-time job", ["No", "Yes"])
        internet_access = st.selectbox("Internet access", ["Yes", "No"])
        distance_km = st.number_input("Distance from university (km)", 0.0, 500.0, 15.0, 1.0)
        al_stream = st.selectbox(
            "A/L stream",
            ["Physical Science", "Biological Science", "Commerce", "Arts", "Technology"]
        )
        sleep_hours = st.number_input("Sleep hours per day", 0.0, 24.0, 7.0, 0.5)

    if st.button("Predict result", type="primary", use_container_width=True):
        if not student_id.strip():
            st.warning("Enter a student ID.")
        else:
            row = {
                "attendance_pct": attendance_pct,
                "study_hours_week": study_hours_week,
                "assignment_avg": assignment_avg,
                "mid_exam_mark": mid_exam_mark,
                "lab_hours_week": lab_hours_week,
                "part_time_job": part_time_job,
                "internet_access": internet_access,
                "distance_km": distance_km,
                "al_stream": al_stream,
                "sleep_hours": sleep_hours,
            }
            try:
                validate_row(row)
                result = predict_frame(model, pd.DataFrame([row])).iloc[0]
                st.divider()
                st.subheader(f"Prediction for {student_id.strip()}")
                m1, m2 = st.columns(2)
                m1.metric("Pass probability", f"{result['pass_probability_pct']:.1f}%")
                m2.metric("Fail probability", f"{result['fail_probability_pct']:.1f}%")
                if result["predicted_result"] == "Fail":
                    st.error("Model prediction: At risk of failing")
                else:
                    st.success("Model prediction: Likely to pass")
                st.warning(f"Indicative risk level: {result['risk_level']}")
                st.progress(int(result["fail_probability_pct"]))
                st.caption("Risk bands: Low <30%, Moderate 30–<60%, High ≥60%. These are configurable screening bands, not calibrated academic standards.")
            except Exception as exc:
                st.error(str(exc))

with batch_tab:
    st.subheader("Upload student records")
    st.write("CSV must contain these columns:")
    st.code(", ".join(FEATURES), language="text")
    st.download_button(
        "Download CSV template",
        data=pd.DataFrame(columns=["student_id"] + FEATURES).to_csv(index=False).encode("utf-8"),
        file_name="student_prediction_template.csv",
        mime="text/csv"
    )
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            if "student_id" not in batch.columns:
                st.warning("No student_id column found. A row number will be used.")
                batch.insert(0, "student_id", [f"Row {i+1}" for i in range(len(batch))])
            missing = [c for c in FEATURES if c not in batch.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            elif batch.empty:
                st.warning("The uploaded CSV is empty.")
            else:
                output = predict_frame(model, batch)
                st.dataframe(
                    output[["student_id", "predicted_result", "pass_probability_pct",
                            "fail_probability_pct", "risk_level"]],
                    use_container_width=True
                )
                st.download_button(
                    "Download predictions",
                    data=output.to_csv(index=False).encode("utf-8"),
                    file_name="student_predictions.csv",
                    mime="text/csv"
                )
        except Exception as exc:
            st.error(f"Could not process file: {exc}")

st.divider()
st.caption("For academic support only. Predictions are uncertain and may reflect limitations in the training data.")
