# Student Exam Result Predictor

A Streamlit early-warning application that estimates whether a student is likely to pass or fail, using a scikit-learn pipeline.

## Project structure

```text
student-exam-result-predictor/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── models/
│   └── student_exam_predictor.joblib
├── data/
│   └── README.md
└── reports/
    ├── training_metrics.json
    └── training_summary.txt
```

## 1. Run locally

Use Python 3.11 or 3.12 if possible. Create a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\\Scripts\\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The repository includes a baseline model trained from the supplied dataset. The original student CSV is intentionally excluded.

## 2. Retrain the model

Put an authorized copy of `student_results.csv` in the `data/` folder, then run:

```bash
python train_model.py --data data/student_results.csv
```

Or specify another location:

```bash
python train_model.py --data /path/to/student_results.csv
```

The script:
- removes exact duplicate rows;
- checks repeated student IDs and stops if their records conflict;
- imputes numerical missing values using the training-fold median;
- imputes categorical missing values using the training-fold most frequent value;
- one-hot encodes categorical inputs;
- trains a class-weighted Random Forest;
- evaluates on a stratified 20% holdout test set;
- saves the complete preprocessing and model pipeline.

## 3. Input fields

The model expects these columns:

- `attendance_pct`
- `study_hours_week`
- `assignment_avg`
- `mid_exam_mark`
- `lab_hours_week`
- `part_time_job`
- `internet_access`
- `distance_km`
- `al_stream`
- `sleep_hours`

For batch prediction, upload a CSV containing these columns. A `student_id` column is optional.

## 4. Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Create an app and select this repository.
4. Set the main file path to `app.py`.
5. Deploy.

Keep `models/student_exam_predictor.joblib` in the repository for this simple deployment. For a larger model, use approved private artifact storage.

## 5. Important limitations

- The model is a screening aid, not a definitive examination result.
- The supplied model is a baseline. Validate it with more cohorts and check performance across relevant student groups before operational use.
- Probability outputs are not necessarily calibrated probabilities.
- The risk bands in the app are provisional screening bands, not faculty-approved thresholds.
- This dataset contains mid-exam and assignment information. The model is only appropriate after those values are available. For an earlier-semester warning, train a separate model without features that are not yet known.
- Do not publish identifiable student records. Apply university privacy, consent, access-control, and retention requirements.
- Keep the training and deployment scikit-learn versions aligned. The included `requirements.txt` pins the version used for the included model.

## 6. Target encoding

The training script encodes:
- Fail = 0
- Pass = 1

The app reads the model's class order rather than assuming probability column order.
