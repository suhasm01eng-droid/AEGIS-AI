# AEGIS AI – Intelligent Road Accident Analytics & Safety Intelligence

**PREDICT • ANALYZE • PROTECT**

AEGIS AI is a Streamlit-based road-accident analytics prototype. It combines machine learning, a deep-learning experiment, explainable AI, vehicle image detection, dashboards, prediction history, and PDF report generation.

> **Important:** This is an educational decision-support prototype. It does not predict when or where an accident will happen and must not be used for emergency response or high-stakes decisions.

## Features

- **Accident severity prediction:** CatBoost estimates the recorded injury-severity class (Fatal, Serious, or Slight) from supported user-entered accident details.
- **Risk summary:** A severity-weighted score derived from model class probabilities. It is not accident likelihood.
- **Safety recommendations:** General rule-based guidance.
- **Dashboard:** Historical accident patterns and available model/performance summaries.
- **SHAP:** On-request explanations of model behaviour, not proof of accident causes.
- **ANN experiment:** Includes a deep-learning model and its preprocessing artifacts.
- **YOLO vehicle detection:** Detects supported vehicle classes in uploaded still images. It does not confirm collisions, injuries, speed, or causes.
- **PDF report:** Generates a downloadable investigation-style report.
- **Prediction history:** Stores records in a local SQLite database.

## Technology stack

Python, Streamlit, Pandas, NumPy, CatBoost, scikit-learn, TensorFlow/Keras, Ultralytics YOLO, SHAP, Matplotlib, SQLite, and ReportLab.

## Main repository files

| File | Purpose |
|---|---|
| `app_rebuild_v4.py` | Main Streamlit application |
| `requirements.txt` | Python dependencies |
| `final_catboost_model.pkl` | Trained CatBoost model |
| `accident_app_schema.pkl` | Application input/schema artifact |
| `fatal_injury_threshold.pkl` | Saved severity-threshold artifact |
| `accident_data.csv` | Historical accident dataset |
| `accident_ann_model.keras` | ANN model |
| `ann_preprocessor.pkl` | ANN preprocessing artifact |
| `ann_label_encoder.pkl` | ANN label encoder |
| `accident_vehicle_detection.pt` | YOLO vehicle-detection weights |
| `model_comparison_results.csv` | Model comparison results |
| `catboost_test_metrics.csv` | CatBoost test metrics |
| `catboost_confusion_matrix.csv` | CatBoost confusion-matrix data |
| `confusion_matrix_results.csv` | Additional confusion-matrix results |
| `fatal_threshold_analysis.csv` | Fatal-threshold analysis |
| `fairness_check_results.csv` | Fairness-check results |
| `accident_model_monitoring.csv` | Model-monitoring summary |
| `ail_premium_banner.png` | Application banner |

Keep the filenames and directory structure expected by the application. Optional analysis files may only be displayed when present.

## Run locally

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AEGIS-AI
```

Replace the placeholder with your GitHub repository URL.

### 2. Create a virtual environment (recommended)

**Windows**

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Ensure `requirements.txt` includes the packages needed by every enabled feature. TensorFlow and Ultralytics are large dependencies and can increase installation time and memory use.

### 4. Start Streamlit

```bash
streamlit run app_rebuild_v4.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Deploy on Render

Create a Render **Web Service** connected to the GitHub repository.

- **Runtime:** Python
- **Build command:** `pip install -r requirements.txt`
- **Start command:**

```bash
streamlit run app_rebuild_v4.py --server.port $PORT --server.address 0.0.0.0
```

Ensure the service uses the correct repository and branch and that all required model and supporting files are committed.

### Render resource considerations

The application uses memory-intensive libraries and model files. A free instance with a 512 MB memory limit may run out of memory, particularly when models or explanation/computer-vision features are loaded. The optimized application defers ANN loading and runs SHAP calculations on request; YOLO is intended to load when vehicle detection is used. Actual memory usage depends on workload and hosting environment. Check Render logs if the service restarts or disconnects.

A free Render instance may spin down after inactivity, delaying the first request after idle time.

## Model notes and limitations

- **CatBoost:** Estimates the recorded severity class from fields supported by the trained model. It learns patterns in historical data; it does not establish accident causes.
- **ANN:** A separate deep-learning experiment with its own model and preprocessing artifacts.
- **SHAP:** Explains model output contributions, not real-world causality.
- **YOLO:** Detects supported vehicle classes in still images. It does not identify collisions, injuries, vehicle speed, or accident causes.
- **Risk score:** A severity-weighted summary from class probabilities, not accident likelihood or a calibrated fatality probability.
- **Recommendations:** General rule-based safety guidance, not verified accident reconstruction.

The project's reported evaluation showed limited recall for the Fatal class. The model must not be used for emergency triage, operational road-safety decisions, insurance decisions, or other high-stakes decisions. Performance can vary across locations, time periods, road types, and underrepresented groups.

Prediction history uses SQLite. Data stored on ephemeral hosting storage may not persist across restarts or redeployments unless persistent storage is configured.

## Future enhancements

- Add verified official road-safety datasets with source attribution and compatible definitions.
- Add geographic and year-wise dashboard filters where supported by the data.
- Improve class-balance analysis, calibration, and independent model evaluation.
- Add automated tests for input validation, prediction, report generation, and model loading.
- Configure persistent database storage for hosted deployments.
- Improve accessibility, monitoring, and documentation.

## Disclaimer

AEGIS AI is intended for educational, analytical, and demonstration purposes. Outputs are estimates based on historical data and model assumptions. They are not factual accident reconstructions, causal findings, emergency advice, or guarantees of safety.

## Project information

Add author/team details, institution, supervisor, and project year here if required by your submission guidelines.
