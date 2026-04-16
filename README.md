# Generator Slot Wedge Fault Detection — Improved KNN

**Study on fault detection of generator slot wedge tightness based on improved KNN**

A complete machine learning project that detects generator machine failures from sensor data
using an improved K-Nearest Neighbours (KNN) classifier with hyperparameter tuning,
deployed as a Flask web app (local) and Gradio app (Hugging Face Spaces).

---

## Project Structure

```
slot_wedge_knn/
├── data/
│   └── sensor_data.csv          ← Place your Kaggle CSV here
├── notebooks/
│   └── 01_eda.py                ← EDA: explore and visualise data
├── models/
│   ├── knn_pipeline.pkl         ← Best trained model (auto-generated)
│   ├── knn_baseline.pkl         ← Baseline model (auto-generated)
│   └── *.png                    ← All evaluation plots (auto-generated)
├── src/
│   ├── preprocess.py            ← Data cleaning + train/test split
│   ├── train_model.py           ← Baseline KNN + Improved KNN training
│   ├── evaluate.py              ← Accuracy, F1, RMSE, MAE, confusion matrix
│   └── pipeline.py              ← Run everything in one command
├── app/
│   ├── app.py                   ← Flask web application
│   └── templates/
│       └── index.html           ← Prediction web page
├── huggingface_app/
│   ├── app.py                   ← Gradio app for Hugging Face Spaces
│   └── requirements.txt         ← HF-specific dependencies
├── config.py                    ← All settings in one place
├── requirements.txt             ← Python dependencies
└── README.md
```

---

## Quick Start

### Step 1 — Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# Install all dependencies
pip install -r requirements.txt
```

### Step 2 — Add your data

Place your downloaded CSV file inside the `data/` folder and rename it:
```
data/sensor_data.csv
```

### Step 3 — Explore the data (EDA)

Open `notebooks/01_eda.py` in VS Code and run each cell with the Jupyter extension.

Or run as a script:
```bash
python notebooks/01_eda.py
```

### Step 4 — Train the model

```bash
python src/pipeline.py
```

This will:
- Preprocess the data
- Train baseline KNN (k=5, no tuning)
- Train improved KNN (GridSearchCV over k, weights, and distance metric)
- Print a comparison table
- Save the best model to `models/knn_pipeline.pkl`

### Step 5 — Run the Flask app (local)

```bash
python app/app.py
```

Open your browser: **http://localhost:5000**

Enter sensor values and click **Predict Fault**.

---

## Dataset

- **Source**: [Machine Failure Prediction using Sensor Data](https://www.kaggle.com/datasets/umerrtx/machine-failure-prediction-using-sensor-data)
- **Features**: footfall, tempMode, AQ, USS, CS, VOC, RP, IP, Temperature
- **Target**: `fail` (0 = No Failure, 1 = Failure)

---

## Model Details

| Component        | Baseline KNN          | Improved KNN                    |
|------------------|-----------------------|---------------------------------|
| Scaler           | StandardScaler        | StandardScaler                  |
| k (neighbours)   | 5 (fixed)             | Best from {3,5,7,9,11,13,15}    |
| Weights          | uniform               | Best from {uniform, distance}   |
| Distance metric  | euclidean             | Best from {euclidean, manhattan}|
| Tuning           | None                  | GridSearchCV (5-fold CV)        |
| Pipeline         | Yes                   | Yes                             |

---

## Evaluation Metrics

| Metric    | Description                                    |
|-----------|------------------------------------------------|
| Accuracy  | % of correct predictions overall              |
| F1-Score  | Balance of precision and recall (weighted)     |
| RMSE      | Root Mean Squared Error                        |
| MAE       | Mean Absolute Error                            |

---

## Hugging Face Deployment

See the [Step-by-Step Guide](#hugging-face-deployment-steps) below.

### Hugging Face Deployment Steps

1. Go to [huggingface.co](https://huggingface.co) and create a free account
2. Click your profile icon → **New Space**
3. Name: `slot-wedge-fault-detector`
4. SDK: **Gradio** | Visibility: **Public**
5. Click **Create Space**
6. Upload these three files to the Space:
   - `huggingface_app/app.py` → rename to `app.py`
   - `models/knn_pipeline.pkl`
   - `huggingface_app/requirements.txt` → rename to `requirements.txt`
7. The app builds and deploys automatically (takes ~2 minutes)
8. Your live URL: `https://huggingface.co/spaces/YOUR_USERNAME/slot-wedge-fault-detector`

---

## Tech Stack

- **Python 3.11**
- **Scikit-learn** — KNN, Pipeline, GridSearchCV, StandardScaler
- **Pandas / NumPy** — data handling
- **Matplotlib / Seaborn** — visualisation
- **Flask** — local web app
- **Gradio** — Hugging Face cloud app
- **Joblib** — model serialisation
