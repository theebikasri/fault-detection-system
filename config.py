# config.py
# Central configuration file — change paths and settings here

import os

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, 'data')
MODEL_DIR   = os.path.join(BASE_DIR, 'models')

RAW_DATA_PATH   = os.path.join(DATA_DIR, 'sensor_data.csv')
MODEL_PATH      = os.path.join(MODEL_DIR, 'knn_pipeline.pkl')

# ── Dataset ───────────────────────────────────────────────────
TARGET_COLUMN = 'fail'

FEATURE_COLUMNS = [
    'footfall', 'tempMode', 'AQ', 'USS',
    'CS', 'VOC', 'RP', 'IP', 'Temperature'
]

# ── Model settings ────────────────────────────────────────────
TEST_SIZE    = 0.2       # 80% train, 20% test
RANDOM_STATE = 42        # keeps results reproducible

# KNN hyperparameter grid for tuning
PARAM_GRID = {
    'knn__n_neighbors': [3, 5, 7, 9, 11, 13, 15],
    'knn__weights':     ['uniform', 'distance'],
    'knn__metric':      ['euclidean', 'manhattan']
}

# ── Flask ─────────────────────────────────────────────────────
FLASK_HOST  = '0.0.0.0'
FLASK_PORT  = 5000
FLASK_DEBUG = True
