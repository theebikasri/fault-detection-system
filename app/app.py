import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, session

from config import MODEL_PATH, FEATURE_COLUMNS, FLASK_HOST, FLASK_PORT, FLASK_DEBUG
from src.audio_features import extract_features, get_audio_stats, get_waveform_data

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')
app = Flask(__name__, template_folder=TEMPLATE_DIR)
app.secret_key = 'slotWedgeKNN2024'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from: {MODEL_PATH}")
except FileNotFoundError:
    print(f"ERROR: Model not found at {MODEL_PATH}")
    model = None


# ── Pages ──────────────────────────────────────────────────────

@app.route('/login')
def login():
    return render_template('login.html')


@app.route('/features')
def features():
    return render_template('features.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/result')
def result_page():
    result = session.pop('result', None)
    error  = session.pop('error', None)
    return render_template('result.html', result=result, error=error)


@app.route('/')
def index():
    return render_template('index.html', features=FEATURE_COLUMNS)


# ── Sensor Prediction ──────────────────────────────────────────

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        session['error'] = "Model not loaded. Run training pipeline first."
        return redirect(url_for('index'))
    try:
        input_values = [float(request.form.get(f, 0)) for f in FEATURE_COLUMNS]
        input_array  = np.array(input_values).reshape(1, -1)
        prediction   = model.predict(input_array)[0]
        probability  = model.predict_proba(input_array)[0]

        session['result'] = {
            'prediction':   int(prediction),
            'label':        'FAILURE DETECTED' if prediction == 1 else 'NO FAILURE',
            'confidence':   round(float(max(probability)) * 100, 2),
            'prob_no_fail': round(float(probability[0]) * 100, 2),
            'prob_fail':    round(float(probability[1]) * 100, 2),
            'input_values': dict(zip(FEATURE_COLUMNS, input_values))
        }
        return redirect(url_for('result_page'))

    except ValueError as e:
        session['error'] = f"Invalid input: {str(e)}"
        return redirect(url_for('index'))


# ── Audio Prediction ───────────────────────────────────────────

@app.route('/audio')
def audio_page():
    return render_template('audio.html')


@app.route('/audio/predict', methods=['POST'])
def audio_predict():
    if model is None:
        return render_template('audio.html', error="Model not loaded.")

    if 'audio_file' not in request.files:
        return render_template('audio.html', error="No file selected.")

    file = request.files['audio_file']
    if file.filename == '':
        return render_template('audio.html', error="No file selected.")
    if not allowed_file(file.filename):
        return render_template('audio.html', error=f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")

    suffix   = '.' + file.filename.rsplit('.', 1)[1].lower()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        features, feature_array = extract_features(tmp_path)
        audio_stats             = get_audio_stats(tmp_path)
        waveform                = get_waveform_data(tmp_path, num_points=200)
        prediction              = model.predict(feature_array)[0]
        probability             = model.predict_proba(feature_array)[0]

        result = {
            'prediction':   int(prediction),
            'label':        'FAILURE DETECTED' if prediction == 1 else 'NO FAILURE',
            'confidence':   round(float(max(probability)) * 100, 2),
            'prob_no_fail': round(float(probability[0]) * 100, 2),
            'prob_fail':    round(float(probability[1]) * 100, 2),
            'filename':     file.filename,
            'features':     features,
            'audio_stats':  audio_stats,
            'waveform':     waveform
        }
        return render_template('audio.html', result=result)

    except ValueError as e:
        return render_template('audio.html', error=str(e))
    except Exception as e:
        return render_template('audio.html', error=f"Error processing audio: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ── JSON API ───────────────────────────────────────────────────

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    try:
        data         = request.get_json()
        input_values = [float(data.get(f, 0)) for f in FEATURE_COLUMNS]
        input_array  = np.array(input_values).reshape(1, -1)
        prediction   = model.predict(input_array)[0]
        probability  = model.predict_proba(input_array)[0]
        return jsonify({
            'prediction':   int(prediction),
            'label':        'FAILURE' if prediction == 1 else 'NO FAILURE',
            'confidence':   round(float(max(probability)) * 100, 2),
            'prob_no_fail': round(float(probability[0]) * 100, 2),
            'prob_fail':    round(float(probability[1]) * 100, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  Generator Slot Wedge Fault Detection")
    print("=" * 50)
    print(f"  Login       : http://localhost:{FLASK_PORT}/login")
    print(f"  Features    : http://localhost:{FLASK_PORT}/features")
    print(f"  Sensor Input: http://localhost:{FLASK_PORT}/")
    print(f"  Results     : http://localhost:{FLASK_PORT}/result")
    print(f"  About       : http://localhost:{FLASK_PORT}/about")
    print(f"  Audio       : http://localhost:{FLASK_PORT}/audio")
    print("  Press Ctrl+C to stop\n")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
