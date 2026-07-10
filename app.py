# ─────────────────────────────────────────────────────────────
#  PancreaShield — Flask Backend
#  Step 1: Trains the stacking ensemble on startup
#  Step 2: Saves the model to model.pkl
#  Step 3: Serves predictions via /predict route
# ─────────────────────────────────────────────────────────────

from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier,
                               StackingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

app = Flask(__name__)

# ── Feature columns (same order everywhere) ──────────────────
FEATURE_COLS = [
    'age', 'sex', 'plasma_CA19_9', 'creatinine',
    'LYVE1', 'REG1B', 'TFF1', 'REG1A',
    'CA19_creat_ratio', 'LYVE1_TFF1_ratio', 'REG1_score', 'biomarker_index'
]
LOG_COLS = ['plasma_CA19_9', 'LYVE1', 'REG1B', 'TFF1', 'REG1A',
            'CA19_creat_ratio', 'LYVE1_TFF1_ratio', 'REG1_score']

CLASS_NAMES = {1: 'Healthy', 2: 'Benign / Chronic Pancreatitis', 3: 'PDAC – High Recurrence Risk'}
RECOMMENDATIONS = {
    1: 'Low risk. Routine annual follow-up recommended. Continue lifestyle modifications.',
    2: 'Moderate risk. Enhanced imaging every 6 months. Serial CA19-9 monitoring advised.',
    3: '⚠️ High risk. Immediate oncology referral. Cross-sectional imaging within 4 weeks.'
}

# ── Global model + scaler (loaded once) ──────────────────────
model  = None
scaler = None


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 4 novel engineered features."""
    df = df.copy()
    df['CA19_creat_ratio']  = df['plasma_CA19_9'] / (df['creatinine'] + 1e-6)
    df['LYVE1_TFF1_ratio']  = df['LYVE1'] * df['TFF1'] / (df['REG1B'] + 1e-6)
    df['REG1_score']        = (df['REG1A'] + df['REG1B']) / (df['creatinine'] + 1e-6)
    df['biomarker_index']   = (
        np.log1p(df['LYVE1']) + np.log1p(df['TFF1']) +
        np.log1p(df['REG1B']) + np.log1p(df['plasma_CA19_9'])
    ) / 4
    return df


def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in LOG_COLS:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    return df


def generate_synthetic_data(seed=42):
    """Recreate the realistic synthetic dataset."""
    np.random.seed(seed)
    n1, n2, n3 = 183, 208, 199

    def make_class(n, age_mu, ca19_mu, ca19_sd, creat_mu,
                   lyve1_mu, reg1b_mu, tff1_mu, reg1a_mu, label):
        return pd.DataFrame({
            'age':           np.random.normal(age_mu, 12, n).clip(20, 90),
            'sex':           np.random.choice([0, 1], n),
            'plasma_CA19_9': np.random.lognormal(np.log(ca19_mu+1), ca19_sd, n).clip(0, 8000),
            'creatinine':    np.random.lognormal(np.log(creat_mu), 0.35, n).clip(0.3, 4.0),
            'LYVE1':         np.random.lognormal(np.log(lyve1_mu), 0.7, n).clip(0.001, 20),
            'REG1B':         np.random.lognormal(np.log(reg1b_mu), 0.9, n).clip(0.1, 3000),
            'TFF1':          np.random.lognormal(np.log(tff1_mu), 0.9, n).clip(1, 15000),
            'REG1A':         np.random.lognormal(np.log(reg1a_mu), 1.1, n).clip(0, 8000),
            'diagnosis':     label
        })

    df = pd.concat([
        make_class(n1, 56.3, 10,  0.4, 1.05, 0.30, 25,  200,  50,  1),
        make_class(n2, 54.7, 18,  0.6, 1.10, 0.55, 55,  380,  120, 2),
        make_class(n3, 66.2, 110, 1.1, 1.00, 1.80, 170, 1100, 700, 3),
    ], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def train_and_save_model():
    """Train the stacking ensemble and save to disk."""
    global model, scaler

    print("── Training model ──────────────────────────────────")
    df = generate_synthetic_data()

    # If you have the real CSV, swap this line:
    # df = pd.read_csv('pcdata.csv')

    df = engineer_features(df)
    X  = log_transform(df[FEATURE_COLS])
    y  = df['diagnosis'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_train)
    X_te_sc  = scaler.transform(X_test)

    base_learners = [
        ('rf',  RandomForestClassifier(n_estimators=200, max_depth=12,
                                        min_samples_leaf=2, random_state=42)),
        ('svm', SVC(kernel='rbf', C=5, gamma='scale',
                    probability=True, random_state=42)),
        ('gb',  GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                            learning_rate=0.08, random_state=42)),
    ]

    model = StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        cv=5, stack_method='predict_proba', passthrough=False
    )

    model.fit(X_tr_sc, y_train)
    acc = accuracy_score(y_test, model.predict(X_te_sc))
    print(f"✅ Model trained  |  Test accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, model.predict(X_te_sc),
                                  target_names=['Healthy','Benign/CP','PDAC']))

    # Save to disk so we don't retrain on every restart
    with open('model.pkl', 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler}, f)
    print("✅ model.pkl saved")


def load_model():
    global model, scaler
    if os.path.exists('model.pkl'):
        with open('model.pkl', 'rb') as f:
            data   = pickle.load(f)
            model  = data['model']
            scaler = data['scaler']
        print("✅ Loaded model from model.pkl")
    else:
        train_and_save_model()


# ── ROUTES ────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Receives JSON biomarker values from HTML form.
    Returns prediction + probabilities + engineered features.
    """
    try:
        data = request.get_json()

        # Build a single-row DataFrame
        row = pd.DataFrame([{
            'age':          float(data['age']),
            'sex':          float(data['sex']),
            'plasma_CA19_9': float(data['ca19']),
            'creatinine':   float(data['creat']),
            'LYVE1':        float(data['lyve1']),
            'REG1B':        float(data['reg1b']),
            'TFF1':         float(data['tff1']),
            'REG1A':        float(data['reg1a']),
        }])

        # Engineer features
        row = engineer_features(row)

        # Capture engineered values BEFORE log transform (for display)
        eng = {
            'CA19_creat_ratio':  round(float(row['CA19_creat_ratio'].iloc[0]), 2),
            'LYVE1_TFF1_ratio':  round(float(row['LYVE1_TFF1_ratio'].iloc[0]), 3),
            'REG1_score':        round(float(row['REG1_score'].iloc[0]), 2),
            'biomarker_index':   round(float(row['biomarker_index'].iloc[0]), 4),
        }

        # Log transform + scale
        row_log = log_transform(row[FEATURE_COLS])
        row_sc  = scaler.transform(row_log)

        # Predict
        pred  = int(model.predict(row_sc)[0])
        probs = model.predict_proba(row_sc)[0].tolist()

        return jsonify({
            'success':        True,
            'prediction':     pred,
            'class_name':     CLASS_NAMES[pred],
            'recommendation': RECOMMENDATIONS[pred],
            'probabilities': {
                'healthy':  round(probs[0] * 100, 1),
                'benign':   round(probs[1] * 100, 1),
                'pdac':     round(probs[2] * 100, 1),
            },
            'engineered_features': eng
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/retrain', methods=['POST'])
def retrain():
    """Optional: retrain the model on demand."""
    train_and_save_model()
    return jsonify({'success': True, 'message': 'Model retrained successfully'})


# ── STARTUP ───────────────────────────────────────────────────
if __name__ == '__main__':
    load_model()
    print("\n🚀 PancreaShield running at http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
