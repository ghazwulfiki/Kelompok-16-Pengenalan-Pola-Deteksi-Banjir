import joblib
import numpy as np
import pandas as pd

MODEL_DIR = 'model'


def load_artifacts(model_path=MODEL_DIR + '/rf_model.pkl'):
    clf = joblib.load(model_path)
    scaler = joblib.load(MODEL_DIR + '/scaler.pkl')
    le = joblib.load(MODEL_DIR + '/scaler_labelencoder.pkl') if False else None
    # the label encoder was saved as 'scaler_labelencoder.pkl' in preprocess; adjust if different
    try:
        le = joblib.load(MODEL_DIR + '/scaler_labelencoder.pkl')
    except Exception:
        try:
            le = joblib.load(MODEL_DIR + '/scaler_labelencoder.pkl')
        except Exception:
            le = None
    metadata = {}
    try:
        metadata = joblib.load(MODEL_DIR + '/metadata.pkl')
    except Exception:
        pass
    return clf, scaler, le, metadata


def predict_from_dict(input_dict, clf, scaler, le, features):
    # input_dict must contain raw feature values (unscaled) keys matching features
    X = np.array([input_dict[f] for f in features]).reshape(1, -1)
    Xs = scaler.transform(X)
    pred = clf.predict(Xs)[0]
    proba = clf.predict_proba(Xs).max()
    if le is not None:
        label = le.inverse_transform([int(pred)])[0]
    else:
        # fallback mapping (0..3) -> labels
        mapping = {0: 'Normal', 1: 'Waspada', 2: 'Siaga', 3: 'Bahaya'}
        label = mapping.get(int(pred), str(pred))
    return label, float(proba)