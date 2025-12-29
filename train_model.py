import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

from preprocessing import load_data, preprocess

MODEL_DIR = 'model'
os.makedirs(MODEL_DIR, exist_ok=True)


def train_and_save(data_path='data/sample_water_level.csv', model_path=MODEL_DIR + '/rf_model.pkl'):
    df = load_data(data_path)
    X_train, X_test, y_train, y_test, scaler, le, features = preprocess(df, save_scaler_path=MODEL_DIR + '/scaler.pkl')

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print('Accuracy:', acc)
    print('Classification Report:\n', classification_report(y_test, preds))

    # save model + metadata
    joblib.dump(clf, model_path)
    joblib.dump({'features': features}, MODEL_DIR + '/metadata.pkl')
    print('Saved model to', model_path)

if __name__ == '__main__':
    train_and_save()