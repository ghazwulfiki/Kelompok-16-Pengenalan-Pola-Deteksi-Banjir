import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def load_data(path='data/sample_water_level.csv'):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    return df

def preprocess(df, target_col='level_label', save_scaler_path=None):
    # feature engineering: add hour, dayofyear, rolling means
    df = df.sort_values('timestamp').reset_index(drop=True)
    df['hour'] = df['timestamp'].dt.hour
    df['dayofyear'] = df['timestamp'].dt.dayofyear
    # rolling means of water level and rain
    df['wl_3h_mean'] = df['water_level_cm'].rolling(window=3, min_periods=1).mean()
    df['rain_3h_sum'] = df['rain_mm'].rolling(window=3, min_periods=1).sum()

    features = ['water_level_cm', 'rain_mm', 'flow_m3s', 'humidity', 'hour', 'dayofyear', 'wl_3h_mean', 'rain_3h_sum']
    X = df[features].ffill().fillna(0)
    y = df[target_col]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if save_scaler_path:
        joblib.dump(scaler, save_scaler_path)
        joblib.dump(le, save_scaler_path.replace('.pkl', '_labelencoder.pkl'))

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_enc, test_size=0.2, shuffle=False)

    return X_train, X_test, y_train, y_test, scaler, le, features

def create_features(df):
    """
    Hanya menambahkan fitur engineering ke DataFrame tanpa scaling/splitting
    """
    df = df.sort_values('timestamp').reset_index(drop=True)
    df['hour'] = df['timestamp'].dt.hour
    df['dayofyear'] = df['timestamp'].dt.dayofyear
    df['wl_3h_mean'] = df['water_level_cm'].rolling(window=3, min_periods=1).mean()
    df['rain_3h_sum'] = df['rain_mm'].rolling(window=3, min_periods=1).sum()
    return df