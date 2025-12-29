import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

def generate_rows(n=1000, start_date='2020-01-01'):
    start = datetime.fromisoformat(start_date)
    rows = []
    level = 50.0  # starting water level (cm)
    for i in range(n):
        date = start + timedelta(hours=i)
        rain = max(0, np.random.normal(loc=2.0, scale=5.0))  # mm per hour
        flow = max(0.1, np.random.normal(loc=1.0 + rain*0.05, scale=0.5))
        humidity = np.clip(np.random.normal(loc=80 - rain*0.3, scale=10), 40, 100)
        # level change depends on rain and flow
        level_delta = rain*0.6 + np.random.normal(loc=0.0, scale=2.0) - flow*0.2
        level = max(10, level + level_delta)
        rows.append({
            'timestamp': date.isoformat(),
            'water_level_cm': round(level, 2),
            'rain_mm': round(rain, 2),
            'flow_m3s': round(flow, 2),
            'humidity': round(humidity, 2)
        })
    return pd.DataFrame(rows)

if __name__ == '__main__':
    df = generate_rows(2000, '2021-01-01')

    # assign labels by rule (you can adjust thresholds per daerah)
    def label_from_level(x):
        if x < 80:
            return 'Normal'
        elif x < 150:
            return 'Waspada'
        elif x < 250:
            return 'Siaga'
        else:
            return 'Bahaya'

    df['level_label'] = df['water_level_cm'].apply(label_from_level)
    df.to_csv('data/sample_water_level.csv', index=False)
    print('Saved data/sample_water_level.csv (rows:', len(df), ')')