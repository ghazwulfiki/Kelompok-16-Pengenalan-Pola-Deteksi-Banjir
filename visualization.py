import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import io


def plot_time_series(df, col='water_level_cm', last_n=200):
    fig, ax = plt.subplots(figsize=(8,3))
    subset = df.tail(last_n)
    ax.plot(subset['timestamp'], subset[col])
    ax.set_title(f'Time series - {col}')
    ax.set_xlabel('timestamp')
    ax.set_ylabel(col)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return buf


def plot_correlation(df):
    fig, ax = plt.subplots(figsize=(6,5))
    numeric = df.select_dtypes(include=['number']).corr()
    sns.heatmap(numeric, annot=True, fmt='.2f', ax=ax)
    fig.tight_layout()
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return buf