import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import load_data, preprocess
from visualization import plot_time_series, plot_correlation
from prediction import load_artifacts, predict_from_dict
from preprocessing import load_data, preprocess, create_features

MODEL_DIR = 'model'

st.set_page_config(page_title='Peringatan Dini Banjir', layout='wide')
st.title('Sistem Peringatan Dini Banjir — Water Level Pattern Recognition')

st.sidebar.markdown('---')
st.sidebar.info('💡 Aplikasi Pengenalan Pola\nSistem Peringatan Dini Banjir')
# Sidebar menu dengan icon dan styling
st.sidebar.title('📋 MENU')
st.sidebar.markdown('---')

menu_options = {
    '🏠 Home': 'Home',
    '📊 Data': 'Data',
    '🤖 Train Model': 'Train Model',
    '🔮 Predict (Realtime)': 'Predict (Realtime)',
    '📈 Dashboard': 'Dashboard'
}

menu = st.sidebar.radio('Pilih Menu:', list(menu_options.keys()), label_visibility='collapsed')
menu = menu_options[menu]


if menu == 'Home':
    st.markdown('''
    ## Selamat datang
    Aplikasi untuk mata kuliah Pengenalan Pola.\n
    - Upload data di menu *Data* atau generate sample dengan script `generate_sample_data.py`.
    - Latih model di menu *Train Model*.
    - Coba prediksi di menu *Predict (Realtime)*.
    ''')

if menu == 'Data':
    st.header('Data')
    uploaded = st.file_uploader('Upload CSV (timestamp, water_level_cm, rain_mm, flow_m3s, humidity, level_label)', type=['csv'])
    if uploaded is not None:
        df = pd.read_csv(uploaded, parse_dates=['timestamp'])
        st.dataframe(df.head())
        if st.button('Save to data/sample_water_level.csv'):
            os.makedirs('data', exist_ok=True)
            df.to_csv('data/sample_water_level.csv', index=False)
            st.success('Saved to data/sample_water_level.csv')
    else:
        if os.path.exists('data/sample_water_level.csv'):
            df = load_data('data/sample_water_level.csv')
            st.write('Loaded sample dataset (data/sample_water_level.csv)')
            st.dataframe(df)
        else:
            st.info('Tidak ada dataset. Jalankan generate_sample_data.py untuk membuat sample.')
            st.stop()
    
    # Tombol Preprocess Data
    st.markdown('---')
    st.subheader('📊 Preprocessing & Visualisasi Data')
    
    col1, col2 = st.columns(2)
    with col1:
        # Di menu Data, bagian tombol Preprocess:
        if st.button('🔧 Preprocess Data', use_container_width=True):
            with st.spinner('Memproses data...'):
                # Gunakan create_features(), bukan preprocess()
                df_processed = create_features(df)
                st.success('Data berhasil dipreproses!')
                st.write('**Data dengan fitur tambahan:**')
                st.dataframe(df_processed.head())
                
                # Tampilkan info fitur baru
                st.write('**Fitur yang ditambahkan:**')
                st.info(f"""
                - hour: {df_processed['hour'].iloc[-1]}
                - dayofyear: {df_processed['dayofyear'].iloc[-1]}
                - wl_3h_mean: {df_processed['wl_3h_mean'].iloc[-1]:.2f}
                - rain_3h_sum: {df_processed['rain_3h_sum'].iloc[-1]:.2f}
                """)
    
    with col2:
        st.write('')
    
    # Tabs untuk visualisasi
    tab1, tab2, tab3 = st.tabs(['📊 Histogram', '📦 Boxplot', '🔥 Heatmap Korelasi'])
    
    with tab1:
        st.subheader('Histogram Distribusi Data')
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_cols:
            selected_col = st.selectbox('Pilih kolom:', numeric_cols, key='hist')
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(df[selected_col].dropna(), bins=30, color='skyblue', edgecolor='black', alpha=0.7)
            ax.set_xlabel(selected_col)
            ax.set_ylabel('Frekuensi')
            ax.set_title(f'Histogram - {selected_col}')
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning('Tidak ada kolom numerik untuk histogram')
    
    with tab2:
        st.subheader('Boxplot Data')
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_cols:
            selected_cols = st.multiselect('Pilih kolom untuk boxplot:', numeric_cols, default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols, key='box')
            
            if selected_cols:
                fig, ax = plt.subplots(figsize=(12, 6))
                df[selected_cols].boxplot(ax=ax)
                ax.set_title('Boxplot Distribusi Data')
                ax.set_ylabel('Nilai')
                ax.grid(axis='y', alpha=0.3)
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.warning('Tidak ada kolom numerik untuk boxplot')
    
    with tab3:
        st.subheader('Heatmap Korelasi')
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) > 1:
            fig, ax = plt.subplots(figsize=(10, 8))
            correlation_matrix = numeric_df.corr()
            sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, ax=ax, cbar_kws={'label': 'Korelasi'})
            ax.set_title('Heatmap Korelasi Antar Fitur')
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning('Tidak ada kolom numerik yang cukup untuk visualisasi korelasi.')

if menu == 'Train Model':
    st.header('Train Model')
    if not os.path.exists('data/sample_water_level.csv'):
        st.warning('Dataset sample tidak ditemukan. Silakan buat menggunakan generate_sample_data.py atau upload.')
    else:
        st.write('Preprocessing dan training model RandomForest...')
        if st.button('Train'):
            from train_model import train_and_save
            train_and_save('data/sample_water_level.csv', MODEL_DIR + '/rf_model.pkl')
            st.success('Training selesai. Model disimpan di model/rf_model.pkl')

if menu == 'Predict (Realtime)':
    st.header('Prediksi Realtime')
    clf, scaler, le, metadata = load_artifacts()
    if clf is None:
        st.warning('Model belum dilatih. Silakan train model terlebih dahulu.')
    else:
        features = metadata.get('features', ['water_level_cm', 'rain_mm', 'flow_m3s', 'humidity', 'hour', 'dayofyear', 'wl_3h_mean', 'rain_3h_sum'])
        st.sidebar.subheader('Input fitur (manual)')
        # basic inputs
        wl = st.sidebar.number_input('Tinggi Air (cm)', min_value=0.0, value=90.0)
        rain = st.sidebar.number_input('Curah Hujan (mm/h)', min_value=0.0, value=5.0)
        flow = st.sidebar.number_input('Kecepatan Aliran (m3/s)', min_value=0.0, value=1.0)
        humidity = st.sidebar.number_input('Kelembaban (%)', min_value=0.0, max_value=100.0, value=85.0)
        hour = st.sidebar.slider('Jam', 0, 23, 12)
        dayofyear = st.sidebar.slider('Hari ke dalam tahun', 1, 366, 150)
        wl_3h = st.sidebar.number_input('Rata-rata Tinggi Air 3 jam', min_value=0.0, value=88.0)
        rain_3h = st.sidebar.number_input('Jumlah Hujan 3 jam (mm)', min_value=0.0, value=10.0)

        input_dict = {
            'water_level_cm': wl,
            'rain_mm': rain,
            'flow_m3s': flow,
            'humidity': humidity,
            'hour': hour,
            'dayofyear': dayofyear,
            'wl_3h_mean': wl_3h,
            'rain_3h_sum': rain_3h
        }

        if st.button('Predict'):
            label, conf = predict_from_dict(input_dict, clf, scaler, le, features)
            st.metric('Prediksi Level', label, delta=f'Confidence: {conf:.2f}')

            # simple rule-based suggestion
            if label == 'Bahaya':
                st.error('Peringatan: Bahaya! Evakuasi dan hubungi pihak berwenang.')
            elif label == 'Siaga':
                st.warning('Siaga: Persiapkan evakuasi dan pantau status sungai.')
            elif label == 'Waspada':
                st.info('Waspada: Periksa tanggul dan waspada terhadap kenaikan level.')
            else:
                st.success('Normal: Kondisi air dalam batas aman saat ini.')

if menu == 'Dashboard':
    st.header('📊 Dashboard Monitoring')
    if os.path.exists('data/sample_water_level.csv'):
        df = load_data('data/sample_water_level.csv')
        
        # Statistik ringkas
        st.subheader('📈 Statistik Ringkas')
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric('Rata-rata Tinggi Air (cm)', f"{df['water_level_cm'].mean():.2f}")
        with col2:
            st.metric('Max Tinggi Air (cm)', f"{df['water_level_cm'].max():.2f}")
        with col3:
            st.metric('Total Curah Hujan (mm)', f"{df['rain_mm'].sum():.2f}")
        with col4:
            st.metric('Rata-rata Kelembaban (%)', f"{df['humidity'].mean():.2f}")
        
        st.markdown('---')
        
        # Tabs untuk berbagai visualisasi
        tab1, tab2, tab3, tab4 = st.tabs(['📉 Tren Ketinggian Air', '🌧️ Tren Curah Hujan', '🔵 Scatter Plot', '🔥 Heatmap Korelasi'])
        
        with tab1:
            st.subheader('Tren Ketinggian Air Per Hari')
            # Group by date dan hitung rata-rata
            df['date'] = pd.to_datetime(df['timestamp']).dt.date
            daily_wl = df.groupby('date')['water_level_cm'].agg(['mean', 'max', 'min']).reset_index()
            
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(daily_wl['date'], daily_wl['mean'], marker='o', label='Rata-rata', linewidth=2, color='#1f77b4')
            ax.fill_between(daily_wl['date'], daily_wl['min'], daily_wl['max'], alpha=0.2, color='#1f77b4', label='Min-Max Range')
            ax.set_xlabel('Tanggal')
            ax.set_ylabel('Tinggi Air (cm)')
            ax.set_title('Tren Ketinggian Air Per Hari')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        
        with tab2:
            st.subheader('Tren Curah Hujan Per Hari')
            daily_rain = df.groupby('date')['rain_mm'].sum().reset_index()
            
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.bar(daily_rain['date'], daily_rain['rain_mm'], color='#2ca02c', alpha=0.7, edgecolor='black')
            ax.set_xlabel('Tanggal')
            ax.set_ylabel('Curah Hujan (mm)')
            ax.set_title('Tren Curah Hujan Per Hari')
            ax.grid(axis='y', alpha=0.3)
            plt.xticks(rotation=45)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        
        with tab3:
            st.subheader('Scatter Plot: Ketinggian Air vs Curah Hujan')
            fig, ax = plt.subplots(figsize=(10, 6))
            scatter = ax.scatter(df['rain_mm'], df['water_level_cm'], 
                               c=df['humidity'], cmap='viridis', s=50, alpha=0.6, edgecolor='black')
            ax.set_xlabel('Curah Hujan (mm/h)')
            ax.set_ylabel('Tinggi Air (cm)')
            ax.set_title('Pola Hubungan Ketinggian Air vs Curah Hujan')
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Kelembaban (%)')
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        
        with tab4:
            st.subheader('Heatmap Korelasi Antar Fitur')
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            correlation_matrix = df[numeric_cols].corr()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, ax=ax, cbar_kws={'label': 'Korelasi'})
            ax.set_title('Heatmap Korelasi Hubungan Fitur')
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        
    else:
        st.info('No data found. Upload or generate sample data first.')