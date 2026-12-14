import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)
import matplotlib.pyplot as plt

st.set_page_config(page_title="Prediksi IHSG Multi-Model", layout="wide")


@st.cache_resource
def load_artifacts():
    lstm = tf.keras.models.load_model('lstm_ihsg_model.keras')
    xgb = XGBRegressor()
    xgb.load_model('xgb_ihsg_model.json')
    sarimax_params = np.load('sarimax_params.npy')

    scaler_X = joblib.load('scaler_X.pkl')
    scaler_y = joblib.load('scaler_y.pkl')
    df_model = pd.read_csv('ihsg_model_ready.csv', parse_dates=['Date'], index_col='Date')
    hasil_uji = pd.read_csv('hasil_evaluasi_uji.csv', parse_dates=['Date'], index_col='Date')
    return lstm, xgb, sarimax_params, scaler_X, scaler_y, df_model, hasil_uji


lstm_model, xgb_model, sarimax_params, scaler_X, scaler_y, df_model, hasil_uji = load_artifacts()
feature_cols = [col for col in df_model.columns if col != 'IHSG']
exog_cols = ['OIL', 'GOLD', 'USDIDR', 'SP500', 'VIX', 'CPI', 'BI_rate', 'US_rate']

# --- SIDEBAR: FILTER ON/OFF MODEL ---
st.sidebar.header("Filter Model Forecasting")
st.sidebar.caption("Aktifkan atau nonaktifkan model untuk membandingkan hasil prediksi:")

show_lstm = st.sidebar.toggle("LSTM (Deep Learning)", value=True)
show_sarimax = st.sidebar.toggle("SARIMAX(1,1,1)", value=True)
show_xgb = st.sidebar.toggle("XGBoost Regressor", value=True)

active_models = []
if show_lstm:
    active_models.append("LSTM")
if show_sarimax:
    active_models.append("SARIMAX(1,1,1)")
if show_xgb:
    active_models.append("XGBoost")

st.sidebar.divider()
st.sidebar.markdown(
    "**Identitas Proyek:**\n"
    "- Andi Muhammad Syahri Ramadhan\n"
    "- NIM: 2455301024\n"
    "- Dataset: Multi-Asset (2010–2026)"
)

# --- HEADER UTAMA ---
st.title("Dashboard Prediksi Indeks Harga Saham Gabungan (IHSG)")
st.markdown(
    "Perbandingan Tiga Algoritma *Time Series Forecasting* "
    "(**LSTM**, **SARIMAX**, dan **XGBoost**) Berdasarkan Indikator Makroekonomi Multi-Aset"
)

if not active_models:
    st.warning("Tidak ada model yang aktif. Silakan nyalakan minimal satu tombol filter model pada panel sebelah kiri.")
    st.stop()

tab1, tab2 = st.tabs([
    "Simulasi Prediksi Hari Bursa Berikutnya",
    "Evaluasi & Perbandingan Data Uji (2023–2026)"
])

# === TAB 1: SIMULASI PREDIKSI 3 MODEL ===
with tab1:
    st.subheader("Simulasi Prediksi Penutupan IHSG")
    st.write("Masukkan atau sesuaikan nilai indikator pasar terakhir untuk melihat hasil prediksi dari model yang sedang aktif:")

    last_row = df_model.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ihsg_prev = st.number_input("IHSG Penutupan Terakhir", value=float(round(last_row['IHSG'], 2)), step=10.0)
        usdidr = st.number_input("Kurs USD/IDR", value=float(round(last_row['USDIDR'], 2)), step=50.0)
    with c2:
        sp500 = st.number_input("Indeks S&P 500", value=float(round(last_row['SP500'], 2)), step=10.0)
        vix = st.number_input("Indeks Volatilitas (VIX)", value=float(round(last_row['VIX'], 2)), step=0.5)
    with c3:
        oil = st.number_input("Harga Minyak (OIL)", value=float(round(last_row['OIL'], 2)), step=1.0)
        gold = st.number_input("Harga Emas (GOLD)", value=float(round(last_row['GOLD'], 2)), step=10.0)
    with c4:
        bi_rate = st.number_input("BI Rate (%)", value=float(round(last_row['BI_rate'], 2)), step=0.25)
        us_rate = st.number_input("Fed / US Rate (%)", value=float(round(last_row['US_rate'], 2)), step=0.25)
        cpi = st.number_input("CPI (Inflasi)", value=float(round(last_row['CPI'], 2)), step=0.1)

    if st.button("Jalankan Prediksi Model Aktif", type="primary"):
        # Siapkan jendela 10 hari terakhir untuk input fitur
        window_df = df_model.tail(10).copy()
        idx_last = window_df.index[-1]

        window_df.loc[idx_last, 'OIL'] = oil
        window_df.loc[idx_last, 'GOLD'] = gold
        window_df.loc[idx_last, 'USDIDR'] = usdidr
        window_df.loc[idx_last, 'SP500'] = sp500
        window_df.loc[idx_last, 'VIX'] = vix
        window_df.loc[idx_last, 'CPI'] = cpi
        window_df.loc[idx_last, 'BI_rate'] = bi_rate
        window_df.loc[idx_last, 'US_rate'] = us_rate
        window_df.loc[idx_last, 'Rate_Spread'] = bi_rate - us_rate
        window_df.loc[idx_last, 'IHSG_lag1'] = ihsg_prev

        X_window_scaled = scaler_X.transform(window_df[feature_cols].values)
        X_window_df = pd.DataFrame(X_window_scaled, columns=feature_cols)

        preds = {}

        # 1. Prediksi LSTM
        if show_lstm:
            X_seq = np.expand_dims(X_window_scaled, axis=0)  # Shape: (1, 10, 18)
            delta_scaled = lstm_model.predict(X_seq, verbose=0).flatten()
            delta_lstm = scaler_y.inverse_transform(delta_scaled.reshape(-1, 1)).flatten()[0]
            preds["LSTM"] = float(ihsg_prev + delta_lstm)

        # 2. Prediksi SARIMAX(1,1,1) — Diselaraskan ke titik acuan ihsg_prev terbaru
        if show_sarimax:
            hist_df = df_model.tail(250).copy()
            hist_scaled = pd.DataFrame(
                scaler_X.transform(hist_df[feature_cols].values),
                columns=feature_cols
            )
            next_exog = X_window_df[exog_cols].iloc[[-1]].values

            hist_y_updated = np.append(hist_df['IHSG'].values[:-1], ihsg_prev)
            hist_exog_updated = np.vstack([hist_scaled[exog_cols].values[:-1], next_exog])

            sarimax_inf = SARIMAX(
                hist_y_updated,
                exog=hist_exog_updated,
                order=(1, 1, 1),
                enforce_stationarity=False,
                enforce_invertibility=False
            ).filter(sarimax_params)
            preds["SARIMAX(1,1,1)"] = float(sarimax_inf.forecast(steps=1, exog=next_exog)[0])

        # 3. Prediksi XGBoost Regressor
        if show_xgb:
            delta_xgb = float(xgb_model.predict(X_window_scaled[-1:])[0])
            preds["XGBoost"] = float(ihsg_prev + delta_xgb)

        st.divider()
        st.subheader("Hasil Prediksi IHSG Hari Bursa Berikutnya")
        metric_cols = st.columns(len(preds))
        for col_ui, (model_name, pred_val) in zip(metric_cols, preds.items()):
            diff_val = pred_val - ihsg_prev
            col_ui.metric(
                label=f"Prediksi {model_name}",
                value=f"{pred_val:,.2f} Poin",
                delta=f"{diff_val:+.2f} poin dari penutupan terakhir"
            )

        # Bar chart perbandingan nilai prediksi antarmodel aktif dengan ruang label yang proporsional
        fig_bar, ax_bar = plt.subplots(figsize=(8.5, 3.6))
        colors = {'LSTM': '#1f77b4', 'SARIMAX(1,1,1)': '#2ca02c', 'XGBoost': '#ff7f0e'}
        bar_names = list(preds.keys())
        bar_vals = list(preds.values())
        bar_colors = [colors[m] for m in bar_names]

        bars = ax_bar.bar(bar_names, bar_vals, color=bar_colors, width=0.42)
        ax_bar.axhline(
            ihsg_prev,
            color='black',
            linestyle='--',
            linewidth=1.1,
            label=f'IHSG Terakhir ({ihsg_prev:,.2f})'
        )

        all_vals = bar_vals + [ihsg_prev]
        val_min, val_max = min(all_vals), max(all_vals)
        span = max(val_max - val_min, val_max * 0.004)
        ax_bar.set_ylim(val_min - span * 0.25, val_max + span * 0.30)

        ax_bar.set_ylabel("Indeks IHSG (Poin)")
        ax_bar.set_title("Perbandingan Angka Prediksi Antarmodel Aktif", fontweight='bold', pad=12)
        ax_bar.grid(axis='y', linestyle=':', alpha=0.5)
        ax_bar.legend(loc='upper right')

        for bar in bars:
            yval = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                yval + span * 0.04,
                f"{yval:,.2f}",
                ha='center',
                va='bottom',
                fontweight='bold'
            )

        plt.tight_layout()
        st.pyplot(fig_bar)

# === TAB 2: EVALUASI HISTORIS & FILTER 14 HARI BURSA ===
with tab2:
    st.subheader("Perbandingan Aktual vs Prediksi pada Periode Uji")

    mode_data = st.radio(
        "Pilih Cakupan Hari Evaluasi:",
        [
            "Seluruh Data Uji (2023–2026)",
            "14 Hari Bursa Aktif Terakhir (Tanpa Hari Libur BEI)"
        ],
        horizontal=True
    )

    if mode_data == "14 Hari Bursa Aktif Terakhir (Tanpa Hari Libur BEI)":
        df_eval_view = hasil_uji[hasil_uji['IHSG_Aktual'] != hasil_uji['IHSG_Kemarin']].tail(14).copy()
    else:
        df_eval_view = hasil_uji.copy()

    # Hitung tabel metrik hanya untuk model yang sedang ON
    model_map = []
    if show_lstm:
        model_map.append(("LSTM (Deep Learning)", "Pred_LSTM", "#1f77b4", "--"))
    if show_sarimax:
        model_map.append(("SARIMAX(1,1,1)", "Pred_SARIMAX", "#2ca02c", "-."))
    if show_xgb:
        model_map.append(("XGBoost Regressor", "Pred_XGBoost", "#ff7f0e", ":"))

    rows_metric = []
    for label, col_name, _, _ in model_map:
        y_t = df_eval_view['IHSG_Aktual']
        y_p = df_eval_view[col_name]
        rows_metric.append({
            "Model": label,
            "MAE": round(mean_absolute_error(y_t, y_p), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_t, y_p)), 2),
            "MAPE (%)": round(mean_absolute_percentage_error(y_t, y_p) * 100, 2),
            "R2 Score": round(r2_score(y_t, y_p), 4)
        })

    st.dataframe(pd.DataFrame(rows_metric), use_container_width=True, hide_index=True)

    # Plot grafik dinamis mengikuti filter model ON/OFF
    fig_line, ax_line = plt.subplots(figsize=(13, 4.8))
    x_axis = df_eval_view.index.strftime('%Y-%m-%d') if len(df_eval_view) <= 30 else df_eval_view.index
    marker_style = 'o' if len(df_eval_view) <= 30 else None

    ax_line.plot(
        x_axis,
        df_eval_view['IHSG_Aktual'],
        color='black',
        linewidth=1.8,
        marker=marker_style,
        label='IHSG Aktual'
    )
    for label, col_name, color_hex, line_style in model_map:
        ax_line.plot(
            x_axis,
            df_eval_view[col_name],
            color=color_hex,
            linestyle=line_style,
            linewidth=1.4,
            marker=marker_style,
            label=f"Prediksi {label}"
        )

    ax_line.set_title(f"Grafik Perbandingan Aktual vs Prediksi ({mode_data})", fontweight='bold')
    ax_line.set_xlabel("Tanggal")
    ax_line.set_ylabel("Indeks IHSG (Poin)")
    if len(df_eval_view) <= 30:
        plt.xticks(rotation=45)
    ax_line.grid(True, linestyle='--', alpha=0.5)
    ax_line.legend(loc='best')
    plt.tight_layout()
    st.pyplot(fig_line)

    # Tabel detail angka
    cols_to_show = ['IHSG_Aktual'] + [m[1] for m in model_map]
    st.caption("Detail Angka Aktual vs Prediksi Model Aktif:")
    st.dataframe(df_eval_view[cols_to_show].tail(14).round(2), use_container_width=True)