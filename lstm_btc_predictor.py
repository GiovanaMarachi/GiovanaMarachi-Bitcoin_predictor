import numpy as np
import pandas as pd
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import sys
from pathlib import Path
from datetime import datetime

from tensorflow.keras.callbacks import EarlyStopping
import plot_styles

# ================== Rutas relativas al archivo actual ==================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
# --- NUEVO ARCHIVO DE DATOS ---
CSV_NAME = "datos_btc_eth_unificados.csv"

# --- Modo prueba (activar con SMOKE_TEST=1) ---
SMOKE = os.getenv("SMOKE_TEST", "0") == "1"
if SMOKE:
    print("--- MODO SMOKE TEST ACTIVADO (Entrenamiento rápido) ---")
    seq_length = 10
    epochs = 2
    batch_size = 16
else:
    # valores “normales” de producción/experimentos
    seq_length = 20
    epochs = 100
    batch_size = 64

csv_file_path = DATA_DIR / CSV_NAME

# ======= Crear carpeta de corrida (run_YYYYMMDD-HHMMSS) =======
run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
RUN_DIR = OUT_DIR / f"run_{run_id}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

# --- Configurar estilo profesional ---
plot_styles.set_pub_style()
colors = plot_styles.get_colors()


# ================== Cargar CSV ==================
if not csv_file_path.exists():
    print(f" No se encontró el CSV en: {csv_file_path}")
    print("  (Asegúrate de haber ejecutado checkAndMerge_Datos.py)")
    sys.exit(1)

try:
    # 1. Leer el nuevo CSV. El timestamp ya es el índice.
    df = pd.read_csv(csv_file_path, index_col='timestamp', parse_dates=True)
    print(f" CSV leído: {csv_file_path}")
except Exception as e:
    print(f" Error al leer el CSV: {e}")
    sys.exit(1)

# Si estamos en modo SMOKE, recortamos el dataset drásticamente para probar rápido
if SMOKE and len(df) > 1000:
    print(" Recortando dataset a las últimas 1000 filas para prueba rápida...")
    df = df.tail(1000)

# ================== Preparación de Datos ==================
# Las columnas ya están limpias y estandarizadas por el script de merge.

# --- Definir la columna objetivo y las características ---
TARGET_COL = 'btc_close' # Queremos predecir el precio de cierre de Bitcoin

if TARGET_COL not in df.columns:
    print(f"Error: La columna objetivo '{TARGET_COL}' no se encuentra en el DataFrame.")
    sys.exit(1)

# Todas las columnas son características
features = list(df.columns)
data = df.values

# ================== Parámetros ==================
if len(data) < seq_length + 1:
    print(f" Muy pocos registros ({len(data)}). Se necesitan al menos {seq_length+1}.")
    sys.exit(1)

# ================== Escalado ==================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# ================== Secuencias ==================
def create_sequences(data, seq_len, target_idx):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i, target_idx]) # La 'y' es el valor del target en el siguiente paso
    return np.array(X), np.array(y)

# Encontrar el índice de nuestra columna objetivo
target_idx = features.index(TARGET_COL)
X, y = create_sequences(scaled_data, seq_length, target_idx)

print("Forma de X (secuencias, timesteps, features):", X.shape)
print("Forma de y (salida):", y.shape)

# ================== Split ==================
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# ================== Modelo ==================
model = Sequential([
    # La capa de entrada se adapta a la nueva forma de los datos
    LSTM(100, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    LSTM(100),
    Dropout(0.2),
    Dense(1) # Una única salida: el precio predicho
])

model.compile(optimizer="adam", loss="mean_squared_error")
model.summary() # Imprimir un resumen del modelo

# ================== CONFIGURAR PARADA TEMPRANA ==================
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10, # Número de épocas sin mejora antes de parar
    restore_best_weights=True # Restaurar los pesos del mejor modelo encontrado
)

# ================== Entrenar con el callback ==================
history = model.fit(
    X_train, y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping],
    verbose=1
)

# ================== Guardar modelo ==================
model_path = RUN_DIR / "model_btc_eth.h5"
model.save(model_path)

# ================== Predicción y desescalado ==================
predicted_scaled = model.predict(X_test)

# Para desescalar, necesitamos revertir la transformación.
# Creamos un array "dummy" con la misma forma que los datos originales (todas las features)
# y reemplazamos la columna del target con nuestras predicciones.

dummy_array_pred = np.zeros((len(predicted_scaled), len(features)))
dummy_array_pred[:, target_idx] = predicted_scaled.flatten()
predicted_prices = scaler.inverse_transform(dummy_array_pred)[:, target_idx]

# Hacemos lo mismo para los valores reales para poder compararlos
dummy_array_real = np.zeros((len(y_test), len(features)))
dummy_array_real[:, target_idx] = y_test.flatten()
real_prices = scaler.inverse_transform(dummy_array_real)[:, target_idx]

# ================== MÉTRICAS (normalizado y USD) ==================
eps = 1e-8
# 1) Normalizado (0-1)
y_true_norm = y_test.reshape(-1)
y_pred_norm = predicted_scaled.reshape(-1)
mae_norm = mean_absolute_error(y_true_norm, y_pred_norm)
rmse_norm = np.sqrt(mean_squared_error(y_true_norm, y_pred_norm))
mape_norm = np.mean(np.abs((y_true_norm - y_pred_norm) / (np.abs(y_true_norm) + eps))) * 100
precision_norm = 100 - mape_norm

# 2) USD (desescalado)
y_true_usd = real_prices.reshape(-1)
y_pred_usd = predicted_prices.reshape(-1)
mae_usd = mean_absolute_error(y_true_usd, y_pred_usd)
rmse_usd = np.sqrt(mean_squared_error(y_true_usd, y_pred_usd))
mape_usd = np.mean(np.abs((y_true_usd - y_pred_usd) / (np.abs(y_true_usd) + eps))) * 100
precision_usd = 100 - mape_usd

# Guardar CSV de métricas
metrics_path = RUN_DIR / "metrics.csv"
pd.DataFrame({
    "MAE_norm": [mae_norm],
    "RMSE_norm": [rmse_norm],
    "MAPE_norm (%)": [mape_norm],
    "Precisión_norm (%)": [precision_norm],
    "MAE_usd": [mae_usd],
    "RMSE_usd": [rmse_usd],
    "MAPE_usd (%)": [mape_usd],
    "Precisión_usd (%)": [precision_usd],
}).to_csv(metrics_path, index=False)

print("\n Métricas:")
print(f"  [Norm] MAE={mae_norm:.6f} RMSE={rmse_norm:.6f} MAPE={mape_norm:.4f}% Precisión={precision_norm:.4f}%")
print(f"  [USD ] MAE={mae_usd:.4f}  RMSE={rmse_usd:.4f}  MAPE={mape_usd:.4f}%  Precisión={precision_usd:.4f}%")
print(f"  Guardadas en: {metrics_path}")

# ================== Guardar resultados completos a CSV ==================
results_df = pd.DataFrame({
    'timestamp': df.index[train_size+seq_length:],
    'real_price': real_prices,
    'predicted_price': predicted_prices
})
results_csv_path = RUN_DIR / "results_comparison.csv"
results_df.to_csv(results_csv_path, index=False)
print(f" Resultados comparativos guardados en: {results_csv_path}")

# ================== Gráficos Profesionales ==================

# 1) Gráfico General (Full Test Set)
plt.figure()
plt.plot(results_df['timestamp'], results_df['real_price'], label="Precio Real (USD)", color=colors['real'])
plt.plot(results_df['timestamp'], results_df['predicted_price'], label="Precio Predicho (USD)", color=colors['pred'], linestyle='--')
plt.title("Predicción de Precio de Bitcoin (Full Test Set)")
plt.xlabel("Fecha")
plt.ylabel("Precio (USD)")
plt.legend()
plt.grid(True)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%m-%y %H:%M'))
plt.gcf().autofmt_xdate()
plot_styles.save_plot("prediction", RUN_DIR)
plt.close()

# 2) Detailed View (Últimos 150 puntos)
detailed_n = 150
if len(results_df) > detailed_n:
    detailed_df = results_df.tail(detailed_n)
    plt.figure()
    plt.plot(detailed_df['timestamp'], detailed_df['real_price'], label="Real", color=colors['real'], marker='.')
    plt.plot(detailed_df['timestamp'], detailed_df['predicted_price'], label="Predicho", color=colors['pred'], linestyle='--', marker='x')
    plt.title(f"Vista Detallada (Últimos {detailed_n} puntos)")
    plt.xlabel("Fecha")
    plt.ylabel("Precio (USD)")
    plt.legend()
    plt.grid(True)
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%m-%y %H:%M'))
    plt.gcf().autofmt_xdate()
    plot_styles.save_plot("prediction_detailed", RUN_DIR)
    plt.close()

# 3) Best Prediction Zoom (Ventana de 100 puntos con menor MAE)
zoom_n = 100
if len(results_df) > zoom_n:
    maes = []
    for j in range(len(results_df) - zoom_n):
        window = results_df.iloc[j : j + zoom_n]
        m = mean_absolute_error(window['real_price'], window['predicted_price'])
        maes.append(m)
    
    best_idx = np.argmin(maes)
    best_df = results_df.iloc[best_idx : best_idx + zoom_n]
    
    plt.figure()
    plt.plot(best_df['timestamp'], best_df['real_price'], label="Real", color=colors['real'], marker='o', markersize=4)
    plt.plot(best_df['timestamp'], best_df['predicted_price'], label="Predicho", color=colors['pred'], linestyle='--', marker='x', markersize=4)
    plt.title(f"Best Match Zoom (Ventana con menor MAE: {maes[best_idx]:.2f})")
    plt.xlabel("Fecha")
    plt.ylabel("Precio (USD)")
    plt.legend()
    plt.grid(True)
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%m-%y %H:%M'))
    plt.gcf().autofmt_xdate()
    plot_styles.save_plot("prediction_best_zoom", RUN_DIR)
    plt.close()

# 4) Gráfico de Pérdida (Log Scale)
plt.figure()
plt.plot(history.history["loss"], label="Entrenamiento", color=colors['train_loss'])
plt.plot(history.history["val_loss"], label="Validación", color=colors['val_loss'])
plt.yscale('log') # Escala logarítmica para ver mejor la convergencia pequeña
plt.title("Pérdida del Modelo (Escala Logarítmica)")
plt.xlabel("Época")
plt.ylabel("MSE (log)")
plt.legend()
plt.grid(True)
plot_styles.save_plot("loss", RUN_DIR)
plt.close()

# ================== Historial a CSV ==================
hist_csv = RUN_DIR / "history.csv"
pd.DataFrame(history.history).to_csv(hist_csv, index=False)

print("\n Proceso completado.")
print(f" Carpeta de corrida: {RUN_DIR}")
print(f" Métricas: {metrics_path}")
