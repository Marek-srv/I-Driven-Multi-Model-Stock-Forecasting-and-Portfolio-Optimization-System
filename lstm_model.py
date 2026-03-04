import os
import numpy as np
import pandas as pd
import tensorflow as tf

# -------- GPU ENABLE --------
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("✅ Running on Mac GPU (Metal)")
else:
    print("❌ No GPU detected — running on CPU")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split


PROCESSED_PATH = "data/processed"
OUTPUT_PATH = "model_outputs/lstm"

os.makedirs(OUTPUT_PATH, exist_ok=True)

LOOKBACK_DAILY = 30
LOOKBACK_MONTHLY = 12
EPOCHS = 100
BATCH_SIZE = 80


def create_sequences(data, lookback):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(data[i, 0])  # predict log_return
    return np.array(X), np.array(y)


def build_lstm(input_shape):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(32))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")
    return model


def run_lstm(file):

    df = pd.read_csv(f"{PROCESSED_PATH}/{file}", parse_dates=["Date"])
    df = df.sort_values("Date")

    features = df.drop("Date", axis=1).values

    # Determine frequency
    if "daily" in file:
        lookback = LOOKBACK_DAILY
    else:
        lookback = LOOKBACK_MONTHLY

    if len(features) <= lookback:
        print(f"Skipping {file} (too small for LSTM)")
        return

    X, y = create_sequences(features, lookback)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = build_lstm((X.shape[1], X.shape[2]))

    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    print(f"Training LSTM for {file}")

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    # Forecast next 30 periods
    last_sequence = features[-lookback:]
    forecasts = []

    current_seq = last_sequence.copy()

    for _ in range(30):
        pred = model.predict(current_seq.reshape(1, lookback, -1), verbose=0)[0][0]
        forecasts.append(pred)

        new_row = current_seq[-1].copy()
        new_row[0] = pred  # update log_return
        current_seq = np.vstack((current_seq[1:], new_row))

    out = pd.DataFrame({
        "lstm_return_forecast": forecasts
    })

    out.to_csv(f"{OUTPUT_PATH}/{file.replace('.csv','')}_forecast.csv", index=False)

    print(f"Saved LSTM forecast for {file}")


if __name__ == "__main__":

    for file in os.listdir(PROCESSED_PATH):
        run_lstm(file)

    print("LSTM training complete.")
