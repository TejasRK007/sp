import os
import threading
import traceback
import tkinter as tk
from tkinter import filedialog

import numpy as np
import pandas as pd
import yfinance as yf
import customtkinter as ctk

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =====================================================
# UI SETUP
# =====================================================
ctk.set_appearance_mode("Dark")

BG = "#121212"
CARD = "#1E1E1E"
ACCENT = "#4DA3FF"
SUCCESS = "#4CAF50"
ERROR = "#EF5350"
WARNING = "#FFC107"
SUBTLE = "#B0B0B0"
LOG_BG = "#2A2A2A"

root = ctk.CTk()
root.title("📈 Stock Price Predictor")
root.geometry("1100x700")
root.configure(fg_color=BG)
root.grid_columnconfigure(0, weight=1)
root.grid_rowconfigure(2, weight=1)

# =====================================================
# FONTS
# =====================================================
H1 = ctk.CTkFont("Roboto", 26, "bold")
H2 = ctk.CTkFont("Roboto", 20, "bold")
LBL = ctk.CTkFont("Roboto", 14)
VAL = ctk.CTkFont("Roboto", 42, "bold")
BTN = ctk.CTkFont("Roboto", 14, "bold")
LOGF = ctk.CTkFont("Consolas", 11)

# =====================================================
# UTILITIES
# =====================================================
def inr(v):
    return f"₹{v:,.2f}"

def log(msg, tag="general"):
    log_box.configure(state="normal")
    log_box.insert("end", msg + "\n", tag)
    log_box.configure(state="disabled")
    log_box.see("end")

# =====================================================
# DATA CLEANING
# =====================================================
def clean_numeric_columns(df):
    cols = ["Open", "High", "Low", "Close", "Volume"]
    for c in cols:
        if c in df.columns:
            df[c] = (
                df[c].astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("₹", "", regex=False)
            )
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(inplace=True)
    return df

# =====================================================
# LIVE DATA
# =====================================================
def fetch_live(symbol):
    stock = yf.Ticker(symbol + ".NS")
    df = stock.history(period="1y", interval="1d")
    if df.empty:
        raise ValueError("No live data found")
    df.reset_index(inplace=True)
    return df

# =====================================================
# FEATURES
# =====================================================
def add_features(df):
    df = df.copy()

    df["Return_1"] = df["Close"].pct_change()
    df["Return_5"] = df["Close"].pct_change(5)

    df["EMA_10"] = df["Close"].ewm(span=10).mean()
    df["EMA_20"] = df["Close"].ewm(span=20).mean()
    df["EMA_50"] = df["Close"].ewm(span=50).mean()

    df["Momentum_10"] = df["Close"] - df["Close"].shift(10)
    df["Volatility_20"] = df["Return_1"].rolling(20).std()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    df["Target"] = df["Close"].shift(-1) / df["Close"] - 1
    df.dropna(inplace=True)

    return df

# =====================================================
# MODEL (ROBUST + SAFE)
# =====================================================
def predict_price(df):
    features = [
        "Return_1", "Return_5",
        "EMA_10", "EMA_20", "EMA_50",
        "Momentum_10",
        "Volatility_20",
        "RSI"
    ]

    X = df[features]
    y = df["Target"]

    if len(df) < 80:
        raise ValueError("Not enough historical data")

    window = min(120, int(len(df) * 0.6))

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42
    )

    gb = GradientBoostingRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4
    )

    preds, actuals = [], []

    for i in range(window, len(df) - 1):
        X_train = X.iloc[i-window:i]
        y_train = y.iloc[i-window:i]
        X_test = X.iloc[i:i+1]

        rf.fit(X_train, y_train)
        gb.fit(X_train, y_train)

        pred = (
            0.6 * rf.predict(X_test)[0] +
            0.4 * gb.predict(X_test)[0]
        )

        preds.append(pred)
        actuals.append(y.iloc[i])

    # ---------- FALLBACK ----------
    if len(preds) == 0:
        rf.fit(X, y)
        final_return = rf.predict(X.iloc[-1:])[0]
        confidence = 50
    else:
        mae = mean_absolute_error(actuals, preds)
        confidence = max(0, min(100, 100 - mae * 200))
        final_return = np.mean(preds[-10:])

    last_price = df["Close"].iloc[-1]
    predicted_price = last_price * (1 + final_return)

    return predicted_price, confidence

# =====================================================
# CHART
# =====================================================
def plot_chart(frame, df, prediction):
    for w in frame.winfo_children():
        w.destroy()

    fig, ax = plt.subplots(figsize=(6, 3))
    recent = df.tail(60)

    ax.plot(recent["Close"], label="Close")
    ax.axhline(prediction, linestyle="--", label="Predicted")
    ax.legend()
    ax.set_title("Price Trend")

    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)

# =====================================================
# WORKFLOW
# =====================================================
def run_prediction(df, name):
    try:
        log("[INFO] Cleaning data...")
        df = clean_numeric_columns(df)

        log("[INFO] Feature engineering...")
        df = add_features(df)

        last_close = df["Close"].iloc[-1]

        log("[MODEL] Training model...")
        prediction, confidence = predict_price(df)

        pnl = prediction - last_close
        arrow = "↑" if pnl >= 0 else "↓"
        color = SUCCESS if pnl >= 0 else ERROR

        root.after(0, lambda: stock_lbl.configure(text=name))
        root.after(0, lambda: close_lbl.configure(text=f"Last Close: {inr(last_close)}"))
        root.after(0, lambda: price_lbl.configure(text=inr(prediction), text_color=color))
        root.after(0, lambda: pnl_lbl.configure(
            text=f"{arrow} {'Profit' if pnl>=0 else 'Loss'} {inr(abs(pnl))}",
            text_color=color
        ))
        root.after(0, lambda: conf_lbl.configure(
            text=f"Model Confidence: {confidence:.0f}%",
            text_color=SUCCESS if confidence > 70 else WARNING
        ))
        root.after(0, lambda: plot_chart(chart_frame, df, prediction))

        log("[OK] Prediction complete", "success")

    except Exception as e:
        log(f"[ERROR] {str(e)}", "error")
        log(traceback.format_exc(), "error")

    finally:
        root.after(0, progress.stop)
        root.after(0, progress.grid_forget)
        root.after(0, lambda: fetch_btn.configure(state="normal"))

# =====================================================
# INPUT HANDLERS
# =====================================================
def upload_csv():
    path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if not path:
        return
    df = pd.read_csv(path)
    name = os.path.splitext(os.path.basename(path))[0]
    start(df, name)

def fetch_live_data():
    symbol = symbol_entry.get().upper()
    if not symbol:
        return
    df = fetch_live(symbol)
    start(df, symbol)

def start(df, name):
    log_box.configure(state="normal")
    log_box.delete("1.0", "end")
    log_box.configure(state="disabled")

    progress.grid(row=1, column=0, padx=40, pady=(10, 0), sticky="ew")
    progress.start()
    fetch_btn.configure(state="disabled")

    threading.Thread(target=run_prediction, args=(df, name), daemon=True).start()

# =====================================================
# UI LAYOUT
# =====================================================
header = ctk.CTkFrame(root, fg_color="transparent")
header.grid(row=0, column=0, padx=40, pady=(30, 20), sticky="ew")
header.grid_columnconfigure(0, weight=1)

ctk.CTkLabel(header, text="Stock Price Predictor", font=H1).grid(row=0, column=0, sticky="w")

symbol_entry = ctk.CTkEntry(header, placeholder_text="RELIANCE / TCS / INFY")
symbol_entry.grid(row=0, column=1, padx=10)

fetch_btn = ctk.CTkButton(header, text="Fetch Live", font=BTN, fg_color=ACCENT, command=fetch_live_data)
fetch_btn.grid(row=0, column=2)

ctk.CTkButton(header, text="Upload CSV", font=BTN, command=upload_csv).grid(row=0, column=3, padx=10)

progress = ctk.CTkProgressBar(root, mode="indeterminate", progress_color=ACCENT)

content = ctk.CTkFrame(root, fg_color="transparent")
content.grid(row=2, column=0, padx=40, pady=(0, 40), sticky="nsew")
content.grid_columnconfigure(0, weight=1)
content.grid_columnconfigure(1, weight=2)

card = ctk.CTkFrame(content, fg_color=CARD, corner_radius=14)
card.grid(row=0, column=0, sticky="nsew", padx=(0, 20))

stock_lbl = ctk.CTkLabel(card, text="—", font=H2)
stock_lbl.pack(anchor="w", padx=30, pady=(25, 0))

close_lbl = ctk.CTkLabel(card, text="", font=LBL, text_color=SUBTLE)
close_lbl.pack(anchor="w", padx=30)

price_lbl = ctk.CTkLabel(card, text="--", font=VAL)
price_lbl.pack(anchor="w", padx=30, pady=(10, 0))

pnl_lbl = ctk.CTkLabel(card, text="", font=LBL)
pnl_lbl.pack(anchor="w", padx=30)

conf_lbl = ctk.CTkLabel(card, text="", font=LBL)
conf_lbl.pack(anchor="w", padx=30, pady=(0, 20))

chart_frame = ctk.CTkFrame(card, fg_color="transparent")
chart_frame.pack(fill="both", expand=True, padx=20, pady=10)

log_frame = ctk.CTkFrame(content, fg_color=LOG_BG, corner_radius=14)
log_frame.grid(row=0, column=1, sticky="nsew")

ctk.CTkLabel(log_frame, text="📜 Process Log", font=LBL, text_color=SUBTLE).pack(pady=(10, 0))

log_box = ctk.CTkTextbox(log_frame, font=LOGF, fg_color=LOG_BG)
log_box.pack(fill="both", expand=True, padx=12, pady=12)
log_box.configure(state="disabled")

log_box.tag_config("success", foreground=SUCCESS)
log_box.tag_config("error", foreground=ERROR)
log_box.tag_config("general", foreground=SUBTLE)

# =====================================================
# START
# =====================================================
root.mainloop()