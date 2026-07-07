import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
)

sns.set_theme(style="whitegrid", palette="Set2")
fig_dir = "charts"
os.makedirs(fig_dir, exist_ok=True)

# =========================================================
# 1. LOAD & CLEAN
# =========================================================
df = pd.read_csv("aapl_raw.csv")
raw_rows = len(df)

df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None)
df = df.sort_values("Date").reset_index(drop=True)

dupes = df.duplicated(subset=["Date"]).sum()
df = df.drop_duplicates(subset=["Date"])

missing_before = df.isna().sum().sum()
df = df.dropna()

# Sanity check: High >= Low, prices > 0
invalid = df[(df["High"] < df["Low"]) | (df["Open"] <= 0) | (df["Close"] <= 0)]
df = df.drop(invalid.index)

clean_rows = len(df)

log = []
log.append(f"Raw rows: {raw_rows}")
log.append(f"Duplicate dates removed: {dupes}")
log.append(f"Missing values found (raw): {missing_before}")
log.append(f"Invalid OHLC rows removed: {len(invalid)}")
log.append(f"Final clean rows: {clean_rows}")
log.append(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

# =========================================================
# 2. FEATURE ENGINEERING
# =========================================================
df["DailyReturn"] = df["Close"].pct_change()
df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))
df["MA20"] = df["Close"].rolling(20).mean()
df["MA50"] = df["Close"].rolling(50).mean()
df["MA200"] = df["Close"].rolling(200).mean()
df["Volatility20"] = df["DailyReturn"].rolling(20).std()

# RSI (14-day)
delta = df["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
df["RSI14"] = 100 - (100 / (1 + rs))

df["Year"] = df["Date"].dt.year

df.to_csv("aapl_cleaned_features.csv", index=False)

# =========================================================
# 3. EXPLORATORY ANALYSIS
# =========================================================

# 3.1 Full history closing price (log scale, since Apple grew ~1000x+)
plt.figure(figsize=(11,5))
plt.plot(df["Date"], df["Close"], color="#264653", linewidth=1)
plt.yscale("log")
plt.title("AAPL Closing Price — Full History (1980–2024, log scale)")
plt.ylabel("Closing Price (USD, log scale)")
plt.tight_layout()
plt.savefig(f"{fig_dir}/01_full_history_price.png", dpi=140)
plt.close()

# 3.2 Recent 5-year price with moving averages
recent = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=5*365)]
plt.figure(figsize=(11,5))
plt.plot(recent["Date"], recent["Close"], label="Close", color="#264653", linewidth=1.2)
plt.plot(recent["Date"], recent["MA50"], label="50-Day MA", color="#e76f51", linewidth=1.2)
plt.plot(recent["Date"], recent["MA200"], label="200-Day MA", color="#2a9d8f", linewidth=1.2)
plt.title("AAPL Closing Price — Last 5 Years with Moving Averages")
plt.ylabel("Price (USD)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{fig_dir}/02_recent_price_ma.png", dpi=140)
plt.close()

# 3.3 Daily return distribution
plt.figure(figsize=(8,5))
sns.histplot(df["DailyReturn"].dropna(), bins=100, kde=True, color="#457b9d")
plt.title("Distribution of Daily Returns (Full History)")
plt.xlabel("Daily Return")
plt.xlim(-0.15, 0.15)
plt.tight_layout()
plt.savefig(f"{fig_dir}/03_return_distribution.png", dpi=140)
plt.close()

# 3.4 Volatility over time (rolling 20-day std, annualized-ish view by year)
yearly_vol = df.groupby("Year")["DailyReturn"].std().dropna()
plt.figure(figsize=(11,5))
plt.bar(yearly_vol.index.astype(str), yearly_vol.values, color="#e63946")
plt.title("Average Daily Return Volatility by Year")
plt.ylabel("Std Dev of Daily Returns")
plt.xticks(rotation=90, fontsize=7)
plt.tight_layout()
plt.savefig(f"{fig_dir}/04_volatility_by_year.png", dpi=140)
plt.close()

# 3.5 Volume trend (recent 5 years)
plt.figure(figsize=(11,4))
plt.bar(recent["Date"], recent["Volume"], color="#8ecae6", width=1.0)
plt.title("Trading Volume — Last 5 Years")
plt.ylabel("Volume")
plt.tight_layout()
plt.savefig(f"{fig_dir}/05_volume_trend.png", dpi=140)
plt.close()

# 3.6 Correlation heatmap of engineered features
feat_corr_cols = ["Close", "Volume", "DailyReturn", "MA20", "MA50", "MA200", "Volatility20", "RSI14"]
corr = df[feat_corr_cols].corr()
plt.figure(figsize=(8,6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0, vmin=-1, vmax=1)
plt.title("Correlation Matrix — Price & Technical Indicators")
plt.tight_layout()
plt.savefig(f"{fig_dir}/06_feature_correlation.png", dpi=140)
plt.close()

# =========================================================
# 4. PREDICTION TASK: Next-Day Price Direction (Up/Down)
# =========================================================
model_df = df.dropna(subset=["MA20","MA50","MA200","Volatility20","RSI14","DailyReturn"]).copy()

# Target: will tomorrow's close be higher than today's close?
model_df["NextDayUp"] = (model_df["Close"].shift(-1) > model_df["Close"]).astype(int)
model_df = model_df.dropna(subset=["NextDayUp"])

feature_cols = ["DailyReturn", "MA20", "MA50", "MA200", "Volatility20", "RSI14", "Volume"]

# Use only recent ~10 years for a more relevant/stationary regime, still large sample
model_recent = model_df[model_df["Date"] >= model_df["Date"].max() - pd.Timedelta(days=10*365)].copy()

X = model_recent[feature_cols]
y = model_recent["NextDayUp"]

# Time-ordered split (no shuffling, since this is time series) — last 20% as test
split_idx = int(len(model_recent) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42),
}

results = []
probs_dict = {}
preds_dict = {}
for name, model in clf_models.items():
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    probs = model.predict_proba(X_test_s)[:, 1]
    preds_dict[name] = preds
    probs_dict[name] = probs
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1": f1_score(y_test, preds),
        "AUC": roc_auc_score(y_test, probs),
    })

results_df = pd.DataFrame(results)
results_df.to_csv("direction_prediction_results.csv", index=False)
print(results_df.to_string(index=False))

baseline_up_rate = y_test.mean()
print(f"\nBaseline (always predict 'Up') accuracy: {max(baseline_up_rate, 1-baseline_up_rate):.4f}")

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15,5))
for ax, (name, preds) in zip(axes, preds_dict.items()):
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Down", "Up"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
plt.tight_layout()
plt.savefig(f"{fig_dir}/07_confusion_matrices.png", dpi=140)
plt.close()

# ROC curves
plt.figure(figsize=(7,7))
for name, probs in probs_dict.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)
plt.plot([0,1],[0,1],"--", color="gray", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Next-Day Price Direction Prediction")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{fig_dir}/08_roc_curves.png", dpi=140)
plt.close()

# Feature importance (Random Forest)
rf = clf_models["Random Forest"]
fi = pd.DataFrame({"Feature": feature_cols, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False)
plt.figure(figsize=(7,5))
sns.barplot(data=fi, x="Importance", y="Feature", color="#2a9d8f")
plt.title("Feature Importance — Random Forest (Direction Prediction)")
plt.tight_layout()
plt.savefig(f"{fig_dir}/09_feature_importance.png", dpi=140)
plt.close()

# Save findings
findings = {
    "raw_rows": raw_rows,
    "clean_rows": clean_rows,
    "duplicates_removed": int(dupes),
    "date_min": str(df["Date"].min().date()),
    "date_max": str(df["Date"].max().date()),
    "all_time_return_pct": (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100,
    "avg_daily_return_pct": df["DailyReturn"].mean() * 100,
    "daily_return_std_pct": df["DailyReturn"].std() * 100,
    "most_volatile_year": int(yearly_vol.idxmax()),
    "most_volatile_year_std": yearly_vol.max(),
    "least_volatile_year": int(yearly_vol.idxmin()),
    "least_volatile_year_std": yearly_vol.min(),
    "modeling_window_start": str(model_recent["Date"].min().date()),
    "modeling_window_end": str(model_recent["Date"].max().date()),
    "test_set_size": len(y_test),
    "baseline_accuracy": max(baseline_up_rate, 1 - baseline_up_rate),
    "best_model": results_df.sort_values("AUC", ascending=False).iloc[0]["Model"],
    "best_model_auc": results_df.sort_values("AUC", ascending=False).iloc[0]["AUC"],
    "best_model_accuracy": results_df.sort_values("AUC", ascending=False).iloc[0]["Accuracy"],
}
with open("findings.json", "w") as f:
    json.dump(findings, f, indent=2, default=str)

with open("cleaning_log.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log))
print("\nFindings:", json.dumps(findings, indent=2, default=str))
print("\nCharts:", sorted(os.listdir(fig_dir)))
