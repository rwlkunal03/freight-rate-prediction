"""End-to-end pipeline: validate -> train final model -> predict validation + December chart rows."""
import sys, json; sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from features import build_features, clean

PARAMS = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
              l2_regularization=1.0, random_state=0)
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)

def metrics(y, p):
    return dict(MAE=float(np.mean(np.abs(y-p))), RMSE=float(np.sqrt(np.mean((y-p)**2))),
                MAPE_pct=float(np.mean(np.abs(y-p)/y)*100), MedAPE_pct=float(np.median(np.abs(y-p)/y)*100),
                R2=float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)))

def fit(X, y, dist):                       # model predicts rate-per-mile, scaled back by distance
    return HGB(**PARAMS).fit(X, y / dist)

train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
val = pd.read_csv("data/validation.csv", parse_dates=["date"])
dec = pd.read_csv("data/december_chart_inputs.csv", parse_dates=["date"])

dm_train = clean(train).groupby("date")["market_index"].mean()
dm_val = clean(val).groupby("date")["market_index"].mean()
Xtr = build_features(train, dm_train); ytr = train["posted_rate"].values; dtr = train["distance"].values

# ---- 1. Time-based holdout (train Jan-Aug, test Sep-Oct) + rolling-origin folds ----
report = {"folds": []}
folds = [("2025-05-01","2025-07-01"), ("2025-07-01","2025-09-01"), ("2025-09-01","2025-11-01")]
for b, c in folds:
    tr = (train.date < b).values; te = ((train.date >= b) & (train.date < c)).values
    m = fit(Xtr[tr], ytr[tr], dtr[tr]); p = m.predict(Xtr[te]) * dtr[te]
    r = metrics(ytr[te], p); r["baseline_quote_x_distance_MAE"] = float(np.mean(np.abs(ytr[te]-Xtr.loc[te,"quote_x_distance"].values)))
    r.update(train_rows=int(tr.sum()), test_rows=int(te.sum()), test_period=f"{b} to {c}"); report["folds"].append(r)
    print(r)
json.dump(report, open(OUT/"cv_metrics.json", "w"), indent=2)

# ---- 2. Final model on ALL labeled data ----
final = fit(Xtr, ytr, dtr)
Xv = build_features(val, dm_val)
pred = np.clip(final.predict(Xv) * val["distance"].values, 1.0, None)
tmpl = pd.read_csv("data/validation_predictions_template.csv")
assert (tmpl.load_id.values == val.load_id.values).all()
tmpl["predicted_rate"] = pred.round(2)
tmpl.to_csv("validation_predictions.csv", index=False)
print("validation predictions:", tmpl.predicted_rate.describe().round(1).to_dict())

# ---- 3. December chart rows: only date varies; market inputs come from the daily average in validation.csv ----
coords = pd.concat([train[["pickup","pickup_lat","pickup_lon"]].rename(columns=lambda c: c.replace("pickup_","").replace("pickup","city")),
                    val[["pickup","pickup_lat","pickup_lon"]].rename(columns=lambda c: c.replace("pickup_","").replace("pickup","city"))]
                   ).drop_duplicates("city").set_index("city")
d = dec.copy()
for side in ["pickup", "delivery"]:
    d[f"{side}_lat"] = d[side].map(coords["lat"]); d[f"{side}_lon"] = d[side].map(coords["lon"])
v = clean(val)
d["market_index"] = d["date"].map(dm_val)
d["quote_signal"] = d["date"].map(v.groupby("date")["quote_signal"].mean())
Xd = build_features(d, dm_val)
dec["predicted_rate"] = (final.predict(Xd) * d["distance"].values).round(2)
dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
dec.to_csv("december_chart_predictions.csv", index=False)
print(dec[["date","predicted_rate"]].describe())
