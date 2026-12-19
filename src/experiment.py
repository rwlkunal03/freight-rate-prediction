import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge
from features import build_features, clean

d = pd.read_csv("data/train_test.csv", parse_dates=["date"])
dm = clean(d).groupby("date")["market_index"].mean()
X = build_features(d, dm); y = d["posted_rate"].values; dist = d["distance"].values

def metrics(y, p):
    return dict(MAE=np.mean(np.abs(y-p)), RMSE=np.sqrt(np.mean((y-p)**2)),
                MAPE=np.mean(np.abs(y-p)/y)*100, MedAPE=np.median(np.abs(y-p)/y)*100)

def fit_predict(kind, tr, te):
    p = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    if kind == "baseline_quote":
        return X.loc[te, "quote_x_distance"].values
    if kind == "hgb_rate":
        m = HGB(**p).fit(X.loc[tr], y[tr]); return m.predict(X.loc[te])
    if kind == "hgb_log":
        m = HGB(**p).fit(X.loc[tr], np.log(y[tr])); return np.exp(m.predict(X.loc[te]))
    if kind == "hgb_rpm":
        m = HGB(**p).fit(X.loc[tr], y[tr]/dist[tr]); return m.predict(X.loc[te])*dist[te]
    if kind == "hgb_rpm_abs":
        m = HGB(loss="absolute_error", **p).fit(X.loc[tr], y[tr]/dist[tr]); return m.predict(X.loc[te])*dist[te]
    if kind == "hgb_log_abs":
        m = HGB(loss="absolute_error", **p).fit(X.loc[tr], np.log(y[tr])); return np.exp(m.predict(X.loc[te]))

# rolling-origin folds: train on months before, test on the next 2 months (mirrors Nov-Dec deployment)
folds = [("2025-01-01","2025-05-01","2025-07-01"), ("2025-01-01","2025-07-01","2025-09-01"), ("2025-01-01","2025-09-01","2025-11-01")]
rows = []
for kind in ["baseline_quote","hgb_rate","hgb_log","hgb_rpm","hgb_rpm_abs","hgb_log_abs"]:
    for a, b, c in folds:
        tr = (d.date >= a) & (d.date < b); te = (d.date >= b) & (d.date < c)
        r = metrics(y[te], fit_predict(kind, tr.values, te.values)); r.update(model=kind, fold=b); rows.append(r)
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.groupby("model")[["MAE","RMSE","MAPE","MedAPE"]].mean().round(2))
print(res[res.fold=="2025-09-01"].set_index("model")[["MAE","RMSE","MAPE","MedAPE"]].round(2))
