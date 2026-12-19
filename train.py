"""Training script: Pakistan House Price AI (Zameen.com data)
Run:  python train.py data/zameen-updated.csv
"""
import sys, json, joblib
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

path = sys.argv[1] if len(sys.argv) > 1 else "data/zameen-updated.csv"
Path("model").mkdir(exist_ok=True)

# ---------- 1. LOAD ----------
df = pd.read_csv(path)
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
print("Columns:", list(df.columns))
print("Rows:", len(df))

# ---------- 2. CLEAN ----------
if "purpose" in df.columns:
    df = df[df["purpose"].str.lower().str.contains("sale")]

def to_marla(size, unit):
    u = str(unit).lower()
    if "kanal" in u: return size * 20
    if "marla" in u: return size
    if "yard" in u: return size / 30.25
    if "feet" in u or "ft" in u: return size / 272.25
    if "meter" in u: return size * 10.764 / 272.25
    return np.nan

df["marla"] = [to_marla(s, u) for s, u in zip(df["area_size"], df["area_type"])]
df = df.dropna(subset=["price", "marla", "city", "location", "property_type"])
df = df[(df["price"] > 5e5) & (df["marla"].between(1, 200))]
df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce").fillna(0).clip(0, 12)
df["baths"] = pd.to_numeric(df["baths"], errors="coerce").fillna(0).clip(0, 12)

# outliers: har city ke price-per-marla ke 1%-99% ke bahar wale nikal do
df["ppm"] = df["price"] / df["marla"]
lo = df.groupby("city")["ppm"].transform(lambda s: s.quantile(0.01))
hi = df.groupby("city")["ppm"].transform(lambda s: s.quantile(0.99))
df = df[(df["ppm"] >= lo) & (df["ppm"] <= hi)]

# kam-yaab locations ko 'other' (HistGradientBoosting limit 255 categories)
top_loc = df["location"].value_counts().head(200).index
df["location"] = np.where(df["location"].isin(top_loc), df["location"], "other")
print("Clean rows:", len(df))

CAT = ["property_type", "city", "location"]
NUM = ["bedrooms", "baths", "marla", "latitude", "longitude"]
for c in ["latitude", "longitude"]:
    if c not in df.columns: df[c] = np.nan
    df[c] = pd.to_numeric(df[c], errors="coerce")

# location -> median lat/lon (app mein user ko lat/lon nahi dena paray ga)
coords = df.groupby(["city", "location"])[["latitude", "longitude"]].median().reset_index()
coords.to_csv("model/coords.csv", index=False)

# ---------- 3. FEATURES ----------
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
X = df[CAT + NUM].copy()
X[CAT] = enc.fit_transform(X[CAT])
y = np.log1p(df["price"])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
cat_mask = [True] * len(CAT) + [False] * len(NUM)

# ---------- 4. MODELS ----------
def hgb(**kw):
    return HistGradientBoostingRegressor(categorical_features=cat_mask, max_iter=400,
                                         learning_rate=0.08, random_state=42, **kw)
models = {
    "RandomForest": RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42,
                                          min_samples_leaf=2),
    "GradientBoosting": hgb(),
}
results = {}
for name, m in models.items():
    Xa, Xb = (Xtr.fillna(-1), Xte.fillna(-1)) if name == "RandomForest" else (Xtr, Xte)
    m.fit(Xa, ytr)
    p = m.predict(Xb)
    results[name] = {
        "R2": float(r2_score(yte, p)),
        "MAE_PKR": float(mean_absolute_error(np.expm1(yte), np.expm1(p))),
        "MAPE_%": float(np.mean(np.abs(np.expm1(p) - np.expm1(yte)) / np.expm1(yte)) * 100),
    }
    print(name, results[name])

best = hgb(); best.fit(Xtr, ytr)
q10 = hgb(loss="quantile", quantile=0.10).fit(Xtr, ytr)   # lower bound
q90 = hgb(loss="quantile", quantile=0.90).fit(Xtr, ytr)   # upper bound
cover = float(np.mean((yte >= q10.predict(Xte)) & (yte <= q90.predict(Xte))))
print("80% interval coverage:", round(cover, 3))

imp = permutation_importance(best, Xte.iloc[:3000], yte.iloc[:3000], n_repeats=5, random_state=42)
importance = dict(sorted(zip(X.columns, imp.importances_mean.tolist()), key=lambda t: -t[1]))

# ---------- 5. SAVE ----------
joblib.dump({"model": best, "q10": q10, "q90": q90, "enc": enc, "cat": CAT, "num": NUM}, "model/bundle.joblib")
json.dump({"results": results, "importance": importance, "interval_coverage": cover,
           "rows": int(len(df))}, open("model/metrics.json", "w"), indent=2)
df[["city", "location", "property_type", "price", "marla", "latitude", "longitude"]] \
    .dropna(subset=["latitude", "longitude"]).sample(min(4000, len(df)), random_state=1) \
    .to_csv("model/map_sample.csv", index=False)
print("Done. Ab chalao: streamlit run app.py")
