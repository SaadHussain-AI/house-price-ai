import json, joblib
import numpy as np, pandas as pd, plotly.express as px, streamlit as st

st.set_page_config(page_title="Pakistan House Price AI", page_icon="🏠", layout="wide")

@st.cache_resource
def load():
    b = joblib.load("model/bundle.joblib")
    return b, json.load(open("model/metrics.json")), pd.read_csv("model/coords.csv"), pd.read_csv("model/map_sample.csv")
B, M, COORDS, MAP = load()

def fmt(x):
    return f"{x/1e7:.2f} Crore" if x >= 1e7 else f"{x/1e5:.1f} Lakh"

def predict(ptype, city, loc, beds, baths, marla):
    row = COORDS[(COORDS.city == city) & (COORDS.location == loc)]
    lat, lon = (row.latitude.iloc[0], row.longitude.iloc[0]) if len(row) else (np.nan, np.nan)
    X = pd.DataFrame([[ptype, city, loc, beds, baths, marla, lat, lon]], columns=B["cat"] + B["num"])
    X[B["cat"]] = B["enc"].transform(X[B["cat"]])
    return [float(np.expm1(B[k].predict(X)[0])) for k in ("q10", "model", "q90")]

st.title("🏠 Pakistan House Price AI")
st.caption("Zameen.com ke real data par trained Machine Learning model | Gradient Boosting + Quantile Intervals")

tab1, tab2, tab3 = st.tabs(["💰 Price Estimator", "🗺️ Market Map", "📊 Model Report"])
cats = B["enc"].categories_

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        city = st.selectbox("City", sorted(cats[1]))
        locs = sorted(COORDS[COORDS.city == city].location.unique())
        loc = st.selectbox("Location / Society", locs)
        ptype = st.selectbox("Property Type", sorted(cats[0]))
    with c2:
        marla = st.number_input("Area (Marla)", 1.0, 200.0, 5.0, 0.5)
        beds = st.slider("Bedrooms", 0, 10, 3)
        baths = st.slider("Bathrooms", 0, 10, 2)
        asking = st.number_input("Seller ki asking price (PKR) - optional", 0, 10**11, 0, 100000)
    if st.button("Predict Price", type="primary"):
        lo, mid, hi = predict(ptype, city, loc, beds, baths, marla)
        a, b, c = st.columns(3)
        a.metric("Low (10%)", fmt(lo)); b.metric("Fair Price", fmt(mid)); c.metric("High (90%)", fmt(hi))
        st.info(f"Per marla andaza: PKR {mid/marla:,.0f}")
        if asking > 0:   # MONETIZATION FEATURE: deal checker
            diff = (asking - mid) / mid * 100
            if asking > hi: st.error(f"❌ Overpriced: fair price se {diff:.0f}% zyada")
            elif asking < lo: st.success(f"🔥 Great deal: fair price se {abs(diff):.0f}% kam")
            else: st.warning(f"✅ Fair range mein hai ({diff:+.0f}%)")
with tab2:
    mc = st.selectbox("City dekho", sorted(MAP.city.unique()), key="mapcity")
    d = MAP[MAP.city == mc].copy(); d["price_per_marla"] = d.price / d.marla
    new_api = hasattr(px, "scatter_map")          # naya plotly: scatter_map, purana: scatter_mapbox
    scatter = px.scatter_map if new_api else px.scatter_mapbox
    fig = scatter(d, lat="latitude", lon="longitude", color="price_per_marla",
                  hover_name="location", zoom=10, height=550,
                  color_continuous_scale="Turbo",
                  range_color=(d.price_per_marla.quantile(.05), d.price_per_marla.quantile(.95)))
    fig.update_layout(**{("map_style" if new_api else "mapbox_style"): "open-street-map"},
                      margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    top = d.groupby("location").price_per_marla.median().sort_values(ascending=False).head(10)
    st.subheader("Sab se mehngay areas (PKR/marla)"); st.bar_chart(top)

with tab3:
    st.subheader("Model Comparison")
    st.dataframe(pd.DataFrame(M["results"]).T.style.format({"R2": "{:.3f}", "MAE_PKR": "{:,.0f}", "MAPE_%": "{:.1f}"}))
    st.subheader("Feature Importance (Permutation)")
    imp = pd.Series(M["importance"]).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "Importance", "index": "Feature"}), width="stretch")
    st.caption(f"Training rows: {M['rows']:,} | 80% prediction interval coverage: {M['interval_coverage']*100:.1f}%")