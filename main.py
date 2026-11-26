import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier, Pool

# Compatibility alias required by the legacy pickle (__main__.Preprocessor)
from preprocessing import Preprocessor
import __main__
__main__.Preprocessor = Preprocessor

BASE = Path(__file__).parent
META = json.loads((BASE / "meta.json").read_text(encoding="utf-8"))
PREP = joblib.load(BASE / "preprocessor.joblib")
MODEL = CatBoostClassifier()
MODEL.load_model(str(BASE / "model_hybrid_pso_catboost.cbm"))
COLS = META["selected_features"]
CATS = [c for c in META["cat_features"] if c in COLS]

st.set_page_config(page_title="Prediksi Gagal Bayar Pindar & Paylater", layout="wide")
st.title("Prediksi Gagal Bayar TWP90 — Pindar & Paylater")
st.caption("Prototipe penelitian; hasil prediksi bukan keputusan kredit dan bukan sistem produksi.")

with st.expander("Tentang model", expanded=False):
    st.write("Model: ", META["model_name"])
    st.write("Threshold prediksi: ", META["threshold"])
    st.write("Fitur model terpilih: ", ", ".join(COLS))

values = {}
st.subheader("Input profil peminjam")
cols = st.columns(3)
for i, f in enumerate(META["all_features"]):
    col = cols[i % 3]
    if f in META["cat_features"]:
        values[f] = col.selectbox(f, META["categories"][f], key=f)
    else:
        lo, hi = META["num_ranges"][f]
        med = float(META["medians"][f])
        # Avoid overly restrictive minimum/maximum and retain dataset ranges.
        values[f] = col.number_input(f, value=med, min_value=float(lo), max_value=float(hi), key=f)

if st.button("Prediksi risiko", type="primary"):
    try:
        row = pd.DataFrame([values])[META["all_features"]]
        row = PREP.transform(row)[COLS]
        prob = float(MODEL.predict_proba(row)[0, 1])
        pred = int(prob >= META["threshold"])
        st.subheader("Hasil")
        st.metric("Probabilitas gagal bayar", f"{prob*100:.2f}%")
        if pred:
            st.error("Prediksi: Berisiko gagal bayar TWP90")
        else:
            st.success("Prediksi: Tidak berisiko gagal bayar TWP90")
        st.caption(f"Threshold yang digunakan: {META['threshold']:.2f}")
        shap_values = MODEL.get_feature_importance(Pool(row, cat_features=CATS if CATS else None), type="ShapValues")[0, :-1]
        ranked = sorted(zip(COLS, shap_values, row.iloc[0].tolist()), key=lambda x: -abs(x[1]))[:5]
        st.subheader("Kontribusi fitur utama (SHAP)")
        st.dataframe(pd.DataFrame([{"Fitur": f, "Nilai input": v, "SHAP": float(s)} for f, s, v in ranked]), use_container_width=True)
        st.info("SHAP menunjukkan kontribusi fitur terhadap skor model pada prediksi ini; bukan sebab-akibat.")
    except Exception as e:
        st.exception(e)
