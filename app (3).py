from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Smart Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap');
.stApp {background:#090b10;color:#f4f4f5;font-family:Inter,sans-serif;}
.block-container {max-width:1100px;padding-top:2rem;}
.hero {padding:38px 22px;border:1px solid #292d38;border-radius:18px;
background:linear-gradient(135deg,#171a23,#0c0e14);text-align:center;margin-bottom:25px;}
.brand {color:#ff3548;font-family:Orbitron,sans-serif;letter-spacing:4px;font-weight:800;}
.hero h1 {font-family:Orbitron,sans-serif;font-size:clamp(28px,5vw,46px);}
.red {color:#ff3548;}
div[data-testid="stForm"] {background:#10131b;padding:22px;border:1px solid #292d38;border-radius:15px;}
.stButton>button,.stFormSubmitButton>button {background:#ff3548;color:white;border:0;border-radius:8px;font-weight:700;min-height:45px;}
div[data-testid="stMetric"] {background:#12151e;border:1px solid #292d38;border-radius:12px;padding:18px;}
div[data-testid="stMetricValue"] {color:#ff3548;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    return joblib.load(Path(__file__).parent / "model.pkl")

try:
    artifact = load_artifact()
    model = artifact["model"]
    features = artifact["features"]
except Exception as e:
    st.error(f"Model load nahi hua: {e}")
    st.stop()

st.markdown("""
<div class="hero">
  <div class="brand">PAKAUTO AI</div>
  <h1>SMART CAR PRICE<br><span class="red">PREDICTOR</span></h1>
  <p>Pakistani used-car price estimation in PKR</p>
</div>
""", unsafe_allow_html=True)

st.write("Apni car ki details enter karein.")

with st.form("car_prediction_form"):
    left, right = st.columns(2)

    with left:
        make = st.text_input("Car Brand", "Toyota")
        car_model = st.text_input("Car Model", "Corolla")
        version = st.text_input("Version / Variant", "GLi")
        year = st.number_input("Manufacturing Year", 1980, 2027, 2018)
        cc = st.number_input("Engine Capacity (CC)", 100, 10000, 1300, step=100)

    with right:
        assembly = st.selectbox("Assembly", ["Local", "Imported"])
        mileage = st.number_input("Mileage (KM)", 0, 2000000, 80000, step=5000)
        city = st.text_input("Registered City", "Islamabad")
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

    submitted = st.form_submit_button("PREDICT CAR PRICE", use_container_width=True)

if submitted:
    if not all([make.strip(), car_model.strip(), version.strip(), city.strip()]):
        st.error("Please tamam fields fill karein.")
    else:
        car = {
            "Make": make.strip(),
            "Model": car_model.strip(),
            "Version": version.strip(),
            "Make_Year": int(year),
            "CC": int(cc),
            "Assembly": assembly,
            "Mileage": int(mileage),
            "Registered City": city.strip(),
            "Transmission": transmission
        }
        try:
            input_df = pd.DataFrame([car])[features]
            price = float(model.predict(input_df)[0])
            st.metric("Estimated Car Price", f"PKR {price:,.0f}")
            st.dataframe(pd.DataFrame([car]), use_container_width=True, hide_index=True)
            st.warning(
                "Yeh model ka estimated price hai, guaranteed selling price nahi. "
                "Actual price condition, documents aur current market ke mutabiq badal sakti hai."
            )
        except Exception as e:
            st.error(f"Prediction error: {e}")

st.caption("Smart Car Price Predictor | Python + Machine Learning + Streamlit")
