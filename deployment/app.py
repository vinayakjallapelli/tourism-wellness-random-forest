from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Prospect Score", page_icon="🌿")
st.title("Wellness Prospect Score")
st.caption("Estimate purchase propensity before an outreach campaign.")
@st.cache_resource
def get_model():
    return joblib.load(Path(__file__).with_name("model.joblib"))

with st.form("prospect"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age", 18, 100, 37)
        tier = st.selectbox("City tier", [1, 2, 3])
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        income = st.number_input("Gross monthly income", 0, 2000000, 23000)
        marital = st.selectbox("Marital status", ["Single", "Unmarried", "Married", "Divorced"])
    with right:
        party = st.number_input("People travelling", 1, 10, 3)
        children = st.number_input("Children under five", 0, min(3, party), 1)
        stars = st.select_slider("Preferred hotel stars", [3, 4, 5])
        trips = st.number_input("Annual trips", 0, 50, 3)
        passport = st.checkbox("Passport available")
        car = st.checkbox("Owns a car")
    submitted = st.form_submit_button("Estimate purchase score")
if submitted:
    profile = pd.DataFrame([dict(Age=age, CityTier=tier, Occupation=occupation,
        NumberOfPersonVisiting=party, PreferredPropertyStar=stars, MaritalStatus=marital,
        NumberOfTrips=trips, Passport=int(passport), OwnCar=int(car),
        NumberOfChildrenVisiting=children, Designation=designation, MonthlyIncome=income)])
    model = get_model()
    probability = model.predict_proba(profile)[:, 1][0]
    st.metric("Model score", f"{probability:.1%}")
    st.write("At or above the 0.50 reference threshold" if probability >= .5 else
             "Below the 0.50 reference threshold")
    st.info("Use the score for ranking; it is not a guaranteed or calibrated wellness purchase probability.")
