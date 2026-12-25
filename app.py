import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crop Yield Predictor")


@st.cache_resource
def load_bundle():
    return joblib.load("models/app_bundle.joblib")


b = load_bundle()
latest, last_year = b["latest"], b["last_data_year"]

st.title("Crop Yield Predictor")

rows = latest
choice = {}
for col in ["State", "District", "Crop", "Season"]:
    choice[col] = st.selectbox(col, sorted(rows[col].unique()))
    rows = rows[rows[col] == choice[col]]
row = rows.iloc[0]

year = st.slider("Year", last_year + 1, 2040, 2030)
area = st.number_input("Area (hectares)", min_value=0.1, value=float(row["Area"]))
typical = b["rain"].loc[choice["State"]]
rainfall = st.number_input("Expected annual rainfall (mm)", min_value=0.0,
                           value=float(round(typical["Recent"])), key=choice["State"])
growth = st.slider("Assumed yearly yield change (%)", -3.0, 3.0, 0.0, 0.1,
                   help="Your own scenario assumption. It is not learned by the model.")

if st.button("Predict"):
    base_year = last_year + 1  # the model cannot learn anything beyond its data
    X = pd.DataFrame([{
        **choice,
        "Crop_Group": row["Crop_Group"],
        "Year": base_year,
        "Area": area,
        "Log_Area": np.log1p(area),
        "Rainfall": rainfall,
        "Rain_Lag1": typical["Recent"],
        "Rain_3yr_Avg": typical["Recent"],
        "Rain_LongTerm_Avg": typical["LongTerm"],
        "Rain_Anomaly_Pct": (rainfall - typical["LongTerm"]) / typical["LongTerm"] * 100,
        "Prev_Yield": row["Prev_Yield"],
        "Hist_Mean_Yield": row["Hist_Mean_Yield"],
    }])[b["features"]]

    estimate = max(float(b["model"].predict(X)[0]), 0.0)
    projected = estimate * (1 + growth / 100) ** (year - base_year)

    st.metric(f"Projected yield for {year} (production per hectare)", f"{projected:,.2f}")
    st.metric("Projected production", f"{projected * area:,.0f}")
    st.warning(
        f"This is a scenario, not a validated forecast. The data ends in {last_year} "
        f"(this combination was last recorded in {row['Last_Year']}). "
        "Cotton, jute and mesta production is recorded in bales, other crops mostly in tonnes."
    )

    history = b["history"]
    for col, value in choice.items():
        history = history[history[col] == value]
    st.subheader("Recorded yields")
    st.line_chart(history.set_index("Year")["Yield"])
