import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="TCS Q4 Prediction", layout="wide")
st.title("TCS Q4 Results Prediction")

uploaded_file = st.file_uploader("Upload your TCS CSV file", type="csv")

try:
    if uploaded_file:
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_csv("tcs_results.csv")
except FileNotFoundError:
    st.error("Upload a CSV file to continue.")
    st.stop()

required = [
    "Year",
    "Q1_Revenue", "Q2_Revenue", "Q3_Revenue", "Q4_Revenue",
    "Q1_Profit", "Q2_Profit", "Q3_Profit", "Q4_Profit",
]

missing = [column for column in required if column not in data.columns]
if missing:
    st.error("CSV is missing these columns: " + ", ".join(missing))
    st.stop()

for column in required:
    data[column] = pd.to_numeric(data[column], errors="coerce")

data = data.dropna(subset=["Year"]).sort_values("Year").reset_index(drop=True)

st.sidebar.header("Filters")

first_year = int(data["Year"].min())
last_year = int(data["Year"].max())

if first_year < last_year:
    years = st.sidebar.slider(
        "Show years",
        min_value=first_year,
        max_value=last_year,
        value=(first_year, last_year),
    )
    filtered = data[data["Year"].between(years[0], years[1])]
else:
    filtered = data

show_revenue = st.sidebar.checkbox("Show revenue", value=True)
show_profit = st.sidebar.checkbox("Show profit", value=True)

st.subheader("Filtered TCS results")
st.dataframe(filtered, use_container_width=True, hide_index=True)

if show_revenue:
    revenue_columns = ["Year", "Q1_Revenue", "Q2_Revenue", "Q3_Revenue", "Q4_Revenue"]
    st.subheader("Revenue by year")
    st.line_chart(filtered[revenue_columns].set_index("Year"))

if show_profit:
    profit_columns = ["Year", "Q1_Profit", "Q2_Profit", "Q3_Profit", "Q4_Profit"]
    st.subheader("Profit by year")
    st.line_chart(filtered[profit_columns].set_index("Year"))

st.subheader("Predict Q4")

features = [
    "Q1_Revenue", "Q2_Revenue", "Q3_Revenue",
    "Q1_Profit", "Q2_Profit", "Q3_Profit",
]

training_data = data.dropna(
    subset=features + ["Q4_Revenue", "Q4_Profit"]
)
prediction_rows = data[
    data[["Q4_Revenue", "Q4_Profit"]].isna().any(axis=1)
].dropna(subset=features)

if len(training_data) < 2:
    st.warning("At least two years with complete Q4 results are needed for prediction.")
elif prediction_rows.empty:
    st.info("No year with blank Q4 results was found in the CSV.")
else:
    prediction_year = st.selectbox(
        "Choose the year to predict",
        prediction_rows["Year"].astype(int).tolist(),
    )
    row = prediction_rows[
        prediction_rows["Year"] == prediction_year
    ].iloc[0]

    revenue_model = LinearRegression()
    profit_model = LinearRegression()

    revenue_model.fit(training_data[features], training_data["Q4_Revenue"])
    profit_model.fit(training_data[features], training_data["Q4_Profit"])

    inputs = pd.DataFrame([[row[column] for column in features]], columns=features)

    predicted_revenue = revenue_model.predict(inputs)[0]
    predicted_profit = profit_model.predict(inputs)[0]

    left, right = st.columns(2)

    if show_revenue:
        left.metric("Predicted Q4 revenue", f"{predicted_revenue:,.2f}")

    if show_profit:
        right.metric("Predicted Q4 profit", f"{predicted_profit:,.2f}")

    result = pd.DataFrame([{
        "Year": int(prediction_year),
        "Predicted Q4 Revenue": predicted_revenue,
        "Predicted Q4 Profit": predicted_profit,
    }])

    st.download_button(
        "Download prediction",
        result.to_csv(index=False),
        file_name="tcs_q4_prediction.csv",
        mime="text/csv",
    )

st.caption("The sample figures are illustrative. Predictions depend on the data you provide.")
