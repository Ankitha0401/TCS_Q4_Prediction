import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.title("TCS Q4 Results Prediction")

# Load dataset
data = pd.read_csv("tcs_results.csv")

st.subheader("TCS Historical Results")
st.dataframe(data)

# Training data
train = data.dropna(subset=["Q4_Revenue", "Q4_Profit"])

features = [
    "Q1_Revenue",
    "Q2_Revenue",
    "Q3_Revenue",
    "Q1_Profit",
    "Q2_Profit",
    "Q3_Profit"
]

X = train[features]

# Revenue prediction
revenue_model = LinearRegression()
revenue_model.fit(X, train["Q4_Revenue"])

# Profit prediction
profit_model = LinearRegression()
profit_model.fit(X, train["Q4_Profit"])

# Latest year
latest = data[data["Q4_Revenue"].isna()].iloc[-1]

input_data = pd.DataFrame(
    [[latest[f] for f in features]],
    columns=features
)

revenue = revenue_model.predict(input_data)[0]
profit = profit_model.predict(input_data)[0]

# Display predictions
st.subheader("Predicted Q4 Results")

st.metric("Predicted Revenue", f"{revenue:,.2f}")
st.metric("Predicted Net Profit", f"{profit:,.2f}")

# Graph
st.subheader("Quarterly Revenue")

quarters = ["Q1", "Q2", "Q3", "Q4"]

values = [
    latest["Q1_Revenue"],
    latest["Q2_Revenue"],
    latest["Q3_Revenue"],
    revenue
]

fig, ax = plt.subplots()
ax.bar(quarters, values)
ax.set_ylabel("Revenue")
ax.set_title("TCS Quarterly Revenue Prediction")

st.pyplot(fig)
