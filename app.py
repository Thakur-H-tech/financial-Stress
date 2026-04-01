import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from tensorflow.keras.models import load_model

# Load models
model = load_model("model.keras", compile=False)
scaler = joblib.load("scaler.pkl")
nlp_model = joblib.load("nlp_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Financial Analyzer", layout="wide")

st.title("💳 AI Financial Health Analyzer")
st.caption("Upload your bank statement to detect financial stress")

# File upload
uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# NLP prediction
def predict_category(desc):
    desc = clean_text(desc)
    vec = vectorizer.transform([desc])
    return nlp_model.predict(vec)[0]

if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📄 Raw Data")
    st.dataframe(df)

    # Categorization
    df["Category"] = df["Description"].apply(predict_category)

    st.subheader("📊 Categorized Data")
    st.dataframe(df)

    # Financial calculations
    income = df[df["Amount"] > 0]["Amount"].sum()
    expenses = abs(df[df["Amount"] < 0]["Amount"].sum())
    savings = income - expenses
    debt = 10000

    savings_ratio = savings / income if income != 0 else 0
    expense_ratio = expenses / income if income != 0 else 0
    debt_income_ratio = debt / income if income != 0 else 0

    # Model prediction
    features = np.array([[income, expenses, savings, debt,
                          savings_ratio, expense_ratio, debt_income_ratio]])

    features = scaler.transform(features)
    prediction = model.predict(features)[0][0]
    risk_score = int(prediction * 100)

    # Dashboard
    col1, col2, col3 = st.columns(3)
    col1.metric("💰 Income", f"₹{int(income)}")
    col2.metric("💸 Expenses", f"₹{int(expenses)}")
    col3.metric("💾 Savings", f"₹{int(savings)}")

    st.subheader("📊 Risk Score")
    st.progress(risk_score)
    st.write(f"Risk Score: {risk_score}/100")

    if risk_score > 70:
        st.error("🔴 High Financial Stress")
    elif risk_score > 40:
        st.warning("🟠 Moderate Risk")
    else:
        st.success("🟢 Financially Stable")

    # Category graph
    st.subheader("📈 Spending by Category")
    category_spend = df[df["Amount"] < 0].groupby("Category")["Amount"].sum().abs()
    st.bar_chart(category_spend)

    # Suggestions
    st.subheader("🤖 Recommendations")

    if risk_score > 70:
        st.info("Reduce unnecessary spending and focus on debt repayment.")
    elif risk_score > 40:
        st.info("Track expenses and increase savings.")
    else:
        st.info("You are financially stable. Consider investing.")

    # Insights
    st.subheader("📌 Insights")
    st.write(f"Savings Ratio: {savings_ratio:.2f}")
    st.write(f"Expense Ratio: {expense_ratio:.2f}")
    st.write(f"Debt Ratio: {debt_income_ratio:.2f}")

else:
    st.info("👆 Upload a bank statement to start")