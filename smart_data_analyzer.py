import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Title
st.title("📊 Smart Data Analyzer")
st.write("Upload a CSV file to analyze data")

# Upload File
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Dataset Preview
    st.write("## 📂 Dataset Preview")
    st.dataframe(df)

    # Statistical Summary
    st.write("## 📊 Statistical Summary")
    st.write(df.describe())

    # Select numeric columns
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    # ------------------ PROBABILITY ------------------
    st.write("## 🎯 Probability Insights")

    if numeric_cols:
        col = st.selectbox("Select column", numeric_cols)

        min_val = float(df[col].min())
        max_val = float(df[col].max())

        range_min = st.slider("Min Value", min_val, max_val, min_val)
        range_max = st.slider("Max Value", min_val, max_val, max_val)

        count = df[(df[col] >= range_min) & (df[col] <= range_max)].shape[0]
        total = df.shape[0]

        probability = count / total

        st.write(f"Probability that values lie between {range_min} and {range_max}: {probability:.3f}")

    # ------------------ DOT PRODUCT ------------------
    st.write("## 🔗 Row Similarity (Dot Product)")

    if len(numeric_cols) > 0:
        row1 = st.number_input("Row 1 index", 0, len(df)-1, 0)
        row2 = st.number_input("Row 2 index", 0, len(df)-1, 1)

        numeric_df = df[numeric_cols]

        vec1 = numeric_df.iloc[row1].values
        vec2 = numeric_df.iloc[row2].values

        dot_product = np.dot(vec1, vec2)

        st.write(f"Dot Product: {dot_product}")

    # ------------------ VISUALIZATION ------------------
    st.write("## 📈 Visualization")

    if numeric_cols:
        col_vis = st.selectbox("Select column to visualize", numeric_cols)

        fig, ax = plt.subplots()
        ax.hist(df[col_vis], bins=10)
        ax.set_title(f"Distribution of {col_vis}")

        st.pyplot(fig)

    # ------------------ INSIGHTS ------------------
    st.write("## 💡 Insights")

    for col in numeric_cols:
        mean = df[col].mean()
        std = df[col].std()

        st.write(f"🔹 {col}")
        st.write(f"Mean = {mean:.2f}, Std = {std:.2f}")

        if std > mean:
            st.write("👉 High variability in data")
        else:
            st.write("👉 Data is relatively stable")