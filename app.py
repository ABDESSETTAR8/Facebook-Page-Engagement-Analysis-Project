# =========================
# File: app.py
# =========================

import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================
# Load Data
# =========================
@st.cache_data
def load_data():
    # Load CSV with correct separator
    df = pd.read_csv("facebook_page_metrics.csv", sep=';')

    # Fill missing categorical values to avoid Streamlit errors
    df["Type"] = df["Type"].fillna("Unknown")
    df["Paid"] = df["Paid"].fillna("Unknown")

    # Fill missing numerical values to avoid PCA errors
    df["like"] = df["like"].fillna(0)
    df["comment"] = df["comment"].fillna(0)
    df["share"] = df["share"].fillna(0)
    df["Lifetime Post Total Reach"] = df["Lifetime Post Total Reach"].fillna(0)

    # Create Engagement metrics
    df["Engagement"] = df["like"] + df["comment"] + df["share"]
    df["Engagement_Rate"] = df["Engagement"] / df["Page total likes"]

    # Create a reach column for consistency
    df["reach"] = df["Lifetime Post Total Reach"]

    return df

df = load_data()

# =========================
# Sidebar Filters
# =========================
st.sidebar.title("Filters")

post_type = st.sidebar.multiselect(
    "Select Post Type",
    options=df["Type"].unique(),
    default=df["Type"].unique()
)

paid_filter = st.sidebar.multiselect(
    "Paid vs Organic",
    options=df["Paid"].unique(),
    default=df["Paid"].unique()
)

df_filtered = df[
    (df["Type"].isin(post_type)) &
    (df["Paid"].isin(paid_filter))
]

# =========================
# KPI Indicators
# =========================
st.title("Facebook Page Engagement Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Engagement",
    int(df_filtered["Engagement"].mean())
)

col2.metric(
    "Average Engagement Rate",
    round(df_filtered["Engagement_Rate"].mean(), 4)
)

col3.metric(
    "Average Reach",
    int(df_filtered["reach"].mean())
)

# =========================
# Interactive Charts
# =========================

# Engagement by Post Type
fig1 = px.box(
    df_filtered,
    x="Type",
    y="Engagement_Rate",
    title="Engagement Rate by Post Type",
    width=800,
    height=500
)
st.plotly_chart(fig1, use_container_width=True)

# Correlation Heatmap
corr = df_filtered[["reach", "like", "share", "comment", "Engagement_Rate"]].corr()
fig2 = px.imshow(
    corr,
    text_auto=True,
    title="Correlation Heatmap",
    width=800,
    height=500
)
st.plotly_chart(fig2, use_container_width=True)

# PCA Visualization
scaler = StandardScaler()
X = scaler.fit_transform(
    df_filtered[["reach", "like", "share", "comment"]]
)

pca = PCA(n_components=2)
components = pca.fit_transform(X)

pca_df = pd.DataFrame(
    components,
    columns=["PC1", "PC2"]
)

fig3 = px.scatter(
    pca_df,
    x="PC1",
    y="PC2",
    title="PCA Visualization of Engagement Factors",
    width=800,
    height=500
)
st.plotly_chart(fig3, use_container_width=True)

# =========================
# Footer
# =========================
st.markdown("""
**Instructions to Run Locally:**
1. Ensure `facebook_page_metrics.csv` is in the same directory.
2. Install dependencies:
   `pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn streamlit plotly`
3. Run:
   `streamlit run app.py`
""")
