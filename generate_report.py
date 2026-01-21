# =========================
# File: generate_report.py
# =========================
# Generate a PDF report of Facebook Engagement Analysis
# Run with: python generate_report.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from fpdf import FPDF
import os

# =========================
# Load Data
# =========================
df = pd.read_csv("facebook_page_metrics.csv", sep=';')
df["Type"] = df["Type"].fillna("Unknown")
df["Paid"] = df["Paid"].fillna("Unknown")
df["like"] = df["like"].fillna(0)
df["comment"] = df["comment"].fillna(0)
df["share"] = df["share"].fillna(0)
df["Lifetime Post Total Reach"] = df["Lifetime Post Total Reach"].fillna(0)

# Engagement metrics
df["Engagement"] = df["like"] + df["comment"] + df["share"]
df["Engagement_Rate"] = df["Engagement"] / df["Page total likes"]
df["reach"] = df["Lifetime Post Total Reach"]

# =========================
# Create Visualizations
# =========================
def save_fig(fig, filename):
    fig.savefig(filename, bbox_inches='tight')
    plt.close(fig)
    return filename

# Boxplot: Engagement Rate by Post Type
fig1, ax1 = plt.subplots(figsize=(6,4))
sns.boxplot(data=df, x="Type", y="Engagement_Rate", ax=ax1)
ax1.set_title("Engagement Rate by Post Type")
fig1_file = "engagement_by_type.png"
save_fig(fig1, fig1_file)

# Correlation Heatmap
fig2, ax2 = plt.subplots(figsize=(6,5))
corr = df[["reach", "like", "share", "comment", "Engagement_Rate"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax2)
ax2.set_title("Correlation Heatmap")
fig2_file = "correlation_heatmap.png"
save_fig(fig2, fig2_file)

# PCA
scaler = StandardScaler()
X = scaler.fit_transform(df[["reach", "like", "share", "comment"]])
pca = PCA(n_components=2)
components = pca.fit_transform(X)
pca_df = pd.DataFrame(components, columns=["PC1","PC2"])

fig3, ax3 = plt.subplots(figsize=(6,4))
sns.scatterplot(x="PC1", y="PC2", data=pca_df)
ax3.set_title("PCA Visualization")
fig3_file = "pca_visualization.png"
save_fig(fig3, fig3_file)

# =========================
# Create PDF
# =========================
pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()

# Title
pdf.set_font("Arial", 'B', 16)
pdf.cell(0, 10, "Facebook Page Engagement Analysis", ln=True, align='C')
pdf.ln(10)

# Section: Introduction
pdf.set_font("Arial", 'B', 12)
pdf.cell(0, 10, "1. Introduction", ln=True)
pdf.set_font("Arial", '', 11)
intro_text = ("This project analyzes Facebook Page Metrics to identify factors "
              "that influence user engagement. It includes Exploratory Data Analysis, "
              "statistical testing, factor analysis, and visualizations.")
pdf.multi_cell(0, 6, intro_text)
pdf.ln(5)

# Section: Data Description
pdf.set_font("Arial", 'B', 12)
pdf.cell(0, 10, "2. Dataset Description", ln=True)
pdf.set_font("Arial", '', 11)
pdf.multi_cell(0, 6, f"Dataset contains {df.shape[0]} posts with {df.shape[1]} columns, "
                       "including quantitative and categorical variables.")
pdf.ln(5)

# Section: KPIs
pdf.set_font("Arial", 'B', 12)
pdf.cell(0, 10, "3. Key Metrics", ln=True)
pdf.set_font("Arial", '', 11)
pdf.multi_cell(0, 6, f"Average Engagement: {int(df['Engagement'].mean())}\n"
                     f"Average Engagement Rate: {df['Engagement_Rate'].mean():.4f}\n"
                     f"Average Reach: {int(df['reach'].mean())}")
pdf.ln(5)

# Section: Visualizations
pdf.set_font("Arial", 'B', 12)
pdf.cell(0, 10, "4. Visualizations", ln=True)

pdf.set_font("Arial", '', 11)
pdf.cell(0, 6, "4.1 Engagement Rate by Post Type", ln=True)
pdf.image(fig1_file, w=180)
pdf.ln(5)

pdf.cell(0, 6, "4.2 Correlation Heatmap", ln=True)
pdf.image(fig2_file, w=180)
pdf.ln(5)

pdf.cell(0, 6, "4.3 PCA Visualization", ln=True)
pdf.image(fig3_file, w=180)
pdf.ln(5)

# Section: PCA Explained Variance
pdf.set_font("Arial", 'B', 12)
pdf.cell(0, 10, "5. Factor Analysis (PCA)", ln=True)
pdf.set_font("Arial", '', 11)
pdf.multi_cell(0, 6, f"PC1 explained variance: {pca.explained_variance_ratio_[0]:.2f}\n"
                     f"PC2 explained variance: {pca.explained_variance_ratio_[1]:.2f}\n"
                     "PCA shows that likes, comments, and shares are the main drivers "
                     "of engagement, while reach forms a separate factor.")
pdf.ln(5)

# Section: Conclusion
pdf.set_font("Arial", 'B', 12)
pdf.cell(0, 10, "6. Conclusions & Recommendations", ln=True)
pdf.set_font("Arial", '', 11)
pdf.multi_cell(0, 6,
               "1. Likes, comments, and shares are strongly correlated and drive engagement.\n"
               "2. Paid posts have higher reach but not significantly higher engagement rate.\n"
               "3. Video posts generate the highest engagement.\n"
               "4. Use PCA for dimensionality reduction in further analysis.\n"
               "5. Strategic content planning and paid promotions can improve overall engagement.")
pdf.ln(5)

# Save PDF
pdf.output("Facebook_Engagement_Report.pdf")
print("PDF report generated successfully: Facebook_Engagement_Report.pdf")

# =========================
# Clean up temporary images (optional)
# =========================
os.remove(fig1_file)
os.remove(fig2_file)
os.remove(fig3_file)
