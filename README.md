# 👥 Vendel's Customer Clustering

A Streamlit machine learning app that groups customers into Window Shopper, Regular, and VIP using KMeans clustering.

## What it does
- Clusters customers by spending and visits
- Shows groups on a scatter chart
- Predicts which group a new customer belongs to
- Includes a guardrail for 0 spending / 0 visits
- Dark theme by default

## Model
- Algorithm: KMeans (n_clusters=3)
- Features: Spending (₦), Visits
- Scaling: StandardScaler
- Metric: Silhouette Score

## Tech Stack
- Python
- Streamlit
- Pandas
- Scikit-learn

## Run Locally
pip install -r requirements.txt
streamlit run app.py

## What I Learned
Clustering is unsupervised learning. There is no label or answer key, the model discovers groups by similarity. Scaling is important because spending values are much larger than visit counts.