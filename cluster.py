import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.title("👥 Vendel's Customer Clustering")
st.write("Which group does this customer belong to?")

data = pd.DataFrame({
    "spending": [2000,3000,1500,4000,2500, 18000,22000,20000,25000,17000, 45000,50000,48000,55000,42000],
    "visits": [2,3,1,4,2, 9,11,10,12,8, 18,20,19,22,17]
})

scaler = StandardScaler()
X = scaler.fit_transform(data)

model = KMeans(n_clusters=3, random_state=42, n_init=10)
data["cluster"] = model.fit_predict(X)

score = silhouette_score(X, data["cluster"])
st.metric("Silhouette Score", f"{score:.2f}")
st.caption("Closer to 1 = groups are well separated")

# Name clusters by average spending
order = data.groupby("cluster")["spending"].mean().sort_values().index
names = {order[0]: "Window Shopper", order[1]: "Regular", order[2]: "VIP"}
data["group"] = data["cluster"].map(names)

st.scatter_chart(data, x="spending", y="visits", color="group")
st.divider()

spending = st.slider("Spending (₦)", 0, 60000, 20000, step=1000)
visits = st.slider("Visits", 0, 25, 10)

if st.button("Find Group"):
    if spending == 0 or visits == 0:
        st.error("Window Shopper - no spending or no visits")
    else:
        new = scaler.transform([[spending, visits]])
        cluster = model.predict(new)[0]
        st.success(f"This customer is: {names[cluster]}")