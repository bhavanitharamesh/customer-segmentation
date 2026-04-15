import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 🔥 FIX for VS Code plot issue
plt.switch_backend('TkAgg')

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("Mall_Customers.csv")

print("🚀 Program Started\n")

print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nMissing Values:\n", df.isnull().sum())
print("\nStatistical Summary:\n", df.describe())

# =========================
# SELECT FEATURES
# =========================
x = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# =========================
# ELBOW METHOD
# =========================
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42, n_init=10)
    kmeans.fit(x)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.tight_layout()
plt.show()

# =========================
# APPLY KMEANS
# =========================
kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(x)

# =========================
# VISUALIZE CLUSTERS
# =========================
plt.figure()

plt.scatter(x.iloc[y_kmeans == 0, 0], x.iloc[y_kmeans == 0, 1], label="Cluster 1")
plt.scatter(x.iloc[y_kmeans == 1, 0], x.iloc[y_kmeans == 1, 1], label="Cluster 2")
plt.scatter(x.iloc[y_kmeans == 2, 0], x.iloc[y_kmeans == 2, 1], label="Cluster 3")
plt.scatter(x.iloc[y_kmeans == 3, 0], x.iloc[y_kmeans == 3, 1], label="Cluster 4")
plt.scatter(x.iloc[y_kmeans == 4, 0], x.iloc[y_kmeans == 4, 1], label="Cluster 5")

# Centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    marker="X",
    label="Centroids"
)

plt.title("Customer Segmentation")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.show()

# =========================
# ADD CLUSTER COLUMN
# =========================
df["Cluster"] = y_kmeans

print("\nClustered Data:\n", df.head())

# =========================
# CLUSTER SUMMARY
# =========================
cluster_summary = df.groupby("Cluster")[["Annual Income (k$)", "Spending Score (1-100)", "Age"]].mean()
print("\nCluster Summary:\n", cluster_summary)

# =========================
# COUNT PLOT
# =========================
plt.figure()
sns.countplot(x="Cluster", data=df)
plt.title("Number of Customers in Each Cluster")
plt.tight_layout()
plt.show()

print("\n✅ ALL GRAPHS COMPLETED")