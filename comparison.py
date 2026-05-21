import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from prep import load_default_data, preprocess_data


# ==========================
# LOAD & PREPROCESS DATA
# ==========================
raw_data = load_default_data()
clean_data = preprocess_data(raw_data)

features = clean_data.select_dtypes(include=["number"]).columns.tolist()

X = clean_data[features]

# NORMALIZATION
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

results = []


# ==========================
# EVALUATION FUNCTION
# ==========================
def evaluate_model(name, labels, X_data, runtime):
    # skip invalid cluster
    unique_clusters = len(set(labels))
    print(name, "clusters:", unique_clusters)
    if unique_clusters < 2:
        return

    silhouette = silhouette_score(X_data, labels)
    dbi = davies_bouldin_score(X_data, labels)
    ch = calinski_harabasz_score(X_data, labels)

    results.append({
        "Algoritma": name,
        "Silhouette Score": round(silhouette, 4),
        "Davies-Bouldin Index": round(dbi, 4),
        "Calinski-Harabasz Score": round(ch, 2),
        "Waktu (detik)": round(runtime, 4)
    })


# ==========================
# K-MEANS
# ==========================
start = time.time()

kmeans = KMeans(
    n_clusters=3,
    random_state=123,
    n_init=20
)

labels = kmeans.fit_predict(X_scaled)

runtime = time.time() - start

evaluate_model(
    "K-Means",
    labels,
    X_scaled,
    runtime
)


# ==========================
# AGGLOMERATIVE
# ==========================
start = time.time()

agg = AgglomerativeClustering(
    n_clusters=3,
    linkage="complete"
)

labels = agg.fit_predict(X_scaled)

runtime = time.time() - start

evaluate_model(
    "Agglomerative",
    labels,
    X_scaled,
    runtime
)


# ==========================
# DBSCAN
# ==========================
start = time.time()

dbscan = DBSCAN(
    eps=0.5,
    min_samples=3
)

labels = dbscan.fit_predict(X_scaled)

runtime = time.time() - start

# remove noise label (-1)
valid_mask = labels != -1

if valid_mask.sum() > 1:
    evaluate_model(
        "DBSCAN",
        labels[valid_mask],
        X_scaled[valid_mask],
        runtime
    )


# ==========================
# GMM
# ==========================
start = time.time()

gmm = GaussianMixture(
    n_components=3,
    covariance_type="full",
    random_state=42
)

labels = gmm.fit_predict(X_scaled)

runtime = time.time() - start

evaluate_model(
    "Gaussian Mixture",
    labels,
    X_scaled,
    runtime
)


# ==========================
# RESULTS
# ==========================
results_df = pd.DataFrame(results)

print("\nHASIL PERBANDINGAN ALGORITMA CLUSTERING\n")
print(results_df)

# save excel
results_df.to_excel(
    "hasil_perbandingan_algoritma.xlsx",
    index=False
)

# ==========================
# VISUALIZATION
# ==========================
plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Algoritma",
    y="Silhouette Score"
)

plt.title("Perbandingan Silhouette Score")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()