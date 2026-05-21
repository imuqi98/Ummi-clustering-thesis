from sklearn.cluster import KMeans
import pandas as pd


def run_kmeans(df, features, k):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(df[features])

    result = df.copy()
    result["Cluster"] = labels

    # centroid
    centroids = pd.DataFrame(
        model.cluster_centers_,
        columns=features
    )

    # rata-rata centroid
    centroids["Score"] = centroids.mean(axis=1)

    # ranking cluster
    centroids = centroids.sort_values(
        by="Score",
        ascending=False
    )

    label_names = [
        "Kemampuan Sangat Tinggi",
        "Kemampuan Tinggi",
        "Kemampuan Sedang",
        "Kemampuan Rendah",
        "Kemampuan Sangat Rendah"
    ]

    cluster_mapping = {}

    for i, cluster_id in enumerate(centroids.index):
        if i < len(label_names):
            cluster_mapping[cluster_id] = label_names[i]
        else:
            cluster_mapping[cluster_id] = f"Cluster {cluster_id}"

    result["Kategori"] = result["Cluster"].map(cluster_mapping)

    return result, model