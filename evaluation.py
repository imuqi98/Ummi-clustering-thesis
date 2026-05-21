from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score


def evaluate_clusters(X, labels):
    silhouette = silhouette_score(X, labels)
    dbi = davies_bouldin_score(X, labels)

    return {
        "Silhouette Score": round(silhouette, 4),
        "Davies-Bouldin Index": round(dbi, 4)
    }