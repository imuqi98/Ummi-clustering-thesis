import numpy as np
import pyswarms as ps
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score


def objective_function(x, data):
    scores = []

    for particle in x:
        selected_features = []

        for i, val in enumerate(particle):
            if val > 0.5:
                selected_features.append(i)

        if len(selected_features) < 2:
            scores.append(9999)
            continue

        subset = data.iloc[:, selected_features]

        try:
            model = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10
            )

            labels = model.fit_predict(subset)

            score = davies_bouldin_score(
                subset,
                labels
            )

            scores.append(score)

        except:
            scores.append(9999)

    return np.array(scores)


def run_feature_optimization(df):
    dimensions = df.shape[1]

    options = {
        'c1': 0.5,
        'c2': 0.3,
        'w': 0.9
    }

    optimizer = ps.single.GlobalBestPSO(
        n_particles=20,
        dimensions=dimensions,
        options=options
    )

    best_cost, best_pos = optimizer.optimize(
        objective_function,
        iters=30,
        data=df
    )

    selected_features = []

    for i, val in enumerate(best_pos):
        if val > 0.5:
            selected_features.append(df.columns[i])

    if len(selected_features) < 2:
        selected_features = list(df.columns)

    return selected_features