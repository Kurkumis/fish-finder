"""Classification and retrieval metrics on L2-normalized embeddings."""
import numpy as np


def knn_predict(train_x, train_y, test_x, n_classes, k=10, temperature=0.07):
    """Weighted k-nearest-neighbour vote on L2-normalized features."""
    sims = test_x @ train_x.T  # cosine similarities, shape (n_test, n_train)
    nearest = np.argpartition(-sims, k, axis=1)[:, :k]  # indices of the k closest photos
    nearest_sims = np.take_along_axis(sims, nearest, axis=1)
    weights = np.exp(nearest_sims / temperature)  # closer neighbours vote more strongly
    votes = np.zeros((len(test_x), n_classes))
    for c in range(n_classes):
        votes[:, c] = (weights * (train_y[nearest] == c)).sum(axis=1)
    return votes.argmax(axis=1)


def retrieval_precision(train_x, train_y, query_x, query_y, ks=(1, 5)):
    """Share of the k nearest database photos that have the query's class (averaged)."""
    sims = query_x @ train_x.T
    order = np.argsort(-sims, axis=1)[:, : max(ks)]  # nearest first
    hits = train_y[order] == query_y[:, None]  # (n_query, max_k)
    return {f"p@{k}": float(hits[:, :k].mean()) for k in ks}