from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


NOTES = [
    "Dijkstra's algorithm finds shortest paths from a source in graphs with non-negative edge weights.",
    "Database normalization reduces redundancy; 3NF removes transitive dependencies on non-prime attributes.",
    "Cross-validation splits data into k folds to estimate out-of-sample generalization error.",
    "Gradient descent updates parameters in the opposite direction of the loss gradient.",
]


def retrieve(query: str, top_k: int = 1):
    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform(NOTES + [query])
    sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
    best_idx = sims.argsort()[::-1][:top_k]
    return [(NOTES[i], float(sims[i])) for i in best_idx]


if __name__ == "__main__":
    q = "How do we avoid transitive dependencies in relational tables?"
    for text, score in retrieve(q):
        print(f"[{score:.3f}] {text}")
