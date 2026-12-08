"""Step 4a: turn every query into a feature vector x (the "context" the router sees).

x = [ 1 (bias) | 8 PCA components of a sentence embedding | 5 simple text signals ]  -> 14 numbers

Only the QUESTION text is used: the fixed instruction we appended to every prompt
("Think briefly, then finish with ... Answer: <letter>") is stripped, because a real
user's query would not contain it.

No leakage: the PCA and the scaling are FITTED ON THE TRAIN SPLIT ONLY (minus the
excluded ids) and then applied unchanged to id_test and ood.

Outputs (in data/):
  embeddings.npy, embeddings_ids.json   raw 384-dim sentence embeddings (cache; slow part)
  features.npz                          ids, X, split, source, feature names, and the fitted
                                        transform (so route.py can featurize NEW queries later);
                                        also task-type shares (task_probs) and the embeddings (E)

Usage:
  python features.py            # build (re-uses the embedding cache if present)
  python features.py --rebuild  # recompute the embeddings too
"""
import argparse
import json
import os
import re

import numpy as np

import config

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small (~90 MB), fast on CPU, 384 dims
N_PCA = 8   # chosen by 5-fold CV on the train split: 8 beat 16/32/64/128 (more dims overfit 554 rows)
FEATURES_PATH = os.path.join(config.DATA_DIR, "features.npz")
EMB_PATH = os.path.join(config.DATA_DIR, "embeddings.npy")
EMB_IDS_PATH = os.path.join(config.DATA_DIR, "embeddings_ids.json")
EXCLUDED_PATH = os.path.join(config.DATA_DIR, "excluded_ids.json")
HAND_NAMES = ["log_words", "log_numbers", "has_options", "has_code", "question_marks"]
CLUSTER_KS = (4, 6, 8)   # topic groups (k-means on embeddings); linucb.py picks which to use

# Step 9 (ood_router.py): "what kind of task is this?" scores. Each query is compared with
# these short descriptions (written from general knowledge, NOT fitted to any data), so they
# mean the same thing for question types the router never trained on (e.g. code, trivia).
TASK_DESCRIPTIONS = {
    "math": "A math word problem that needs step-by-step arithmetic calculations.",
    "code": "Write a Python function or program that solves a programming task.",
    "science": "A school science question about physics, chemistry, biology or earth science.",
    "academic": "An exam question on an academic subject such as history, law, medicine, economics or philosophy.",
    "trivia": "A short factual trivia question asking for a name, a place, a date or a person.",
    "logic": "A logic or reasoning puzzle that needs careful step-by-step thinking.",
    "reading": "A question about a passage of text that must be read carefully.",
    "everyday": "A commonsense question about everyday life situations.",
}
TASK_TEMPERATURE = 0.05   # softmax sharpness for turning similarities into task-type shares


# ---------------------------------------------------------------- text -> numbers
def question_text(prompt):
    """Drop the last paragraph: our fixed answer-format instruction."""
    parts = prompt.rsplit("\n\n", 1)
    return parts[0] if len(parts) == 2 else prompt


def hand_features(text):
    """Five cheap signals a human would use to judge difficulty/type."""
    words = len(text.split())
    numbers = len(re.findall(r"\d+(?:\.\d+)?", text))
    has_options = 1.0 if re.search(r"(?m)^\s*[A-E][.)]\s", text) else 0.0
    has_code = 1.0 if re.search(r"\bassert\b|\bdef\b|\bpython\b|\bfunction\b", text, re.I) else 0.0
    qmarks = min(text.count("?"), 5)
    return [np.log1p(words), np.log1p(numbers), has_options, has_code, qmarks]


_model = None


def embed(texts):
    """Sentence embeddings, L2-normalised (cosine geometry)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # imported lazily: slow import
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _model.encode(texts, batch_size=64, show_progress_bar=len(texts) > 100,
                         normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


# ---------------------------------------------------------------- fit / apply
def fit_transform(E_train, H_train, n_pca=N_PCA):
    """Learn the PCA + scaling from TRAIN rows only. Returns the parameters."""
    mean = E_train.mean(axis=0)
    U, S, Vt = np.linalg.svd(E_train - mean, full_matrices=False)
    comps = Vt[:n_pca]                                   # (n_pca, 384)
    proj = (E_train - mean) @ comps.T
    pca_std = proj.std(axis=0) + 1e-8                    # so each component has unit variance
    explained = (S[:n_pca] ** 2).sum() / (S ** 2).sum()
    hand_mean, hand_std = H_train.mean(axis=0), H_train.std(axis=0) + 1e-8
    return dict(emb_mean=mean, pca_components=comps, pca_std=pca_std,
                hand_mean=hand_mean, hand_std=hand_std, explained=np.float32(explained))


def apply_transform(E, H, p):
    pcs = ((E - p["emb_mean"]) @ p["pca_components"].T) / p["pca_std"]
    hand = (H - p["hand_mean"]) / p["hand_std"]
    return np.hstack([np.ones((len(E), 1)), pcs, hand]).astype(np.float32)


def featurize_texts(texts, params=None):
    """For NEW queries (route.py): raw question text -> x, using the saved transform."""
    if params is None:
        params = dict(np.load(FEATURES_PATH, allow_pickle=False))
    E = embed([question_text(t) for t in texts])
    H = np.array([hand_features(question_text(t)) for t in texts], dtype=np.float32)
    return apply_transform(E, H, params)


def nearest_cluster(E, centroids):
    """Topic group of each embedding = index of the closest k-means centre."""
    d = ((E[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def cluster_texts(texts, k, params=None):
    """For NEW queries: raw text -> topic-group index (0..k-1) using the saved centres."""
    if params is None:
        params = dict(np.load(FEATURES_PATH, allow_pickle=False))
    E = embed([question_text(t) for t in texts])
    return nearest_cluster(E, params[f"centroids_k{k}"])


def task_probs(E, D):
    """Embeddings E (n x 384) vs task-description embeddings D -> soft task-type shares (n x 8)."""
    z = (E @ D.T) / TASK_TEMPERATURE
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return (z / z.sum(axis=1, keepdims=True)).astype(np.float32)


def load_features():
    """Used by simulator.py / linucb.py: returns dict id -> x, plus the arrays."""
    d = dict(np.load(FEATURES_PATH, allow_pickle=False))
    return {i: d["X"][k] for k, i in enumerate(d["ids"])}, d


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="recompute embeddings even if cached")
    args = ap.parse_args()

    queries = [json.loads(l) for l in open(config.QUERIES_PATH, encoding="utf-8")]
    ids = [q["id"] for q in queries]
    texts = [question_text(q["prompt"]) for q in queries]
    excluded = set(json.load(open(EXCLUDED_PATH))["excluded"]) if os.path.exists(EXCLUDED_PATH) else set()

    # 1) embeddings (cached: this is the only slow step, ~1 min on a laptop CPU)
    cached = os.path.exists(EMB_PATH) and os.path.exists(EMB_IDS_PATH) and not args.rebuild
    if cached and json.load(open(EMB_IDS_PATH)) == {"model": EMBED_MODEL, "ids": ids}:
        E = np.load(EMB_PATH)
        print(f"loaded cached embeddings {E.shape}")
    else:
        print(f"embedding {len(texts)} queries with {EMBED_MODEL} (first run downloads the model)...")
        E = embed(texts)
        np.save(EMB_PATH, E)
        json.dump({"model": EMBED_MODEL, "ids": ids}, open(EMB_IDS_PATH, "w"))
    H = np.array([hand_features(t) for t in texts], dtype=np.float32)

    # 2) fit PCA + scaling on TRAIN ONLY, apply to everything
    split = np.array([q["split"] for q in queries])
    source = np.array([q["source"] for q in queries])
    fit_rows = np.array([(s == "train") and (i not in excluded) for s, i in zip(split, ids)])
    p = fit_transform(E[fit_rows], H[fit_rows])
    X = apply_transform(E, H, p)
    names = np.array(["bias"] + [f"pc{k + 1}" for k in range(N_PCA)] + HAND_NAMES)

    # 3) topic groups: k-means on the raw embeddings, fitted on TRAIN ONLY.
    #    linucb.py can use "which group is this query in" as one-hot features.
    from sklearn.cluster import KMeans
    clusters = {}
    for k in CLUSTER_KS:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit(E[fit_rows])
        clusters[f"centroids_k{k}"] = km.cluster_centers_.astype(np.float32)
        clusters[f"cluster_k{k}"] = nearest_cluster(E, km.cluster_centers_)
    # 4) task-type shares (no fitting at all) + the raw embeddings (used by ood_router.py to
    #    measure how FAMILIAR a query looks compared with the training questions)
    task_emb = embed(list(TASK_DESCRIPTIONS.values()))
    T = task_probs(E, task_emb)
    np.savez(FEATURES_PATH, ids=np.array(ids), X=X, split=split, source=source,
             excluded=np.array([i in excluded for i in ids]), feature_names=names, **p, **clusters,
             task_probs=T, task_names=np.array(list(TASK_DESCRIPTIONS)), task_emb=task_emb, E=E)

    print(f"features: {X.shape[0]} queries x {X.shape[1]} numbers  -> {FEATURES_PATH}")
    print(f"PCA fitted on {fit_rows.sum()} train queries; {N_PCA} components keep "
          f"{float(p['explained']):.0%} of the embedding variance")
    print("hand features (train mean):", dict(zip(HAND_NAMES, np.round(H[fit_rows].mean(0), 2))))
    for k in CLUSTER_KS:
        lab = clusters[f"cluster_k{k}"]
        print(f"topic groups k={k}: train sizes {np.bincount(lab[fit_rows], minlength=k).tolist()}")
    print("task-type shares, mean per source:")
    for src in sorted(set(source)):
        top = sorted(zip(TASK_DESCRIPTIONS, T[source == src].mean(0)), key=lambda z: -z[1])[:2]
        print(f"  {src:14s} " + ", ".join(f"{n} {v:.2f}" for n, v in top))
    check_signal(queries, X, split, excluded)


def check_signal(queries, X, split, excluded):
    """Sanity check, NOT the router: can a plain classifier trained on the train split
    predict from x whether SMALL answers correctly? If yes, the features carry the
    information LinUCB needs."""
    from sklearn.linear_model import LogisticRegression
    log = {}
    for l in open(config.LOG_PATH, encoding="utf-8"):
        r = json.loads(l)
        if r["tier"] == "small":
            log[r["id"]] = r["quality"]
    missing = sum(q["id"] not in log for q in queries)
    if missing:
        print(f"\nsignal check: {missing} queries have no 'small' answer in the log yet -> skipped")
    y = np.array([log.get(q["id"], 0.0) for q in queries])
    keep = np.array([(q["id"] not in excluded) and (q["id"] in log) for q in queries])
    tr = (split == "train") & keep
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
    print("\nsignal check: predict 'small answers correctly' from x")
    for name in ("train", "id_test", "ood"):
        m = (split == name) & keep
        acc = (clf.predict(X[m]) == y[m]).mean()
        base = max(y[m].mean(), 1 - y[m].mean())
        print(f"  {name:8s} n={m.sum():4d}  classifier {acc:.2f}   always-guess-majority {base:.2f}")


if __name__ == "__main__":
    main()
