"""Extractive baselines: TF-IDF sentence scoring and TextRank."""
import re
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", str(text))
    return [p.strip() for p in parts if len(p.split()) >= 3]

def tfidf_summary(text, k=3):
    sents = split_sentences(text)
    if len(sents) <= k:
        return " ".join(sents)
    X = TfidfVectorizer(stop_words="english").fit_transform(sents)
    scores = np.asarray(X.sum(axis=1)).ravel()
    idx = sorted(np.argsort(scores)[-k:])
    return " ".join(sents[i] for i in idx)

def textrank_summary(text, k=3):
    sents = split_sentences(text)
    if len(sents) <= k:
        return " ".join(sents)
    X = TfidfVectorizer(stop_words="english").fit_transform(sents)
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0)
    pr = nx.pagerank(nx.from_numpy_array(sim), max_iter=200)
    idx = sorted(sorted(pr, key=pr.get, reverse=True)[:k])
    return " ".join(sents[i] for i in idx)
