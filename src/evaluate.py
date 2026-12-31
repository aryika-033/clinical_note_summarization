"""Evaluation: reference-based (ROUGE, BERTScore) and reference-free checks."""
import re
import numpy as np
from rouge_score import rouge_scorer

def rouge(preds, refs):
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = [sc.score(r, p) for p, r in zip(preds, refs)]
    return {k: float(np.mean([r[k].fmeasure for r in rows]))
            for k in ["rouge1", "rouge2", "rougeL"]}

def bertscore(preds, refs, model_type="distilbert-base-uncased"):
    from bert_score import score
    _, _, f1 = score(preds, refs, lang="en", model_type=model_type)
    return {"bertscore_f1": float(f1.mean())}

# ---- reference-free / clinical-safety proxies --------------------------
def compression_ratio(preds, sources):
    return {"compression": float(np.mean(
        [len(p.split()) / max(1, len(s.split())) for p, s in zip(preds, sources)]))}

def novel_ngram_rate(preds, sources, n=2):
    """Fraction of summary n-grams not in the source (abstractiveness)."""
    def grams(t):
        w = re.findall(r"\w+", t.lower()); return {tuple(w[i:i+n]) for i in range(len(w)-n+1)}
    vals = []
    for p, s in zip(preds, sources):
        gp, gs = grams(p), grams(s)
        vals.append(len(gp - gs) / max(1, len(gp)))
    return {f"novel_{n}gram": float(np.mean(vals))}

def number_consistency(preds, sources):
    """Hallucination proxy: share of numbers in the summary that appear in the
    source (doses, vitals, ages). Low = possible fabricated values."""
    vals = []
    for p, s in zip(preds, sources):
        nums = re.findall(r"\d+(?:\.\d+)?", p)
        if nums:
            src = set(re.findall(r"\d+(?:\.\d+)?", s))
            vals.append(sum(n in src for n in nums) / len(nums))
    return {"number_consistency": float(np.mean(vals)) if vals else float("nan")}

def evaluate_all(preds, refs, sources, use_bertscore=True):
    out = {}
    if refs is not None and all(r is not None for r in refs):
        out.update(rouge(preds, refs))
        if use_bertscore:
            out.update(bertscore(preds, refs))
    out.update(compression_ratio(preds, sources))
    out.update(novel_ngram_rate(preds, sources))
    out.update(number_consistency(preds, sources))
    return out
