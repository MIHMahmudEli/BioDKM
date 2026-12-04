"""Regenerate coherence summaries, cluster-size distributions and topic tables.

Source: authoritative_v1/kaggle_outputs/{tfidf,biobert,pubmedbert,scibert,minilm}.
All keyword strings are copied verbatim from the saved topic_keywords artifacts.
Macro labels are keyword-derived and explicitly marked as such (not clinically validated).
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[3]))
AV = ROOT / "evidence_resolution/authoritative_v1/kaggle_outputs"
D = ROOT / "evidence_resolution/dependent_v1"
MET = D / "metrics"
TAGS = ["tfidf", "biobert", "pubmedbert", "scibert", "minilm"]

summary, sizes, keywords, macro, micro = [], [], [], [], []
for tag in TAGS:
    d = AV / tag
    M = pd.read_csv(d / f"metrics_{tag}.csv")
    S = pd.read_csv(d / f"cluster_sizes_{tag}.csv")
    K = pd.read_csv(d / f"topic_keywords_{tag}.csv")
    J = json.loads((d / f"summary_{tag}.json").read_text(encoding="utf-8"))
    conf = J["config"]
    for _, r in M.iterrows():
        summary.append({"representation": tag, "model_id": conf.get("model_id", "TF-IDF"),
                        "method": r["method"], "n_topics": r["n_topics"],
                        "core_docs": r["core_docs"], "noise_pct": r["noise_pct"],
                        "mean_npmi": r["mean_npmi"], "median_npmi": r["median_npmi"],
                        "silhouette": r["silhouette"], "davies_bouldin": r["davies_bouldin"],
                        "trustworthiness": r["trustworthiness"],
                        "mean_topic_size": r["median_cluster_size"]})
    S["representation"] = tag; sizes.append(S)
    K["representation"] = tag; keywords.append(K)
    for method in ["KMeans", "HDBSCAN"]:
        sub = K[K.method == method].copy()
        if method == "KMeans":
            for _, r in sub.iterrows():
                words = [w.strip() for w in str(r["top15_tfidf"]).split(",")]
                macro.append({"representation": tag, "cluster": r["cluster"], "n_docs": r["n_docs"],
                              "label_keyword_derived": " & ".join(w.title() for w in words[:3]),
                              "top15_exact_source_keywords": r["top15_tfidf"],
                              "npmi": r["npmi"],
                              "label_provenance": "derived from top-3 TF-IDF keywords; NOT clinically validated"})
        else:
            sub = sub.sort_values("npmi", ascending=False).head(10)
            for rank, (_, r) in enumerate(sub.iterrows(), 1):
                micro.append({"representation": tag, "rank_by_npmi": rank, "cluster": r["cluster"],
                              "n_docs": r["n_docs"], "label": r["topic_label"], "npmi": r["npmi"],
                              "top15_exact_source_keywords": r["top15_tfidf"]})

pd.DataFrame(summary).to_csv(MET / "topic_coherence_summary_dependent.csv", index=False)
pd.concat(sizes, ignore_index=True).to_csv(MET / "cluster_size_distributions_dependent.csv", index=False)
pd.concat(keywords, ignore_index=True).to_csv(MET / "exact_source_keywords_dependent.csv", index=False)
pd.DataFrame(macro).to_csv(MET / "macro_topic_interpretations_dependent.csv", index=False)
pd.DataFrame(micro).to_csv(MET / "micro_topic_rankings_dependent.csv", index=False)

print("TOPIC_TABLES_DONE")
print(pd.DataFrame(summary).to_string(index=False))
print("\nMacro rows", len(macro), "Micro rows", len(micro), "Keyword rows", len(keywords))
