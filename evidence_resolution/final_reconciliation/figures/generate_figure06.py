"""Reconstruct retrieval provenance, verify alignment, and draw eight individual heatmaps."""
from pathlib import Path
import hashlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, homogeneity_completeness_v_measure

from generate_figure04 import ROOT, AUTH, TAGS, cleaned_pmids, verified

EVIDENCE = ROOT / "evidence_resolution"
MET = EVIDENCE / "final_reconciliation/metrics"
REPRESENTATIONS = ["TF-IDF", "BioBERT", "PubMedBERT", "SciBERT", "Sentence-MiniLM"]
METHODS = ["KMeans", "HDBSCAN", "Hierarchical"]
METRICS = ["ARI", "NMI", "homogeneity", "completeness"]
SCOPES = ["full_corpus", "core_subset"]
KEY = ["representation", "method", "scope"]


def provenance():
    notebook = json.loads((ROOT / "notebooks/API.ipynb").read_text(encoding="utf-8"))
    output = "\n".join("".join(o.get("text", [])) for cell in notebook["cells"]
                       for o in cell.get("outputs", []))
    queries = re.findall(r"^Collecting for: (.+)$", output, re.M)
    assert len(queries) == len(set(queries)) == 8
    counts = [int(re.search(rf"^{re.escape(name)}\s+(\d+)$", output, re.M)[1]) for name in queries]
    raw = pd.read_csv(verified(AUTH / "kaggle_outputs/tfidf/pubmed_dataset.csv"))
    assert raw.PMID.is_unique and sum(counts) == len(raw) == 14065
    boundaries = np.cumsum(counts)[:-1] - 1
    assert (np.diff(raw.PMID)[boundaries] > 0).all()
    categories = pd.Series(np.repeat(queries, counts), index=raw.PMID)
    return categories.loc[cleaned_pmids()]


def evaluate():
    truth = provenance()
    reference = pd.read_csv(EVIDENCE / "dependent_v1/metrics/external_alignment_authoritative.csv").set_index(KEY)
    audit = json.loads((MET / "inconsistency_resolution.json").read_text())["alignment"]
    assert audit["scopes"] == SCOPES and audit["n_clusters_excludes_noise"]
    assert reference.index.is_unique and len(reference) == 30
    core_metrics = pd.read_csv(AUTH / "metrics/authoritative_core_metrics.csv")
    cells, checks = [], []
    for tag in TAGS:
        path = AUTH / f"kaggle_outputs/{tag}/assignments_{tag}.csv"
        frame = pd.read_csv(verified(path)).set_index("PMID")
        pd.testing.assert_index_equal(frame.index, truth.index)
        assert frame.notna().all().all()
        core = frame.HDBSCAN_Cluster.ne(-1)
        expected = core_metrics[(core_metrics.tag == tag) & (core_metrics.method == "HDBSCAN")].iloc[0]
        assert core.sum() == expected.core_docs and (~core).sum() == expected.noise_docs
        for scope, subset in zip(SCOPES, [frame, frame.loc[core]]):
            labels = truth.loc[subset.index]
            digest = hashlib.sha256(subset.index.to_numpy(dtype="<i8").tobytes()).hexdigest()
            for method in METHODS:
                pred = subset[f"{method}_Cluster"]
                if scope == "core_subset" or method != "HDBSCAN":
                    assert pred.ne(-1).all()
                h, c, v = homogeneity_completeness_v_measure(labels, pred)
                contingency = pd.crosstab(pred, labels)
                assigned = contingency.drop(index=-1, errors="ignore")
                scores = dict(ARI=adjusted_rand_score(labels, pred),
                              NMI=normalized_mutual_info_score(labels, pred, average_method="arithmetic"),
                              homogeneity=h, completeness=c, V_measure=v,
                              purity=assigned.max(axis=1).sum()/len(labels))
                saved = reference.loc[(tag,method,scope)]
                assert len(labels) == saved.n_docs and len(assigned) == saved.n_clusters
                for metric, value in scores.items():
                    assert np.isfinite(value) and round(value,4) == saved[metric]
                    if saved[metric] == 0:
                        assert np.signbit(value) == np.signbit(saved[metric])
                    row = dict(representation=tag,method=method,scope=scope,metric=metric,
                               n_docs=len(labels),value=value)
                    checks.append(dict(**row,stored=saved[metric],n_clusters=len(assigned),
                                       ordered_pmid_sha256=digest))
                    if metric in METRICS:
                        cells.append(row)
    cells = pd.DataFrame(cells)
    assert len(cells) == 120
    cells.to_csv(MET/"figure06_cells.csv",index=False)
    pd.DataFrame(checks).to_csv(MET/"figure06_validation.csv",index=False)
    return cells


def draw(cells, metric, scope):
    values = cells[(cells.metric == metric) & (cells.scope == scope)].pivot(
        index="representation", columns="method", values="value").loc[list(TAGS),METHODS].to_numpy()
    fig = plt.figure(figsize=(2.45,1.89))
    ax = fig.add_axes([.355,.22,.627,.68])
    norm = Normalize(-1 if metric=="ARI" else 0, 1)
    cmap = plt.get_cmap("RdBu" if metric=="ARI" else "Blues").with_extremes(bad="#eeeeee")
    mesh = ax.pcolormesh(np.arange(4), np.arange(6), np.ma.masked_invalid(values),
                         cmap=cmap, norm=norm, edgecolors="white", linewidth=.6)
    for i,j in np.ndindex(values.shape):
        value = values[i,j]
        text = f"{value:.5f}".replace("-","−") if np.isfinite(value) else "NA"
        ax.text(j+.5,i+.5,text,ha="center",va="center",fontsize=6.8,color="#171717")
    ax.set(xticks=[.5,1.5,2.5], xticklabels=["KMeans","HDBSCAN","Ward"],
           yticks=np.arange(5)+.5, yticklabels=REPRESENTATIONS, ylim=(5,0))
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=2,labelsize=6.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.add_axes([.38,.105,.576,.037])
    cb = fig.colorbar(mesh,cax=bar,orientation="horizontal",ticks=[-1,0,1] if metric=="ARI" else [0,.5,1])
    cb.solids.set_rasterized(False)
    cb.outline.set_linewidth(.4)
    bar.tick_params(length=1.8,pad=1,width=.45,labelsize=6.5)
    fig.savefig(ROOT/f"Paper/figures/fig06_{scope}_{metric.lower()}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
    data = evaluate()
    for scope in SCOPES:
        for metric in METRICS:
            draw(data,metric,scope)
