"""Reconcile saved sensitivity partitions on CPU and export independent vector panels."""
import ast
import hashlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from generate_figure10 import AUTH, MET, ROOT, corpus, topic_scores, verified

RERUN = ROOT / "evidence_resolution/reruns"
CPU = RERUN / "biobert_diagnostics"
OUT = ROOT / "Paper/figures"
FIELDS = {"topics": ("Topics", (-5, 132)), "coverage": ("Documents retained (%)", (-3, 103)),
          "silhouette": ("Silhouette score", (-.09, .63)), "db": ("Davies–Bouldin index", (.24, 1)),
          "npmi": ("Mean NPMI", (.025, .2)), "weighted": ("Document-weighted NPMI", (.025, .2))}
STYLE = {"Pinned": ("#0072B2", "o"), "v2": ("#D55E00", "D"), "CPU": ("#009E73", "^")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate():
    docs = corpus()
    cv = CountVectorizer(min_df=5, max_df=.95, binary=True, stop_words="english")
    binary = cv.fit_transform(docs).tocsc()
    uniform = pd.read_csv(MET / "ablation_uniform_npmi.csv").set_index("configuration")
    trunc = pd.read_csv(AUTH / "metrics/authoritative_tokenizer_truncation.csv").set_index("tag")
    rows, checks, rates, scores = [], [], [], []
    for tag, r in trunc.iterrows():
        base = AUTH / f"kaggle_outputs/{tag}"
        meta = json.loads(verified(base / f"summary_{tag}.json").read_text())
        assert r.pct_exceeding == meta["truncation"]["pct_exceeding"] and r.window == 128
        rates.append(dict(tag=tag, window=128, rate=r.pct_exceeding, family="Pinned",
                          n=meta["dataset"]["clean_docs"], revision=meta["config"]["model_revision"]))
    for tag in ["biobert", "biobert_delete", *uniform.index[uniform.family != "umap_dimension"]]:
        primary = tag in trunc.index
        if primary:
            base = AUTH / f"kaggle_outputs/{tag}"
            summary = json.loads(verified(base / f"summary_{tag}.json").read_text())
            cfg, env = summary["config"], summary["environment"]
            result = pd.read_csv(verified(base / f"metrics_{tag}.csv")).set_index("method").loc["HDBSCAN"]
            labels = pd.read_csv(verified(base / f"assignments_{tag}.csv")).set_index("PMID").HDBSCAN_Cluster
            embedding = verified(base / f"features_{tag}.npy")
            projection = verified(base / f"umap_{tag}.csv")
            revision = cfg["model_revision"]
            assert cfg["model_id"] == "dmis-lab/biobert-v1.1" and cfg["max_length"] == 128
            pattern = "kernel_biobert_nih*" if tag == "biobert" else "kernel_biobert_delete_*"
            worker, = (AUTH/"kaggle_kernels").glob(pattern + "/diagnostic_worker.py")
            source = worker.read_text(encoding="utf8")
            assert all(x in source for x in ['revision=CFG["model_revision"]', "SEED = 42",
                                               "min_cluster_size=30, min_samples=5", "n_neighbors=15, min_dist=0.1"])
            cfg = dict(cfg, umap_seed=42, mcs=30, min_samples=5)
            archived = pd.read_csv(verified(base/f"topic_keywords_{tag}.csv")).query("method == 'HDBSCAN'")
            assert round(archived.npmi.mean(), 4) == result.mean_npmi
            archived_weighted = np.average(archived.npmi, weights=archived.n_docs)
            family = "Pinned"
            label = "Space · 128" if tag == "biobert" else "Delete · 128"
        else:
            base = RERUN / f"kaggle_outputs_v2/{tag}"
            meta = json.loads((base/"result.json").read_text())
            cfg, env = meta["config"], meta
            worker, = (RERUN/"kaggle_grid_v2").glob(f"worker_v2_{tag}_*/*.py")
            source = worker.read_text(encoding="utf8")
            assert cfg == ast.literal_eval(re.search(r"^cfg = (.+)$", source, re.M)[1])
            assert all(x in source for x in ["AutoTokenizer.from_pretrained(MODEL_ID)",
                                              "AutoModel.from_pretrained(MODEL_ID)", "random_state=SEED",
                                              'MODEL_ID = "dmis-lab/biobert-v1.1"'])
            result = pd.read_csv(base/"result.csv").iloc[0]
            for field in ["core_docs", "n_topics", "silhouette", "davies_bouldin", "mean_npmi"]:
                np.testing.assert_allclose(result[field], meta[field], atol=1e-8)
            projection, embedding = base/"projection.csv", base/"embeddings.npy"
            labels = pd.read_csv(base/"assignments.csv").set_index("PMID").Cluster
            revision, family = "unpinned", "v2"
            archived_weighted = np.nan
            label = (f"Space · {cfg['max_length']}" if tag.startswith("cleaned") else
                     re.sub(r"(\D+)(\d+)", r"\1 = \2", tag))
            if tag.startswith("cleaned"):
                rates.append(dict(tag=tag, window=cfg["max_length"], rate=meta["truncation"]["pct_exceeding_window"],
                                  family=family, n=meta["truncation"]["n_docs"], revision=revision))
        pd.testing.assert_index_equal(docs.index, labels.index)
        xy = pd.read_csv(projection).to_numpy()
        keep = labels.ne(-1)
        assert xy.shape == (len(docs), 2) and np.load(embedding, mmap_mode="r").shape == (len(docs), 768)
        sil = silhouette_score(xy[keep], labels[keep])
        db = davies_bouldin_score(xy[keep], labels[keep])
        np.testing.assert_allclose([sil, db], [result.silhouette, result.davies_bouldin], atol=.000051)
        topics = topic_scores(2, labels, docs, binary, cv.vocabulary_).drop(columns="dimension")
        mean, weighted = topics.npmi.mean(), np.average(topics.npmi, weights=topics.n_docs)
        n, k = int(keep.sum()), len(topics)
        assert (n, k) == (result.core_docs, result.n_topics) and topics.n_docs.sum() == n
        scores.append(topics.assign(tag=tag))
        if not primary:
            ref = uniform.loc[tag]
            assert (k, n, round(mean, 4), round(weighted, 4)) == (
                ref.n_topics, ref.core_docs, ref.unweighted_npmi, ref.document_weighted_npmi)
        rows.append(dict(tag=tag, label=label, family=family, topics=k, core=n, total=len(docs),
                         coverage=100*n/len(docs), silhouette=sil, db=db, npmi=mean, weighted=weighted))
        checks.append(dict(tag=tag, source=str(base.relative_to(ROOT)), embedding_sha256=digest(embedding),
                           projection_sha256=digest(projection), worker=str(worker.relative_to(ROOT)),
                           worker_sha256=digest(worker), configuration=json.dumps(cfg), revision=revision,
                           torch=env["torch"], transformers=env["transformers"], sklearn=env["sklearn"],
                           umap=env["umap"], hdbscan=env["hdbscan"], gpu=env["gpu_name"],
                           saved_silhouette=result.silhouette, saved_db=result.davies_bouldin,
                           saved_npmi=result.mean_npmi, saved_weighted=archived_weighted,
                           saved_trust=result.trustworthiness))
    for tag in ["cleaned_128", "cleaned_256", "raw_128", "cleaned_512"]:
        t = pd.read_csv(CPU/f"metrics/truncation_{tag}.csv").iloc[0]
        assert round(100*t.n_exceeding_window/t.n_docs, 2) == t.pct_exceeding_window
        rates.append(dict(tag=tag, window=t.window, rate=t.pct_exceeding_window, family="CPU",
                          n=t.n_docs, revision="unpinned"))
        if tag == "cleaned_512":  # Token lengths only; no saved partition.
            continue
        r = pd.read_csv(CPU/f"metrics/text_window_{tag}.csv").iloc[0]
        embed = CPU/f"embeddings/embeddings_{tag}.npy"
        assert np.load(embed, mmap_mode="r").shape == (t.n_docs, 768)
        assert r.pct_truncated == t.pct_exceeding_window
        assert round(100*(1-r.core_docs/t.n_docs), 2) == r.noise_pct
        rows.append(dict(tag=tag, label=tag.replace("cleaned_", "Space · ").replace("raw_", "Raw · "),
                         family="CPU", topics=r.n_topics, core=r.core_docs, total=t.n_docs,
                         coverage=100*r.core_docs/t.n_docs, silhouette=r.silhouette,
                         db=r.davies_bouldin, npmi=r.mean_npmi, weighted=np.nan))
        checks.append(dict(tag=tag, source=str((CPU/f"metrics/text_window_{tag}.csv").relative_to(ROOT)),
                           embedding_sha256=digest(embed), revision="unpinned", torch="2.15.0+cpu",
                           sklearn="1.9.1", transformers="5.22.1", configuration=f"{tag};seed42;mcs30;ms5",
                           worker=str((CPU/"scripts/diagnose_text_window.py").relative_to(ROOT)),
                           saved_npmi=r.mean_npmi))
    data, rates = pd.DataFrame(rows), pd.DataFrame(rates)
    data.to_csv(MET/"figure12_points.csv", index=False)
    rates.to_csv(MET/"figure12_truncation.csv", index=False)
    validation = pd.DataFrame(checks).set_index("tag")
    grid = validation[validation.index.str.match(r"mcs|ms\d|seed")]
    assert grid.embedding_sha256.eq(validation.loc["biobert", "embedding_sha256"]).all()
    assert grid.loc[grid.index.str.match(r"mcs|ms\d"), "projection_sha256"].nunique() == 1
    validation.to_csv(MET/"figure12_validation.csv")
    pd.concat(scores).to_csv(MET/"figure12_topic_scores.csv", index=False)
    return data, rates


def panel(labels, positions, xlabel, limits):
    fig = plt.figure(figsize=(3.55, 2.1))
    ax = fig.add_axes([.34, .23, .63, .74])
    ax.set(yticks=positions, yticklabels=labels, ylim=(positions[-1]+.7, -.7),
           xlabel=xlabel, xlim=limits)
    ax.tick_params(labelsize=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=".89", lw=.5)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, stem):
    fig.savefig(OUT/f"fig12_{stem}.pdf")
    plt.close(fig)


def draw(data, rates, coherence_only=False):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "pdf.fonttype":42, "axes.linewidth":.65})
    hyper = data.tag.str.match(r"mcs|ms\d|seed")
    for prefix, frame in [("text", data[~hyper]), ("sweep", data[hyper])]:
        ys = [0,1,2.7,3.7,5.4,6.4,7.4] if prefix=="text" else [0,1,2,3,4,5.7,6.7,8.4,9.4]
        labels = [f"{r.family} {r.label}" if prefix=="text" else r.label for r in frame.itertuples()]
        for field, (xlabel, limits) in FIELDS.items():
            if coherence_only and (prefix, field)!=("text", "npmi"):
                continue
            if prefix=="text" and field=="weighted":
                continue
            fig, ax = panel(labels, ys, xlabel, limits)
            if field in ("npmi", "weighted"):
                ax.set_xticks([.04, .08, .12, .16, .20])
                ax.set_xlim(.025, .208)
            for y, r in zip(ys, frame.itertuples()):
                color, marker = STYLE[r.family]
                if prefix=="text" and field=="npmi":
                    if r.family=="CPU":
                        continue  # No PMID-verified topic scores for the historical CPU diagnostics.
                    ax.plot(r.npmi, y, "o", color="#0072B2", ms=5, mfc="white")
                    if np.isfinite(r.weighted):
                        ax.plot(r.weighted, y, "D", color="#D55E00", ms=3.3)
                else:
                    ax.plot(getattr(r, field), y, marker, color=color, ms=4.6)
            save(fig, f"{prefix}_{field}")
    if coherence_only:
        return
    labels = {"biobert":"BioBERT", "biobert_delete":"BioBERT · delete", "scibert":"SciBERT",
              "minilm":"MiniLM", "pubmedbert":"PubMedBERT"}
    # CPU cleaned rates duplicate the corresponding GPU measurements exactly.
    for tag, other in [("cleaned_128","biobert"), ("cleaned_256","cleaned256"), ("cleaned_512","cleaned512")]:
        assert rates.set_index("tag").loc[tag,"rate"] == rates.set_index("tag").loc[other,"rate"]
    rates = rates[~rates.tag.str.startswith("cleaned_")]
    names = [f"{labels.get(r.tag, 'BioBERT · raw' if r.tag=='raw_128' else 'BioBERT')} {r.window}" for r in rates.itertuples()]
    ys = [0,1,2,3,4,5.7,6.7,8.4]
    fig, ax = panel(names, ys, "Documents exceeding window (%)", (-3,103))
    for y, r in zip(ys, rates.itertuples()):
        color, marker = STYLE[r.family]
        ax.plot(r.rate, y, marker, color=color, ms=4.6)
    save(fig, "text_truncation")


if __name__=="__main__":
    with config_context(working_memory=96), threadpool_limits(limits=1):
        draw(*evaluate())
