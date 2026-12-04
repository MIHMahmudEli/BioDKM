"""Validate the existing scalability runs and export six independent vector panels."""
import ast
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from generate_figure10 import AUTH, MET, ROOT, corpus, topic_scores, verified
from generate_figure14 import REPS, REPCOL, NAMES

BASE = MET.parent/"scalability_v2"
OUT = ROOT/"Paper/figures"
SIZES = [1000,2000,5000,10000,14064]
KEY = ["representation","N","repeat"]
MARK = dict(zip(REPS,["o","D","s","^","v"]))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate():
    records = MET/"scalability_v2_individual.csv"
    summary = MET/"scalability_v2_summary.csv"
    raw = pd.read_csv(records).set_index(KEY).sort_index()
    assert raw.index.is_unique
    template = BASE/"scalability_worker.py"
    scoring = MET.parent/"scripts/build_scalability_tables.py"
    inputs = [records,summary,template,scoring,BASE/"status.json",AUTH/"kaggle_outputs/biobert/pubmed_dataset.csv"]
    docs = corpus()
    subsets = {n:np.sort(np.random.RandomState(42).choice(len(docs),n,replace=False)) for n in SIZES}
    for small,large in zip(SIZES,SIZES[1:]):
        assert np.isin(subsets[small],subsets[large]).all()
    cv = CountVectorizer(min_df=5,max_df=.95,binary=True,stop_words="english")
    binary = cv.fit_transform(docs).tocsc()
    cache,checks,hardware = {},[],{}
    for rep in REPS:
        base = BASE/f"outputs/{rep}"
        log, = base.glob("*.log")
        deployed, = (BASE/"kernels").glob(f"kernel_{rep}_*/diagnostic_worker.py")
        metadata = base/"metadata.json"
        result = base/"result.csv"
        dataset = base/"pubmed_dataset.csv"
        inputs.extend([deployed,metadata,log,result,dataset])
        assert sha(dataset)=="6c8989ad8a962ee7135ad174e3186308ed903ed21115b23cb3b8e0dd60e9b627"
        code = deployed.read_text(encoding="utf8")
        config_line = re.search(r"^CFG = .*?$",code,re.M)
        cfg = ast.literal_eval(config_line[0].split(" = ")[-1])
        assert code.replace(config_line[0],"CFG = CFG_PLACEHOLDER").strip()==template.read_text(encoding="utf8").strip()
        meta = json.loads(metadata.read_text())
        assert all(meta[k]==cfg[k] for k in ["model_id","model_revision"])
        assert [meta[k] for k in ["seed","batch_size","omp_threads","mkl_threads","torch_threads","repeats"]]==[42,32,1,1,1,3]
        assert meta["sizes"]==SIZES and meta["cuda_available"] and meta["gpu_name"]=="Tesla T4"
        assert [meta[k] for k in ["python","torch","transformers","sklearn","umap","hdbscan","numpy"]]==[
            "3.13.16","2.11.0+cu130","5.20.2","1.6.1","0.5.12","0.8.44","2.1.3"]
        if rep!="tfidf":
            primary_meta = verified(AUTH/f"kaggle_outputs/{rep}/summary_{rep}.json")
            inputs.append(primary_meta)
            primary_config = json.loads(primary_meta.read_text())["config"]
            assert all(meta[k]==primary_config[k] for k in ["model_id","model_revision"])
        hardware[rep] = meta
        events = json.loads(log.read_text(encoding="utf8"))
        stdout = "".join(e["data"] for e in events if e["stream_name"]=="stdout")
        assert "SCALABILITY_V2_DONE" in stdout and json.JSONDecoder().raw_decode(stdout[stdout.index("{"):])[0]==meta
        log_rows = [json.loads(line) for line in stdout.splitlines() if line.startswith('{"representation"')]
        worker = pd.read_csv(result).set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(pd.DataFrame(log_rows).set_index(KEY).sort_index(),worker,check_dtype=False)
        pd.testing.assert_frame_equal(raw.loc[[rep],worker.columns].sort_index(),worker)
        primary_file = verified(AUTH/f"kaggle_outputs/{rep}/assignments_{rep}.csv")
        inputs.append(primary_file)
        primary = pd.read_csv(primary_file).set_index("PMID").HDBSCAN_Cluster
        for n in SIZES:
            idx = subsets[n]
            for repeat in [1,2,3]:
                r = raw.loc[rep,n,repeat]
                path = base/f"assign_{rep}_{n}_{repeat}.csv"
                inputs.append(path)
                a = pd.read_csv(path).set_index("PMID")
                pd.testing.assert_index_equal(a.index,docs.iloc[idx].index)
                assert a.index.is_unique and a.notna().all().all()
                keep = a.HDBSCAN!=-1
                assert (keep.sum(),a.HDBSCAN[keep].nunique(),round(100*keep.mean(),2))==(r.core_docs,r.n_topics,r.coverage_pct)
                digest = sha(path)
                if digest not in cache:
                    cache[digest] = (topic_scores(2,a.HDBSCAN,docs,binary,cv.vocabulary_).npmi.mean()
                                     if keep.any() else np.nan)
                score = cache[digest]
                np.testing.assert_allclose(round(score,4),r.mean_npmi,atol=1e-12,equal_nan=True)
                delta = r.feature_seconds+r.umap_seconds+r.hdbscan_seconds-r.total_seconds
                assert abs(delta)<=.01550001  # Independent roundings: .005 + .005 + .0005 + .005.
                assert n/(r.total_seconds+.005)-.050001<=r.throughput_docs_per_s<=n/(r.total_seconds-.005)+.050001
                checks.append(dict(representation=rep,N=n,repeat=repeat,assignment_sha256=digest,
                                   pmid_sha256=hashlib.sha256(a.index.to_numpy("<i8").tobytes()).hexdigest(),
                                   stage_minus_total_seconds=delta,npmi_recomputed=score,
                                   primary_hdbscan_labels_identical=np.array_equal(a.HDBSCAN,primary.loc[a.index]) if n==14064 else None))
    validation = pd.DataFrame(checks)
    assert len(validation)==len(raw)==75 and validation.groupby("N").pmid_sha256.nunique().eq(1).all()
    assert validation.query("N==14064").groupby("representation").assignment_sha256.nunique().eq(1).all()
    prefix = {"feature_seconds":"feat","umap_seconds":"umap","hdbscan_seconds":"hdb",
              "total_seconds":"total","throughput_docs_per_s":"throughput"}
    agg = {f"{short}_{stat}":(field,stat) for field,short in prefix.items() for stat in ["mean","std"]}
    grouped = raw.groupby(KEY[:2]).agg(**agg,gpu_mb_mean=("peak_gpu_mb","mean"),topics_mean=("n_topics","mean"),
                                      coverage_mean=("coverage_pct","mean"),npmi_mean=("mean_npmi","mean"))
    grouped.columns = grouped.columns.str.replace("_std","_sd")
    published = pd.read_csv(summary).set_index(KEY[:2]).sort_index()
    pd.testing.assert_frame_equal(grouped.round(3),published,atol=1e-12,rtol=0)
    grouped["npmi_recomputed"] = validation.groupby(KEY[:2]).npmi_recomputed.mean()
    grouped["gpu_scope"] = ["CPU only" if rep=="tfidf" else "CUDA allocated" for rep,n in grouped.index]
    assert raw.loc["tfidf"].peak_gpu_mb.eq(0).all()
    assert raw.groupby("representation").peak_gpu_mb.nunique().eq(1).all()
    assert raw.drop(index="tfidf",level=0).peak_gpu_mb.gt(0).all()
    validation.to_csv(MET/"figure18_validation.csv",index=False)
    grouped.to_csv(MET/"figure18_points.csv")
    raw.to_csv(MET/"figure18_runs.csv")
    (MET/"figure18_metadata.json").write_text(json.dumps(hardware,indent=2)+"\n")
    return raw,grouped,inputs


def draw(raw,grouped):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
    for letter,field,stem,ylabel in [("a","total_seconds","total","Pipeline latency (s)"),
                                     ("c","throughput_docs_per_s","throughput","Throughput (documents/s)")]:
        fig = plt.figure(figsize=(3.55,2.28))
        ax = fig.add_axes([.23,.23,.73,.73])
        for i,rep in enumerate(REPS):
            sub = grouped.loc[rep]
            x = np.arange(5)+(i-2)*.15
            color = REPCOL[rep]
            ax.errorbar(x,sub[stem+"_mean"],yerr=sub[stem+"_sd"],fmt=MARK[rep]+"-",ms=3.4,
                        lw=.65,color=color,capsize=1.5)
            for j,n in enumerate(SIZES):
                ax.scatter(x[j]+np.array([-.045,.025,.065]),raw.loc[(rep,n),field],s=5,
                           facecolors="white",edgecolors=color,linewidths=.5,zorder=3)
        ax.set(xticks=range(5),xticklabels=["1","2","5","10","14.064"],xlabel="Corpus size (thousand documents)",
               ylabel=ylabel,xlim=(-.42,4.42),ylim=(0,None))
        ax.tick_params(labelsize=7)
        fig.savefig(OUT/("fig18a_total_latency.pdf" if letter=="a" else "fig18c_throughput.pdf"))
        plt.close(fig)
    full = grouped.xs(14064,level="N").loc[REPS]
    for stage in [True,False]:
        fig = plt.figure(figsize=(3.55,2.28))
        ax = fig.add_axes([.23,.23,.73,.73])
        for i,(rep,r) in enumerate(full.iterrows()):
            if stage:
                for f,m in [("feat_mean","o"),("umap_mean","s"),("hdb_mean","D")]:
                    ax.plot(r[f],i,m,color=REPCOL[rep],ms=4)
            elif rep=="tfidf":
                ax.text(.02,i,"CPU only",transform=ax.get_yaxis_transform(),va="center",fontsize=7)
            else:
                ax.plot(r.gpu_mb_mean,i,MARK[rep],color=REPCOL[rep],ms=4)
                ax.annotate(f"{r.gpu_mb_mean:.1f}",(r.gpu_mb_mean,i),xytext=(-5,0),
                            textcoords="offset points",ha="right",va="center",fontsize=7)
        ax.set(yticks=range(5),yticklabels=NAMES,ylim=(4.6,-.6))
        if stage:
            ax.set(xscale="log",xlim=(.15,160),xlabel="Mean stage duration (s; log scale)")
            ax.minorticks_off()
        else:
            ax.set(xlim=(0,625),xlabel="Peak CUDA allocation (MiB)")
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="y",length=0)
        fig.savefig(OUT/("fig18b_stage_breakdown.pdf" if stage else "fig18d_gpu_memory.pdf"))
        plt.close(fig)
    for coherence in [True,False]:
        fig = plt.figure(figsize=(3.55,2.28))
        ax = fig.add_axes([.23,.23,.73,.73])
        for rep,r in full.iterrows():
            y = r.npmi_recomputed if coherence else r.coverage_mean
            ax.plot(r.total_mean,y,MARK[rep],color=REPCOL[rep],ms=4.2)
            if not coherence:
                # Separate the nearly coincident three-topic runs using label leaders.
                shift = {"tfidf":(6,4),"biobert":(-5,4),"minilm":(5,-7),"scibert":(-16,-9),"pubmedbert":(6,3)}[rep]
                ax.annotate(str(int(r.topics_mean)),(r.total_mean,y),xytext=shift,textcoords="offset points",
                            ha="right" if shift[0]<0 else "left",va="center",fontsize=7,
                            arrowprops=dict(arrowstyle="-",color=".45",lw=.5))
        ax.set(xlim=(20,131),xticks=[20,40,60,80,100,120],xlabel="Mean pipeline latency (s)",
               ylabel="Mean topic NPMI" if coherence else "Retained documents (%)",
               ylim=(.10,.144) if coherence else (58,104))
        ax.tick_params(labelsize=7)
        fig.savefig(OUT/("fig18e_coherence_efficiency.pdf" if coherence else "fig18f_coverage_efficiency.pdf"))
        plt.close(fig)


if __name__=="__main__":
    raw,grouped,inputs = evaluate()
    draw(raw,grouped)
    files = [*inputs,Path(__file__).resolve(),*MET.glob("figure18_*.csv"),MET/"figure18_metadata.json",
             *OUT.glob("fig18?_*.pdf")]
    (MET/"figure18_hashes.json").write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2)+"\n")
