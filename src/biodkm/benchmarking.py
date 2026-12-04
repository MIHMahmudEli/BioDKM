"""Aggregate recorded executions; never extrapolate or invoke benchmark workloads."""

def summarize_runs(seconds,document_counts):
    import numpy as np
    t=np.asarray(seconds,dtype=float);n=np.asarray(document_counts,dtype=float)
    if t.shape!=n.shape or len(t)<2 or np.any(t<=0) or np.any(n<=0):raise ValueError('At least two positive aligned runs required')
    return {'latency_mean_seconds':float(t.mean()),'latency_sample_sd_seconds':float(t.std(ddof=1)),
            'throughput_mean_docs_per_second':float((n/t).mean())}

def cuda_allocated_mib(allocated_bytes):
    return allocated_bytes/(1024**2)
