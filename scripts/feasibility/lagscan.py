import workdir  # noqa: F401  (chdir to the feasibility work dir)
import pickle,glob,json,os,numpy as np
import loaders as L, analyze as A, extra as X
def job(spec):
    kind,arg=spec
    m=pickle.load(open(arg,"rb")) if kind=="pkl" else L.load_st(arg)
    for p in m["periods"]: A.dedupe(p)
    prov=m["provider"]; ev=m["events"]; ev=ev[ev.type.isin(X.ONBALL[prov])].copy(); ev["col"]=[A.actor_col(m,r) for r in ev.itertuples()]
    lags=np.arange(-6,6.001,0.2); med=[];w15=[]
    for lg in lags:
        ds=[]
        for p in m["periods"]:
            pid=list(p["pid"]); e=ev[ev.period==p["period"]]
            for r in e.itertuples():
                if r.col in pid:
                    f=int(np.searchsorted(p["t"],r.t0+lg))
                    if f<len(p["t"]) and not np.isnan(p["ball"][f,0]): ds.append(np.hypot(*(p["pl"][f,pid.index(r.col)]-p["ball"][f])))
        ds=np.array(ds); med.append(np.nanmedian(ds)); w15.append(np.nanmean(ds<1.5))
    k=int(np.argmax(w15)); k0=int(np.argmin(np.abs(lags)))
    return dict(id=m["id"],best_lag=float(lags[k]),w15_at_best=float(w15[k]),w15_at_0=float(w15[k0]),med_at_best=float(med[k]))
if __name__=="__main__":
    from multiprocessing import Pool
    jobs=[("pkl",f) for f in sorted(glob.glob("cache/idsse_*.pkl")+glob.glob("cache/sc_*.pkl"))]+[("st",d) for d in sorted(os.listdir(L.RAW+"/soccertrack-v2/gsr"))]
    with Pool(6) as p: r=p.map(job,jobs)
    import pandas as pd; d=pd.DataFrame(r); d["prov"]=d.id.str.split("_").str[0]
    print(d.round(2).to_string()); json.dump(r,open("results_lagscan.json","w"))
