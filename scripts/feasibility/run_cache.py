import workdir  # noqa: F401
import loaders as L, pickle, sys, glob, os, numpy as np
from multiprocessing import Pool
def job(a):
    kind,arg=a
    out=f"cache/{kind}_{arg if isinstance(arg,str) else '_'.join(arg)}.pkl"
    if os.path.exists(out): return out
    if kind=="pff": m=L.load_pff(arg)
    elif kind=="sc": m=L.load_skillcorner(arg)
    elif kind=="idsse": m=L.load_idsse(*arg)
    pickle.dump(m,open(out,"wb")); return out
if __name__=="__main__":
    jobs=[]
    for f in sorted(glob.glob(L.RAW+"/pff-world-cup-2022/Tracking Data/*.bz2")): jobs.append(("pff",os.path.basename(f).split(".")[0]))
    for d in sorted(os.listdir(L.RAW+"/skillcorner/data/matches")): jobs.append(("sc",d))
    for f in sorted(glob.glob(L.RAW+"/idsse/DFL_04_03_*.xml")):
        b=os.path.basename(f); com=b.split("_")[-2]; mat=b.split("_")[-1][:-4]; jobs.append(("idsse",(com,mat)))
    with Pool(10) as p:
        for r in p.imap_unordered(job,jobs): print(r,flush=True)
