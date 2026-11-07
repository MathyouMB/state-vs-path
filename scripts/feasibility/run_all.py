import workdir  # noqa: F401
import analyze as A, loaders as L, pickle, json, glob, os
from multiprocessing import Pool
def job(spec):
    kind,arg=spec
    if kind=="pkl": m=pickle.load(open(arg,"rb"))
    elif kind=="metrica_csv": m=L.load_metrica_csv(arg)
    elif kind=="metrica_g3": m=L.load_metrica_g3()
    elif kind=="st": m=L.load_st(arg)
    r=A.analyze(m)
    return r
if __name__=="__main__":
    jobs=[("metrica_csv",1),("metrica_csv",2),("metrica_g3",None)]
    jobs+=[("st",d) for d in sorted(os.listdir(L.RAW+"/soccertrack-v2/gsr"))]
    jobs+=[("pkl",f) for f in sorted(glob.glob("cache/idsse_*.pkl")+glob.glob("cache/sc_*.pkl")+glob.glob("cache/pff_*.pkl"))]
    res=[]
    with Pool(6) as p:
        for r in p.imap_unordered(job,jobs):
            res.append(r); print(r["id"],flush=True)
    json.dump(res,open("results_all.json","w"),default=str)
