import workdir  # noqa: F401
import pickle,glob,json,numpy as np,analyze as A
def job(f):
    m=pickle.load(open(f,"rb"))
    if m["provider"]=="pff":
        gid=m["id"].split("_")[1]
    for p in m["periods"]: A.dedupe(p)
    res={}
    tot={15:[0,0],25:[0,0]}; allp=[0,0]; cnt15=[]; cnt15obs=[]
    for p in m["periods"]:
        alive=A.alive_mask(m,p) if m["provider"]!="pff" else np.ones(len(p["t"]),bool)
        B=p["ball"]; PL=p["pl"]; Q=p["plq"]
        ok=alive&~np.isnan(B[:,0]); 
        if m["provider"]=="pff": ok&= (p["ballq"]>0)
        d=np.hypot(PL[:,:,0]-B[:,0:1],PL[:,:,1]-B[:,1:2])
        for r in (15,25):
            near=(d<r)&ok[:,None]
            tot[r][0]+=int((near&(Q==2)).sum()); tot[r][1]+=int(near.sum())
        near15=(d<15)&ok[:,None]
        cnt15.append(near15.sum(1)[ok]); cnt15obs.append((near15&(Q==2)).sum(1)[ok])
        allp[0]+=int(((Q==2)&ok[:,None]&~np.isnan(d)).sum()); allp[1]+=int((ok[:,None]&~np.isnan(d)).sum())
    c1=np.concatenate(cnt15); c2=np.concatenate(cnt15obs)
    return dict(id=m["id"],provider=m["provider"],obs_frac_within15=tot[15][0]/max(tot[15][1],1),obs_frac_within25=tot[25][0]/max(tot[25][1],1),obs_frac_all=allp[0]/max(allp[1],1),
        mean_n_within15=float(c1.mean()),mean_obs_within15=float(c2.mean()),frac_frames_ge6obs_within15=float((c2>=6).mean()))
if __name__=="__main__":
    from multiprocessing import Pool
    fs=sorted(glob.glob("cache/sc_*.pkl")+glob.glob("cache/pff_*.pkl"))
    with Pool(4) as p: r=p.map(job,fs)
    json.dump(r,open("results_nearball.json","w"))
    import pandas as pd; d=pd.DataFrame(r); print(d.groupby("provider").mean(numeric_only=True).round(3).T)
