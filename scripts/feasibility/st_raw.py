import workdir  # noqa: F401
import re, numpy as np, collections, pickle, sys, os, glob
RAW = str(Path(__file__).resolve().parents[2] / "data" / "raw" / "soccertrack-v2")
are=re.compile(r'(\w+)="([^"]*)"')
lre=re.compile(r'loc="\[([-\d.eE]+), ([-\d.eE]+)\]"')
def parse(mid):
    fr=[];ball=[];stat=[];per=[];nplay=[]
    with open(f"{RAW}/raw/{mid}/{mid}_tracker_box_data.xml") as f:
        n=0
        for ln in f:
            if ln.startswith("  <frame ") or ln.lstrip().startswith("<frame "):
                a=dict(are.findall(ln)); fr.append((int(a["matchTime"]),int(a["frameNumber"]))); per.append(a.get("eventPeriod","")); stat.append(a.get("ballStatus","")); n=0
            elif "<ball" in ln:
                m=lre.search(ln); ball.append((float(m.group(1)),float(m.group(2))) if m else (np.nan,np.nan))
            elif "<player" in ln: n+=1
            elif "</frame" in ln: nplay.append(n)
    return dict(mt=np.array([a for a,_ in fr]),fn=np.array([b for _,b in fr]),per=np.array(per),stat=np.array(stat),ball=np.array(ball),nplay=np.array(nplay))
def job(m):
    out=f"cache/stbox_{m}.pkl"
    if not os.path.exists(out): pickle.dump(parse(m),open(out,"wb"))
    return m
if __name__=="__main__":
    from multiprocessing import Pool
    ids=sorted(os.listdir(RAW+"/gsr"))
    with Pool(6) as p:
        for r in p.imap_unordered(job,ids): print(r,flush=True)
