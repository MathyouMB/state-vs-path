"""Stream-parse SoccerTrack-v2 GSR halves (pretty-printed COCO JSON) line by line; read-only."""
import workdir  # noqa: F401  (chdir to the feasibility work dir)
from pathlib import Path
import sys, os, glob, pickle, numpy as np, re
RAW = str(Path(__file__).resolve().parents[2] / "data" / "raw" / "soccertrack-v2")
def parse(path):
    rec=[]  # (frame, track, role, jersey, team, pid, x, y, xr, yr)
    img=trk=None; sup=None; role=jer=team=pid=None; which=None; x=None; xr=None
    nframes_img=0
    with open(path,"rb") as f:
        for ln in f:
            s=ln.strip()
            if s.startswith(b'"image_id"'):
                img=int(s.split(b'"')[3][-6:])
            elif s.startswith(b'"track_id"'):
                trk=int(s.split(b":")[1].strip(b" ,"))
            elif s.startswith(b'"supercategory"'):
                sup=s.split(b'"')[3]
            elif s.startswith(b'"role"'):
                role=s.split(b'"')[3].decode()
            elif s.startswith(b'"jersey"'):
                jer=s.split(b'"')[3].decode()
            elif s.startswith(b'"team"'):
                team=s.split(b'"')[3].decode()
            elif s.startswith(b'"player_id"'):
                try: pid=int(s.split(b":")[1].strip(b" ,"))
                except: pid=-1
            elif s.startswith(b'"bbox_pitch_raw"'):
                which="r"
            elif s.startswith(b'"bbox_pitch"'):
                which="p"
            elif s.startswith(b'"x_bottom_middle"'):
                v=float(s.split(b":")[1].strip(b" ,"))
                if which=="p": x=v
                else: xr=v
            elif s.startswith(b'"y_bottom_middle"'):
                v=float(s.split(b":")[1].strip(b" ,"))
                if which=="p": y=v
                elif sup==b"object":
                    rec.append((img,trk,role,jer,team,pid,x,y,xr,v)); 
            elif s.startswith(b'"id"') and b'"annotations"' in s: pass
    return rec
def job(a):
    m,half=a
    out=f"cache/st_{m}_{half}.pkl"
    if os.path.exists(out): return out
    rec=parse(f"{RAW}/gsr/{m}/{m}_{half}.json")
    pickle.dump(rec,open(out,"wb")); return out
if __name__=="__main__":
    from multiprocessing import Pool
    jobs=[(os.path.basename(d),h) for d in sorted(glob.glob(RAW+"/gsr/*")) for h in ("1st","2nd")]
    if len(sys.argv)>1: jobs=jobs[:int(sys.argv[1])]
    with Pool(6) as p:
        for r in p.imap_unordered(job,jobs): print(r,flush=True)
