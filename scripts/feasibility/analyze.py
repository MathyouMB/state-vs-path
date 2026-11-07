"""Per-match feasibility metrics. Reads caches built by loaders.py; read-only wrt data/raw."""
import workdir  # noqa: F401  (chdir to the feasibility work dir)
from pathlib import Path
import pickle, json, sys, os, glob, collections
import numpy as np
import pandas as pd
import loaders as L

OBS_S, FUT_S, STRIDE_S = 5.0, 5.0, 1.0


def cumsum0(a):
    return np.concatenate([[0], np.cumsum(a)])


def win_mean(cs, i0, i1):
    return (cs[i1] - cs[i0]) / np.maximum(i1 - i0, 1)


def alive_mask(m, p):
    prov = m["provider"]
    T = len(p["t"])
    if prov == "idsse":
        return p["ball_status"] == 1
    if prov == "st":
        return p["ball_status_code"] != 0
    if prov == "metrica":
        return ~np.isnan(p["ball"][:, 0])
    if prov == "skillcorner":
        return p["poss_grp"] != ""
    if prov == "pff":
        return p.get("alive", np.ones(T, bool))
    return np.ones(T, bool)


def pff_alive(m, p, outs):
    """approx in-play from OUT events (video-time) -> restart by next possession event"""
    T = len(p["t"])
    alive = np.ones(T, bool)
    ev = m["events"]
    ev = ev[ev.period == p["period"]].sort_values("t0")
    ts = ev.t0.values
    for o in outs.get(p["period"], []):
        nxt = ts[ts > o]
        end = nxt[0] if len(nxt) else p["t"][-1]
        alive[(p["t"] >= o) & (p["t"] < end)] = False
    return alive


def pff_outs(gid):
    d = f"{L.RAW}/pff-world-cup-2022"
    path = f"{d}/Event Data/{gid}.json"
    if not os.path.exists(path):
        path = f"{d}/Event Data/March 14, 2025/{gid}.json"
    ev = json.load(open(path))
    res = collections.defaultdict(list)
    return ev, res


def frame_state(p, alive):
    pl = p["pl"]
    valid = ~np.isnan(pl[:, :, 0])
    team = p["team"]
    n_all = valid.sum(1)
    n_h = valid[:, team == 0].sum(1)
    n_a = valid[:, team == 1].sum(1)
    obs = (p["plq"] == 2).sum(1)
    ball_ok = ~np.isnan(p["ball"][:, 0])
    return dict(n_all=n_all, n_h=n_h, n_a=n_a, obs=obs, ball_ok=ball_ok)


def dist_actor_ball(p, ev_t, ev_pid, lags):
    pid = list(p["pid"])
    pl, b, t = p["pl"], p["ball"], p["t"]
    rate = p["rate"]
    res = {lag: [] for lag in lags}
    for tt, pi in zip(ev_t, ev_pid):
        if pi not in pid:
            continue
        j = pid.index(pi)
        for lag in lags:
            f = int(np.searchsorted(t, tt + lag))
            if 0 <= f < len(t):
                d = pl[f, j] - b[f]
                res[lag].append(np.hypot(*d))
    return {lag: np.array(v) for lag, v in res.items()}


def actor_col(m, r):
    prov = m["provider"]
    if prov == "metrica":
        pid = r.pid
        if pid.startswith("Player"):
            return f"{'H' if r.team == 0 else 'A'}_{pid}"
        return pid
    if prov == "pff":
        ro = m["roster"].get(str(r.pid))
        if not ro:
            return ""
        shirt, tid = ro
        return f"{0 if int(tid) == int(m['meta']['homeTeam']['id']) else 1}_{shirt}"
    return str(r.pid)


def dedupe(p):
    """drop frames whose timestamp does not advance (provider duplicated/frozen frames); returns stats"""
    t = p["t"]
    dt = np.diff(t)
    keep = np.concatenate([[True], dt > 0])
    dup = int((~keep).sum())
    # longest run of consecutive duplicates
    run = best = 0
    for k in ~keep:
        run = run + 1 if k else 0
        best = max(best, run)
    T = len(t)
    if dup:
        for k, v in list(p.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == T and k not in ("team", "pid"):
                p[k] = v[keep]
    p["dup_frames"] = dup
    p["dup_max_run"] = best
    return p


def analyze(m):
    prov = m["provider"]
    for p in m["periods"]:
        dedupe(p)
    out = dict(id=m["id"], provider=prov)
    periods = m["periods"]
    if prov == "pff":
        gid = m["id"].split("_")[1]
        evraw, _ = pff_outs(gid)
        outs = collections.defaultdict(list)
        # OUT game events: video time -> period time
        for e in evraw:
            ge = e["gameEvents"]
            if ge["gameEventType"] == "OUT":
                pp = [p for p in periods if p["period"] == ge["period"]]
                if pp:
                    outs[ge["period"]].append(float(np.interp(e["startTime"], pp[0]["vt"], pp[0]["t"])))
        for p in periods:
            p["alive"] = pff_alive(m, p, outs)
    tot = collections.Counter()
    per = []
    win_rows = []
    kin = []
    for p in periods:
        T = len(p["t"]); rate = p["rate"]
        alive = alive_mask(m, p)
        fs = frame_state(p, alive)
        dt = np.diff(p["t"])
        nom = 1.0 / rate
        d = dict(period=p["period"], T=T, dup_frames=p["dup_frames"], dup_max_run=p["dup_max_run"], dur_s=float(p["t"][-1] - p["t"][0]), rate_nominal=rate,
                 rate_measured=float(1 / np.median(dt)), dt_irreg=float((np.abs(dt - nom) > 0.5 * nom).mean()),
                 max_gap_s=float(dt.max()),
                 ball_present=float(fs["ball_ok"].mean()), ball_observed=float((p["ballq"] == 2).mean()),
                 alive=float(alive.mean()),
                 ball_present_alive=float(fs["ball_ok"][alive].mean()) if alive.any() else np.nan,
                 ball_observed_alive=float((p["ballq"][alive] == 2).mean()) if alive.any() else np.nan,
                 pl_mean=float(fs["n_all"].mean()), pl_mean_alive=float(fs["n_all"][alive].mean()) if alive.any() else np.nan,
                 f22=float((fs["n_all"] >= 22).mean()), f20=float((fs["n_all"] >= 20).mean()),
                 f_both=float(((fs["n_h"] >= 9) & (fs["n_a"] >= 9)).mean()),
                 obs_mean=float(fs["obs"].mean()), obs18=float((fs["obs"] >= 18).mean()), obs_ge11=float((fs["obs"] >= 11).mean()))
        # per-player observed share over present
        # kinematics: 1 s centred displacement speed
        h = int(round(0.5 * rate))
        pl = p["pl"]
        if T > 4 * h:
            v = np.hypot(*(pl[2 * h:] - pl[:-2 * h]).transpose(2, 0, 1)) / (2 * h / rate)
            vv = v[~np.isnan(v)]
            d["speed1s_p999"] = float(np.percentile(vv, 99.9)); d["speed1s_gt12"] = float((vv > 12).mean())
            # unique-position change fraction
            dx = np.abs(np.diff(pl[:, :, 0], axis=0)) + np.abs(np.diff(pl[:, :, 1], axis=0))
            both = ~np.isnan(dx)
            d["pos_change_frac"] = float((dx[both] > 0).mean())
            bd = np.abs(np.diff(p["ball"][:, 0]))
            d["ball_change_frac"] = float((bd[~np.isnan(bd)] > 0).mean())
        # direction check: deepest player mean x per team
        dirs = {}
        for tm in (0, 1):
            cols = np.where(p["team"] == tm)[0]
            mx = np.nanmean(np.where(alive[:, None], pl[:, cols, 0], np.nan), 0)
            mx = np.where(np.isnan(mx), 0, mx)
            j = np.argmax(np.abs(mx)); dirs[tm] = float(np.sign(mx[j]))  # sign of the end the team defends
        d["defend_sign_home"] = dirs[0]; d["defend_sign_away"] = dirs[1]; d["declared_home_dir"] = p.get("home_dir", 0)
        # windows
        W = int(round(OBS_S * rate)); H = int(round(FUT_S * rate)); S = int(round(STRIDE_S * rate))
        frame_ok = fs["ball_ok"] & (fs["n_all"] >= 20) & (fs["n_h"] >= 9) & (fs["n_a"] >= 9)
        frame_strict = frame_ok & (fs["obs"] >= 18)
        c_ok, c_st, c_al, c_b = cumsum0(frame_ok), cumsum0(frame_strict), cumsum0(alive), cumsum0(fs["ball_ok"])
        anchors = np.arange(W, T - H, S)
        a0 = anchors - W
        ok_obs = win_mean(c_ok, a0, anchors) >= 0.95
        st_obs = win_mean(c_st, a0, anchors) >= 0.95
        al_obs = win_mean(c_al, a0, anchors) >= 0.95
        fut_ball = win_mean(c_b, anchors, anchors + H) >= 0.9
        fut_alive = win_mean(c_al, anchors, anchors + H) >= 0.8
        base = ok_obs & al_obs
        full = base & fut_ball & fut_alive
        strict = st_obs & al_obs & fut_ball & fut_alive
        # greedy non-overlap (obs windows disjoint)
        def greedy(mask, gap):
            idx = np.flatnonzero(mask); n = 0; last = -10 ** 9
            for i in idx:
                if i - last >= gap:
                    n += 1; last = i
            return n
        d.update(n_anchors=int(len(anchors)), n_obs_ok=int(ok_obs.sum()), n_obs_ok_alive=int(base.sum()),
                 n_with_future=int(full.sum()), n_strict=int(strict.sum()),
                 n_disjoint_full=greedy(full, int(OBS_S + FUT_S)), n_disjoint_strict=greedy(strict, int(OBS_S + FUT_S)))
        per.append(d)
        p["_frame_ok"] = frame_ok; p["_alive"] = alive; p["_cs_ok"] = c_ok; p["_cs_al"] = c_al; p["_cs_b"] = c_b; p["_cs_st"] = c_st
    out["periods"] = per
    # events: sync + usable event windows
    ev = m["events"]
    out["n_events"] = int(len(ev)) if ev is not None else 0
    if ev is not None and len(ev):
        ev = ev.copy()
        ev["col"] = [actor_col(m, r) for r in ev.itertuples()]
        res = []
        lags = [round(x, 2) for x in np.arange(-2.0, 2.01, 0.1)]
        sync_all = {lag: [] for lag in lags}
        usable_rows = []
        for p in periods:
            e = ev[(ev.period == p["period"])]
            if not len(e):
                continue
            dd = dist_actor_ball(p, e.t0.values, e.col.values, lags)
            for lag in lags:
                sync_all[lag].append(dd[lag])
            W = int(round(OBS_S * p["rate"]))
            H = int(round(FUT_S * p["rate"]))
            T = len(p["t"])
            for r in e.itertuples():
                f = int(np.searchsorted(p["t"], r.t0))
                if f - W < 0 or f + H >= T:
                    ok = False; st = False
                else:
                    ok = (win_mean(p["_cs_ok"], np.array([f - W]), np.array([f]))[0] >= 0.95) and (win_mean(p["_cs_al"], np.array([f - W]), np.array([f]))[0] >= 0.95)
                    st = ok and (win_mean(p["_cs_st"], np.array([f - W]), np.array([f]))[0] >= 0.95)
                usable_rows.append((p["period"], r.t0, r.type, r.team, ok, st))
        ud = pd.DataFrame(usable_rows, columns=["period", "t0", "type", "team", "ok", "strict"])
        out["event_types"] = ud.type.value_counts().to_dict()
        out["event_types_ok"] = ud[ud.ok].type.value_counts().to_dict()
        out["event_types_strict"] = ud[ud.strict].type.value_counts().to_dict()
        gaps = ud.sort_values(["period", "t0"]).groupby("period").t0.diff().dropna()
        out["event_gap_median_s"] = float(gaps.median()) if len(gaps) else None
        out["event_gap_lt5_frac"] = float((gaps < 5).mean()) if len(gaps) else None
        sy = {}
        for lag in lags:
            a = np.concatenate(sync_all[lag]) if sync_all[lag] else np.array([])
            sy[lag] = (float(np.nanmedian(a)) if len(a) else None, float(np.nanmean(a < 3)) if len(a) else None, int(len(a)))
        out["sync"] = {str(k): v for k, v in sy.items()}
        best = min((v[0], k) for k, v in sy.items() if v[0] is not None)
        out["sync_best_lag"] = best[1]; out["sync_best_med"] = best[0]; out["sync_lag0_med"] = sy[0.0][0]
        out["sync_n_actor_matched"] = sy[0.0][2]
        ud.to_pickle(f"cache/ud_{m['id']}.pkl")
    return out


def run(path):
    m = pickle.load(open(path, "rb"))
    r = analyze(m)
    return r


if __name__ == "__main__":
    from multiprocessing import Pool
    files = sorted(glob.glob("cache/pff_*.pkl") + glob.glob("cache/sc_*.pkl") + glob.glob("cache/idsse_*.pkl"))
    res = []
    with Pool(6) as pool:
        for r in pool.imap_unordered(run, files):
            res.append(r); print(r["id"], flush=True)
    json.dump(res, open("results_cache_providers.json", "w"), default=str)
