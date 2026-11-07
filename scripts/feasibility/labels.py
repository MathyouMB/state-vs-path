"""Label feasibility: canonical next-action classes, derived possession chains, tracking-derived advancement."""
import workdir  # noqa: F401  (chdir to the feasibility work dir)
from pathlib import Path
import pickle, json, glob, os, collections
import numpy as np
import pandas as pd
import loaders as L
import analyze as A

CANON = {
    "metrica": {"PASS": "PASS", "SHOT": "SHOT", "CARRY": "CARRY"},
    "skillcorner": {"pass": "PASS", "shot": "SHOT", "clearance": "CLEAR", "possession_loss": "LOSS", "foul_suffered": "OTHER", "unknown": "OTHER"},
    "idsse": {"PASS": "PASS", "CROSS": "PASS", "SHOT": "SHOT", "OTHERBALLACTION": "OTHER"},
    "pff": {"PASS": "PASS", "CROSS": "PASS", "SHOT": "SHOT", "CARRY": "CARRY", "CLEARANCE": "CLEAR", "CHALLENGE": "DUEL", "REBOUND": "OTHER", "TOUCH": "OTHER", "INITIAL_TOUCH": "RECEIVE"},
    "st": {"PASS": "PASS", "HIGH PASS": "PASS", "CROSS": "PASS", "THROW IN": "PASS", "FREE KICK": "PASS", "SHOT": "SHOT", "GOAL": "SHOT", "HEADER": "OTHER", "DRIVE": "CARRY"},
}
# event types treated as on-ball by the possessing team (used for derived chains)
CHAIN_TYPES = {
    "metrica": {"PASS", "SHOT", "CARRY"},
    "skillcorner": {"player_possession"},
    "idsse": {"PASS", "CROSS", "SHOT", "OTHERBALLACTION"},
    "pff": {"PASS", "CROSS", "SHOT", "CARRY", "CLEARANCE", "INITIAL_TOUCH"},
    "st": {"PASS", "HIGH PASS", "CROSS", "SHOT", "GOAL", "DRIVE", "HEADER", "THROW IN", "FREE KICK"},
}


def canon(prov, e):
    t = e.type
    if prov == "skillcorner":
        return CANON[prov].get(e.subtype, "OTHER")
    return CANON[prov].get(t, None)


def attack_sign(p):
    """sign of x the home/away team attacks toward, via deepest-player rule. returns {0:s,1:s}"""
    pl = p["pl"]; alive = p["_alive"] if "_alive" in p else np.ones(len(p["t"]), bool)
    out = {}
    for tm in (0, 1):
        cols = np.where(p["team"] == tm)[0]
        mx = np.nanmean(np.where(alive[:, None], pl[:, cols, 0], np.nan), 0)
        mx = np.where(np.isnan(mx), 0, mx)
        out[tm] = -float(np.sign(mx[np.argmax(np.abs(mx))]))
    return out


def analyze_labels(m):
    prov = m["provider"]
    for p in m["periods"]:
        A.dedupe(p)
        p["_alive"] = A.alive_mask(m, p)
    ev = m["events"].copy()
    res = dict(id=m["id"], provider=prov, n_events=len(ev))
    ev["cls"] = [canon(prov, e) for e in ev.itertuples()]
    res["class_counts"] = ev.cls.value_counts(dropna=True).to_dict()
    res["type_counts"] = ev.type.value_counts().to_dict()
    # outcomes recorded directly
    if prov == "pff":
        res["pass_outcomes"] = ev[ev.type == "PASS"].outcome.value_counts().to_dict()
        res["shot_outcomes"] = ev[ev.type == "SHOT"].outcome.value_counts().to_dict()
    if prov == "idsse":
        res["pass_outcomes"] = ev[ev.type.isin(["PASS", "CROSS"])].outcome.value_counts().to_dict()
        res["shot_outcomes"] = ev[ev.type == "SHOT"].outcome.value_counts().to_dict()
    if prov == "skillcorner":
        res["pass_outcomes"] = ev[ev.subtype == "pass"].outcome.value_counts().to_dict()
    # chains (derived from on-ball events)
    ct = CHAIN_TYPES[prov]
    chains = []
    for p in m["periods"]:
        sg = attack_sign(p)
        e = ev[(ev.period == p["period"]) & ev.type.isin(ct) & (ev.team >= 0)].sort_values("t0")
        if prov == "skillcorner":
            e = e  # player_possession rows: consecutive rows of same team = same team possession
        cur = None
        for r in e.itertuples():
            c = canon(prov, r)
            if cur is None or r.team != cur["team"] or (r.t0 - cur["t_last"]) > 10:
                if cur is not None:
                    cur["next_team"] = r.team if (r.t0 - cur["t_last"]) <= 10 else -1
                    chains.append(cur)
                cur = dict(period=p["period"], team=r.team, t_start=r.t0, t_last=r.t1 if r.t1 == r.t1 else r.t0, n=0, shot=False, classes=collections.Counter(), next_team=-2, sign=sg[r.team])
            cur["n"] += 1; cur["t_last"] = max(cur["t_last"], r.t1 if r.t1 == r.t1 else r.t0)
            cur["shot"] |= (c == "SHOT"); cur["classes"][c] += 1
        if cur is not None:
            cur["next_team"] = -2
            chains.append(cur)
    # advancement from tracking ball
    pp = {p["period"]: p for p in m["periods"]}
    adv = []
    for c in chains:
        p = pp[c["period"]]
        i0 = int(np.searchsorted(p["t"], c["t_start"])); i1 = min(int(np.searchsorted(p["t"], c["t_last"])), len(p["t"]) - 1)
        if i0 < len(p["t"]) and not np.isnan(p["ball"][i0, 0]) and not np.isnan(p["ball"][i1, 0]):
            c["adv"] = float((p["ball"][i1, 0] - p["ball"][i0, 0]) * c["sign"])
        else:
            c["adv"] = np.nan
        c["dur"] = c["t_last"] - c["t_start"]
    cd = pd.DataFrame([{k: v for k, v in c.items() if k != "classes"} for c in chains])
    if len(cd):
        res["n_chains"] = len(cd)
        res["chain_shot_rate"] = float(cd.shot.mean())
        res["chain_loss_rate"] = float((cd.next_team >= 0).mean())  # followed within 10 s by other team's on-ball event
        res["chain_len_median"] = float(cd.n.median())
        res["chain_dur_median"] = float(cd.dur.median())
        res["chain_adv_known"] = float(cd.adv.notna().mean())
        res["chain_adv_ge10"] = float((cd.adv >= 10).mean())
        res["chain_adv_le_m10"] = float((cd.adv <= -10).mean())
        res["chain_len1_frac"] = float((cd.n == 1).mean())
        res["chain_n_ge3"] = int((cd.n >= 3).sum())
    # provider-native chain flags
    if prov == "skillcorner":
        ph = m["phases"]
        res["sc_phases"] = int(len(ph)); res["sc_phase_loss"] = float(ph.team_possession_loss_in_phase.mean())
        res["sc_phase_shot"] = float(ph.team_possession_lead_to_shot.mean()); res["sc_phase_goal"] = float(ph.team_possession_lead_to_goal.mean())
        res["sc_phase_types"] = ph.team_in_possession_phase_type.value_counts().to_dict()
        # advancement directly from phase x_start/x_end (attack-normalised via attacking_side)
        sgn = np.where(ph.attacking_side == "left_to_right", 1.0, -1.0)
        adv2 = (ph.x_end - ph.x_start) * sgn
        res["sc_phase_adv_ge10"] = float((adv2 >= 10).mean())
    if prov == "pff":
        ex = ev.extra.apply(lambda s: json.loads(s) if s else {})
        seq = ex.apply(lambda d: d.get("seq"))
        res["pff_has_sequence"] = bool(seq.notna().any())
        res["pff_event_src"] = ex.iloc[0].get("src") if len(ex) else None
        if seq.notna().any():
            res["pff_n_sequences"] = int(seq.dropna().nunique())
    if prov == "idsse":
        ex = ev.extra.apply(lambda s: json.loads(s) if s else {})
        ph = ex.apply(lambda d: d.get("phase"))
        res["idsse_n_phases"] = int(ph.dropna().nunique())
    if prov == "st":
        raw = m["raw_events"]
        res["st_raw_events"] = int(len(raw)); res["st_bas_events"] = int(len(ev))
        c = collections.Counter()
        for s in raw.filtered_event_types.dropna():
            c.update(s.split())
        res["st_raw_event_types"] = dict(c.most_common(40))
        # ball status possession: segments
        segs = 0; tot_poss = {"HOME": 0, "AWAY": 0, "NEUTRAL": 0, "BALLOUT": 0}
        for p in m["periods"]:
            names = {0: "BALLOUT", 1: "HOME", 2: "AWAY", 3: "NEUTRAL"}
            tot_poss_p = collections.Counter(names.get(int(v)) for v in p["ball_status_code"])
            for k in tot_poss:
                tot_poss[k] += tot_poss_p.get(k, 0)
        res["st_ballstatus_frames"] = tot_poss
    return res


def job(spec):
    kind, arg = spec
    if kind == "pkl":
        m = pickle.load(open(arg, "rb"))
    elif kind == "metrica_csv":
        m = L.load_metrica_csv(arg)
    elif kind == "metrica_g3":
        m = L.load_metrica_g3()
    elif kind == "st":
        m = L.load_st(arg)
    if m["provider"] == "pff":
        pass
    return analyze_labels(m)


if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [("metrica_csv", 1), ("metrica_csv", 2), ("metrica_g3", None)]
    jobs += [("st", d) for d in sorted(os.listdir(L.RAW + "/soccertrack-v2/gsr"))]
    jobs += [("pkl", f) for f in sorted(glob.glob("cache/idsse_*.pkl") + glob.glob("cache/sc_*.pkl") + glob.glob("cache/pff_*.pkl"))]
    res = []
    with Pool(5) as p:
        for r in p.imap_unordered(job, jobs):
            res.append(r); print(r["id"], flush=True)
    json.dump(res, open("results_labels.json", "w"), default=str)
