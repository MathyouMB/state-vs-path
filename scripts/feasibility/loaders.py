"""Read-only loaders -> common in-memory form for the feasibility assessment.

Per match -> dict:
  periods: list of dict(period, rate, t (T,) sec since period start, ball (T,2) m, ballq (T,),
                        pl (T,N,2) m, plq (T,N), team (N,) 0 home/1 away, pid (N,) str,
                        home_dir  +1/-1/0 : direction home attacks in canonical provider x (0 unknown))
  events: DataFrame(period, t0, t1, type, subtype, team, pid, x0,y0,x1,y1, outcome, extra)
Quality codes: 2 observed, 1 estimated/extrapolated/reconstructed, 0 missing.
Coordinates: metres, pitch-centre origin (provider axes preserved, only rescale/shift).
Nothing here writes under data/raw.
"""
from pathlib import Path
import bz2, csv, json, re, glob, os, collections, xml.etree.ElementTree as ET
from datetime import datetime
import numpy as np
import pandas as pd

RAW = str(Path(__file__).resolve().parents[2] / "data" / "raw")
L, W = 105.0, 68.0


def _ev(rows):
    cols = ["period", "t0", "t1", "type", "subtype", "team", "pid", "x0", "y0", "x1", "y1", "outcome", "extra"]
    df = pd.DataFrame(rows, columns=cols)
    return df


# ---------------------------------------------------------------- Metrica
def load_metrica_csv(game):
    d = f"{RAW}/metrica/data/Sample_Game_{game}"
    teams = {}
    for side in ("Home", "Away"):
        df = pd.read_csv(f"{d}/Sample_Game_{game}_RawTrackingData_{side}_Team.csv", header=2)
        teams[side] = df
    h, a = teams["Home"], teams["Away"]
    assert (h["Frame"].values == a["Frame"].values).all()

    def xy(df):
        cols = [c for c in df.columns if c.startswith("Player")]
        out = []
        names = []
        raw = df.columns.tolist()
        for c in cols:
            i = raw.index(c)
            out.append(np.stack([df.iloc[:, i].values, df.iloc[:, i + 1].values], 1))
            names.append(c)
        return np.stack(out, 1), names

    hp, hn = xy(h)
    ap, an = xy(a)
    ball = np.stack([h["Ball"].values, h.iloc[:, h.columns.get_loc("Ball") + 1].values], 1)
    pl = np.concatenate([hp, ap], 1)
    sc = np.array([L, W])
    pl = (pl - 0.5) * sc
    ball = (ball - 0.5) * sc
    team = np.array([0] * len(hn) + [1] * len(an))
    pid = np.array([f"H_{n}" for n in hn] + [f"A_{n}" for n in an])
    per = h["Period"].values
    tt = h["Time [s]"].values
    periods = []
    for p in sorted(set(per)):
        m = per == p
        t0 = tt[m][0]
        pq = np.where(np.isnan(pl[m, :, 0]), 0, 2).astype(np.int8)
        bq = np.where(np.isnan(ball[m, 0]), 0, 2).astype(np.int8)
        periods.append(dict(period=int(p), rate=25.0, t=tt[m] - t0 + 0.04, t_abs0=t0, ball=ball[m], ballq=bq,
                            pl=pl[m], plq=pq, team=team, pid=pid, frame=h["Frame"].values[m], home_dir=0))
    ev = pd.read_csv(f"{d}/Sample_Game_{game}_RawEventsData.csv")
    rows = []
    t0s = {p["period"]: p["t_abs0"] for p in periods}
    for r in ev.itertuples(index=False):
        t0 = t0s.get(r.Period, 0)
        rows.append((int(r.Period), r._5 - t0 + 0.04, r._7 - t0 + 0.04, r.Type, r.Subtype if isinstance(r.Subtype, str) else "",
                     0 if r.Team == "Home" else 1, r.From if isinstance(r.From, str) else "",
                     (r._10 - .5) * L, (r._11 - .5) * W, (r._12 - .5) * L, (r._13 - .5) * W, "", ""))
    return dict(id=f"metrica_g{game}", provider="metrica", periods=periods, events=_ev(rows), pitch=(L, W))


def load_metrica_g3():
    d = f"{RAW}/metrica/data/Sample_Game_3"
    root = ET.parse(f"{d}/Sample_Game_3_metadata.xml").getroot()
    ns = ""
    players = [(p.get("id"), p.get("teamId")) for p in root.iter() if p.tag.endswith("Player")]
    gp = {}
    for pp in root.iter():
        if pp.tag.endswith("ProviderParameter"):
            n = pp.find("Name"); v = pp.find("Value")
            if n is not None and n.text in ("first_half_start", "first_half_end", "second_half_start", "second_half_end"):
                gp[n.text] = int(v.text)
    dirs = {}
    for t in root.iter():
        if t.tag.endswith("Team") and t.get("id"):
            for pp in t.iter():
                if pp.tag.endswith("ProviderParameter") and pp.find("Name") is not None and pp.find("Name").text == "attack_direction_first_half":
                    dirs[t.get("id")] = pp.find("Value").text
    chan = {e.get("id"): e.get("playerId") for e in root.iter() if e.tag.endswith("PlayerChannel")}
    order = []
    for sr in root.iter():
        if sr.tag.endswith("SplitRegister"):
            refs = [c for c in sr if c.tag.endswith("PlayerChannelRef")]
            if refs and refs[0].get("playerChannelId").endswith("_x"):
                order.append(refs[0].get("playerChannelId"))
    slot_players = [chan[c] for c in order[:22]]
    tmap = dict(players)
    players = [(p, tmap[p]) for p in slot_players]
    N = len(players)
    frames, P, B = [], [], []
    for line in open(f"{d}/Sample_Game_3_tracking.txt"):
        f, pls, b = line.strip().split(":")
        frames.append(int(f))
        P.append([[float(v) if v != "NaN" else np.nan for v in s.split(",")] for s in pls.split(";")])
        B.append([float(v) if v != "NaN" else np.nan for v in b.split(",")])
    frames = np.array(frames); P = np.array(P, float); B = np.array(B, float)
    sc = np.array([L, W])
    P = (P - .5) * sc; B = (B - .5) * sc
    teams = sorted(set(t for _, t in players), key=lambda x: x)
    home = "FIFATMA"
    team = np.array([0 if t == home else 1 for _, t in players])
    pid = np.array([p for p, _ in players])
    hd = +1 if dirs.get("FIFATMA") == "left_to_right" else -1  # attack direction in the provider's x (x grows left->right)
    periods = []
    for p, (a, b) in enumerate([(gp["first_half_start"], gp["first_half_end"]), (gp["second_half_start"], gp["second_half_end"])], 1):
        m = (frames >= a) & (frames <= b)
        periods.append(dict(period=p, rate=25.0, t=(frames[m] - a + 1) / 25.0, ball=B[m], ballq=np.where(np.isnan(B[m, 0]), 0, 2).astype(np.int8),
                            pl=P[m], plq=np.where(np.isnan(P[m, :, 0]), 0, 2).astype(np.int8), team=team, pid=pid, frame=frames[m],
                            home_dir=hd if p == 1 else -hd, f0=a))
    ev = json.load(open(f"{d}/Sample_Game_3_events.json"))["data"]
    f0 = {p["period"]: p["f0"] for p in periods}
    rows = []
    for e in ev:
        per = e["period"]
        s, en = e["start"], e["end"]
        st = e["subtypes"]["name"] if isinstance(e.get("subtypes"), dict) else ""
        fr = e["from"]["id"] if e.get("from") else ""
        g = lambda v, k, sc_: (v[k] - .5) * sc_ if v.get(k) is not None else np.nan
        rows.append((per, (s["frame"] - f0[per] + 1) / 25.0, (en["frame"] - f0[per] + 1) / 25.0, e["type"]["name"], st,
                     0 if e["team"]["id"] == "FIFATMA" else 1, fr, g(s, "x", L), g(s, "y", W), g(en, "x", L), g(en, "y", W), "", ""))
    return dict(id="metrica_g3", provider="metrica", periods=periods, events=_ev(rows), pitch=(L, W))


# ---------------------------------------------------------------- SkillCorner
def load_skillcorner(mid):
    d = f"{RAW}/skillcorner/data/matches/{mid}"
    m = json.load(open(f"{d}/{mid}_match.json"))
    pteam = {p["id"]: (0 if p["team_id"] == m["home_team"]["id"] else 1) for p in m["players"]}
    ptype = {}
    frames = []; per = []; ball = []; bq = []; poss = []; pdata = []
    for line in open(f"{d}/{mid}_tracking_extrapolated.jsonl"):
        r = json.loads(line)
        if r["period"] is None:
            continue
        frames.append(r["frame"]); per.append(r["period"])
        b = r["ball_data"]
        ball.append((b["x"], b["y"])); bq.append(b["is_detected"])
        pdata.append([(p["player_id"], p["x"], p["y"], p["is_detected"]) for p in r["player_data"]])
        poss.append((r["possession"]["player_id"], r["possession"]["group"]))
    frames = np.array(frames); per = np.array(per)
    ids = sorted({p[0] for fr in pdata for p in fr})
    ix = {p: i for i, p in enumerate(ids)}
    T = len(frames)
    PL = np.full((T, len(ids), 2), np.nan); PQ = np.zeros((T, len(ids)), np.int8)
    for t, fr in enumerate(pdata):
        for pid, x, y, det in fr:
            if x is None:
                continue
            PL[t, ix[pid]] = (x, y); PQ[t, ix[pid]] = 2 if det else 1
    ball = np.array([(np.nan if x is None else x, np.nan if y is None else y) for x, y in ball], float)
    bq = np.array([0 if b is None and np.isnan(ball[i, 0]) else (2 if b else 1) for i, b in enumerate(bq)], np.int8)
    bq[np.isnan(ball[:, 0])] = 0
    team = np.array([pteam.get(p, -1) for p in ids])
    # direction: home_team_side per period
    sides = m["home_team_side"]
    periods = []
    for p in sorted(set(per)):
        mm = per == p
        hd = +1 if sides[p - 1] == "left_to_right" else -1
        mp = [x for x in m["match_periods"] if x["period"] == p][0]
        t = (frames[mm] - mp["start_frame"]) / 10.0
        periods.append(dict(period=int(p), rate=10.0, t=t, ball=ball[mm], ballq=bq[mm], pl=PL[mm], plq=PQ[mm], team=team,
                            pid=np.array([str(i) for i in ids]), frame=frames[mm], home_dir=hd, f0=mp["start_frame"],
                            poss_pid=np.array([x[0] if x[0] is not None else -1 for x in np.array(poss, dtype=object)[mm]]),
                            poss_grp=np.array([x[1] or "" for x in np.array(poss, dtype=object)[mm]])))
    de = pd.read_csv(f"{d}/{mid}_dynamic_events.csv", low_memory=False)
    f0 = {p["period"]: p["f0"] for p in periods}
    home_id = m["home_team"]["id"]
    rows = []
    for r in de.itertuples(index=False):
        if r.event_type not in ("player_possession",):
            continue
        # canonical: keep SkillCorner native coords (centre origin metres)
        rows.append((int(r.period), (r.frame_start - f0[r.period]) / 10.0, (r.frame_end - f0[r.period]) / 10.0, r.event_type,
                     r.end_type if isinstance(r.end_type, str) else "", 0 if r.team_id == home_id else 1, str(r.player_id),
                     r.x_start, r.y_start, r.x_end, r.y_end, r.pass_outcome if isinstance(r.pass_outcome, str) else "",
                     json.dumps(dict(lead_to_shot=bool(r.lead_to_shot), lead_to_goal=bool(r.lead_to_goal), phase=int(r.phase_index) if r.phase_index == r.phase_index else -1,
                                     first=bool(r.first_player_possession_in_team_possession), last=bool(r.last_player_possession_in_team_possession),
                                     att=r.attacking_side))))
    phases = pd.read_csv(f"{d}/{mid}_phases_of_play.csv")
    return dict(id=f"skillcorner_{mid}", provider="skillcorner", periods=periods, events=_ev(rows), pitch=(m["pitch_length"], m["pitch_width"]),
                phases=phases, home_id=home_id)


# ---------------------------------------------------------------- IDSSE
_frame_re = re.compile(r'<Frame N="(\d+)" T="([^"]+)" X="([-\d.]+)" Y="([-\d.]+)"(?: Z="([-\d.]+)")?[^>]*?(?: BallPossession="(\d)" BallStatus="(\d)")?\s*/>')
_fs_re = re.compile(r'<FrameSet GameSection="(\w+)" MatchId="[^"]+" TeamId="([^"]+)" PersonId="([^"]+)"')


def _ts(s):
    return datetime.fromisoformat(s).timestamp()


def load_idsse(com, mat):
    d = f"{RAW}/idsse"
    mi = ET.parse(f"{d}/DFL_02_01_matchinformation_{com}_{mat}.xml").getroot()
    teams = {}
    pers = {}
    role = {}
    for t in mi.iter("Team"):
        teams[t.get("TeamId")] = t.get("Role")
        for p in t.iter("Player"):
            pers[p.get("PersonId")] = t.get("TeamId")
            role[p.get("PersonId")] = p.get("PlayingPosition")
    homeid = [k for k, v in teams.items() if v == "home"][0]
    sets = collections.defaultdict(dict)  # section -> pid -> (N, T, X, Y, flags)
    ballset = {}
    cur = None
    sec_info = {}
    with open(f"{d}/DFL_04_03_positions_raw_observed_{com}_{mat}.xml") as f:
        for line in f:
            if line.startswith("<FrameSet"):
                mm = _fs_re.match(line)
                sec, tid, pid = mm.groups()
                cur = (sec, tid, pid)
                buf = {"N": [], "t": [], "x": [], "y": [], "z": [], "bp": [], "bs": []}
                sets[(sec, tid, pid)] = buf
            elif line.startswith("<Frame "):
                mm = _frame_re.match(line)
                if not mm:
                    continue
                buf = sets[cur]
                buf["N"].append(int(mm.group(1))); buf["t"].append(mm.group(2)); buf["x"].append(float(mm.group(3))); buf["y"].append(float(mm.group(4)))
                buf["z"].append(float(mm.group(5)) if mm.group(5) else np.nan)
                buf["bp"].append(int(mm.group(6)) if mm.group(6) else -1)
                buf["bs"].append(int(mm.group(7)) if mm.group(7) else -1)
    periods = []
    for p, sec in enumerate(("firstHalf", "secondHalf"), 1):
        keys = [k for k in sets if k[0] == sec]
        ballk = [k for k in keys if k[1] == "BALL"]
        plk = [k for k in keys if k[1] not in ("BALL", "referee")]
        allN = sorted({n for k in ballk + plk for n in sets[k]["N"]})
        N0, N1 = allN[0], allN[-1]
        T = N1 - N0 + 1
        pids = sorted({k[2] for k in plk})
        PL = np.full((T, len(pids), 2), np.nan)
        for j, pid in enumerate([k for k in sorted(plk, key=lambda k: k[2])]):
            b = sets[pid]
            idx = np.array(b["N"]) - N0
            PL[idx, j, 0] = b["x"]; PL[idx, j, 1] = b["y"]
        pids = [k[2] for k in sorted(plk, key=lambda k: k[2])]
        B = np.full((T, 2), np.nan); BS = np.full(T, -1); BP = np.full(T, -1)
        b = sets[ballk[0]]
        idx = np.array(b["N"]) - N0
        B[idx, 0] = b["x"]; B[idx, 1] = b["y"]; BS[idx] = b["bs"]; BP[idx] = b["bp"]
        t0 = _ts(sets[ballk[0]]["t"][0])
        tarr = (np.arange(T)) / 25.0
        team = np.array([0 if pers[i] == homeid else 1 for i in pids])
        periods.append(dict(period=p, rate=25.0, t=tarr, ball=B, ballq=np.where(np.isnan(B[:, 0]), 0, 2).astype(np.int8),
                            pl=PL, plq=np.where(np.isnan(PL[:, :, 0]), 0, 2).astype(np.int8), team=team, pid=np.array(pids),
                            frame=np.arange(N0, N1 + 1), t_abs0=t0, ball_status=BS, ball_poss=BP, home_dir=0))
    # events
    er = ET.parse(f"{d}/DFL_03_02_events_raw_{com}_{mat}.xml").getroot()
    rows = []
    starts = [p["t_abs0"] for p in periods]
    ends = [p["t_abs0"] + p["t"][-1] for p in periods]
    for e in er.iter("Event"):
        ts = _ts(e.get("EventTime"))
        per = 0
        for i, (a, b) in enumerate(zip(starts, ends)):
            if a - 30 <= ts <= b + 30:
                per = i + 1
        if per == 0:
            continue
        t = ts - starts[per - 1]
        x = e.get("X-Position"); y = e.get("Y-Position")
        kid = list(e)[0]
        tag = kid.tag
        subtype = ""; typ = None; team = None; pid = ""; outcome = ""; extra = {}
        wrap = tag
        node = kid
        if tag in ("KickOff", "ThrowIn", "FreeKick", "GoalKick", "CornerKick", "Penalty"):
            sub = [c for c in kid if c.tag in ("Play", "ShotAtGoal")]
            subtype = tag
            if sub:
                node = sub[0]; tag = node.tag
        if tag == "Play":
            kind = [c.tag for c in node if c.tag in ("Pass", "Cross")]
            typ = (kind[0] if kind else "Play").upper()
            team = node.get("Team"); pid = node.get("Player") or ""
            outcome = node.get("Evaluation") or ""
            extra = dict(recip=node.get("Recipient"), phase=node.get("BallPossessionPhase"), height=node.get("Height"))
        elif tag == "ShotAtGoal":
            typ = "SHOT"; team = node.get("Team"); pid = node.get("Player") or ""
            res = [c.tag for c in node if c.tag.endswith("Shot") or c.tag == "ShotWoodWork"]
            outcome = res[0] if res else ""
            extra = dict(xg=node.get("xG"), phase=node.get("BallPossessionPhase"))
        elif tag == "TacklingGame":
            typ = "DUEL"; team = node.get("WinnerTeam"); pid = node.get("Winner") or ""
            outcome = node.get("WinnerResult") or ""
            extra = dict(loser=node.get("Loser"), poss_change=node.get("PossessionChange"))
        elif tag in ("OtherBallAction", "BallClaiming", "BallDeflection"):
            typ = tag.upper(); team = node.get("Team"); pid = node.get("Player") or ""
            extra = dict(phase=node.get("BallPossessionPhase"))
        elif tag == "Foul":
            typ = "FOUL"; team = node.get("TeamFouler"); pid = node.get("Fouler") or ""
        elif tag in ("Delete", "Substitution", "Caution", "FinalWhistle", "VideoAssistantAction", "PlayerNotSentOff"):
            continue
        else:
            typ = tag.upper(); team = node.get("Team")
        ti = 0 if team == homeid else (1 if team else -1)
        rows.append((per, t, t, typ, subtype, ti, pid, float(x) - L / 2 if x else np.nan, float(y) - W / 2 if y else np.nan, np.nan, np.nan, outcome, json.dumps(extra)))
    return dict(id=f"idsse_{mat}", provider="idsse", periods=periods, events=_ev(rows), pitch=(L, W), homeid=homeid, role=role, pers=pers)


# ---------------------------------------------------------------- PFF
_PFF_TYPE = {"PA": "PASS", "CR": "CROSS", "SH": "SHOT", "BC": "CARRY", "CH": "CHALLENGE", "CL": "CLEARANCE", "IT": "INITIAL_TOUCH",
             "RE": "REBOUND", "TC": "TOUCH", "FO": "FOUL"}


def _pff_outcome(pe):
    t = pe["possessionEventType"]
    return {"PA": pe.get("passOutcomeType"), "CR": pe.get("crossOutcomeType"), "SH": pe.get("shotOutcomeType"),
            "BC": pe.get("ballCarryOutcome"), "CH": pe.get("challengeOutcomeType"), "CL": pe.get("clearanceOutcomeType"),
            "TC": pe.get("touchOutcomeType")}.get(t) or ""


def load_pff(gid, events_dir=None):
    d = f"{RAW}/pff-world-cup-2022"
    meta = json.load(open(f"{d}/Metadata/{gid}.json"))[0]
    homeid = meta["homeTeam"]["id"]
    fr = []
    with bz2.open(f"{d}/Tracking Data/{gid}.jsonl.bz2", "rt") as f:
        for line in f:
            fr.append(json.loads(line))
    cols = {}
    def col(side, j):
        k = (side, j)
        if k not in cols:
            cols[k] = len(cols)
        return cols[k]
    for r in fr:
        for side, key in ((0, "homePlayers"), (1, "awayPlayers")):
            for p in r[key] or []:
                col(side, p["jerseyNum"])
    N = len(cols); T = len(fr)
    PS = np.full((T, N, 2), np.nan, np.float32); PR = np.full((T, N, 2), np.nan, np.float32)
    VIS = np.zeros((T, N), np.int8); CONF = np.zeros((T, N), np.int8)
    B = np.full((T, 3), np.nan, np.float32); BR = np.full((T, 3), np.nan, np.float32); BV = np.zeros(T, np.int8); BVR = np.zeros(T, np.int8)
    vt = np.zeros(T); per = np.zeros(T, np.int8); pet = np.zeros(T)
    cmap = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    for i, r in enumerate(fr):
        vt[i] = r["videoTimeMs"] / 1000.0; per[i] = r["period"] or 0; pet[i] = r["periodElapsedTime"] if r["periodElapsedTime"] is not None else np.nan
        for side, key, keys in ((0, "homePlayers", "homePlayersSmoothed"), (1, "awayPlayers", "awayPlayersSmoothed")):
            for p in r[keys] or []:
                j = cols[(side, p["jerseyNum"])]
                if p["x"] is not None:
                    PS[i, j] = (p["x"], p["y"])
                VIS[i, j] = 2 if p["visibility"] == "VISIBLE" else 1
                CONF[i, j] = cmap.get(p["confidence"], 0)
            for p in r[key] or []:
                j = cols[(side, p["jerseyNum"])]
                if p["x"] is not None:
                    PR[i, j] = (p["x"], p["y"])
        bs = r["ballsSmoothed"]; br = r["balls"]
        if bs:
            b = bs[0] if isinstance(bs, list) else bs
            if b.get("x") is not None:
                B[i] = (b["x"], b["y"], b.get("z", np.nan)); BV[i] = 2 if b.get("visibility") == "VISIBLE" else 1
        if br:
            b = br[0] if isinstance(br, list) else br
            if b.get("x") is not None:
                BR[i] = (b["x"], b["y"], b.get("z", np.nan)); BVR[i] = 2 if b.get("visibility") == "VISIBLE" else 1
    team = np.array([k[0] for k in sorted(cols, key=cols.get)]); jer = np.array([k[1] for k in sorted(cols, key=cols.get)])
    sl = meta["homeTeamStartLeft"]
    periods = []
    for p in sorted(set(per.tolist()) - {0}):
        m = per == p
        # +x axis in PFF: home team starts left (attacks +x) when homeTeamStartLeft
        hd = (+1 if sl else -1) * (1 if p in (1, 3) else -1)
        periods.append(dict(period=int(p), rate=29.97, t=pet[m], vt=vt[m], ball=B[m, :2].astype(float), ballq=BV[m],
                            ball_raw=BR[m, :2].astype(float), ballq_raw=BVR[m], pl=PS[m].astype(float), plq=VIS[m], pl_raw=PR[m].astype(float),
                            conf=CONF[m], team=team, pid=np.array([f"{t}_{j}" for t, j in zip(team, jer)]), frame=np.array([r["frameNum"] for r, mm in zip(fr, m) if mm]),
                            home_dir=hd))
    # events
    path = f"{d}/Event Data/{gid}.json"
    if not os.path.exists(path):
        path = f"{d}/Event Data/March 14, 2025/{gid}.json"
    ev = json.load(open(path))
    ros = {str(r["player"]["id"]): (r["shirtNumber"], r["team"]["id"]) for r in json.load(open(f"{d}/Rosters/{gid}.json"))}
    rows = []
    pbyp = {p["period"]: p for p in periods}
    for e in ev:
        ge = e["gameEvents"]; pe = e.get("possessionEvents")
        if not pe or pe.get("nonEvent"):
            continue
        per_ = ge["period"]
        if per_ not in pbyp:
            continue
        P = pbyp[per_]
        t = float(np.interp(e["startTime"], P["vt"], P["t"]))
        t1 = float(np.interp(e["endTime"], P["vt"], P["t"]))
        typ = _PFF_TYPE.get(pe["possessionEventType"], pe["possessionEventType"])
        rows.append((per_, t, t1, typ, ge.get("setpieceType") or "", 0 if int(ge.get("teamId") or -1) == int(homeid) else 1, str(ge.get("playerId") or ""), np.nan, np.nan, np.nan, np.nan,
                     _pff_outcome(pe), json.dumps(dict(seq=e.get("sequence"), src=("root" if os.path.exists(f"{d}/Event Data/{gid}.json") else "snapshot"), geid=e["gameEventId"], touches=ge.get("touches"), endType=ge.get("endType")))))
    return dict(id=f"pff_{gid}", provider="pff", periods=periods, events=_ev(rows), pitch=(meta["stadium"]["pitches"][0]["length"], meta["stadium"]["pitches"][0]["width"]),
                meta=meta, roster=ros)


# ---------------------------------------------------------------- SoccerTrack-v2
def load_st(mid, cache="cache"):
    import pickle
    R = f"{RAW}/soccertrack-v2"
    bas = json.load(open(f"{R}/bas/{mid}/{mid}_12_class_events.json"))
    periods = []
    pid_team = {}
    halves = {}
    for half in ("1st", "2nd"):
        rec = pickle.load(open(f"{cache}/st_{mid}_{half}.pkl", "rb"))
        halves[half] = rec
    mroot = ET.parse(f"{R}/raw/{mid}/{mid}_tracker_box_metadata.xml").getroot()
    side = {t.get("id"): t.get("side") for t in mroot.findall("./teams/team")}
    pid_team = {}
    for pl_ in mroot.findall("./players/player"):
        pid_team[int(pl_.get("id"))] = 0 if side.get(pl_.get("teamId")) == "home" else 1
    used = sorted({r[5] for h in halves.values() for r in h})
    pids = used
    ix = {p: i for i, p in enumerate(pids)}
    team = np.array([pid_team.get(p, -1) for p in pids])
    for hi, half in enumerate(("1st", "2nd"), 1):
        rec = halves[half]
        T = max(r[0] for r in rec)
        PL = np.full((T, len(pids), 2), np.nan)
        for fr, trk, role, jer, tm, pid, x, y, xr, yr in rec:
            if pid in ix:
                PL[fr - 1, ix[pid]] = (x, y)
        z = np.load(f"{R}/ball/{mid}_{half}_ball.npz")
        bx = np.full((T, 2), np.nan)
        n = min(T, len(z["x"]))
        bx[:n, 0] = z["x"][:n]; bx[:n, 1] = z["y"][:n]
        bst = np.full(T, -2, np.int8); bst[:n] = z["status"][:n]
        plq = np.where(np.isnan(PL[:, :, 0]), 0, 2).astype(np.int8)
        periods.append(dict(period=hi, rate=25.0, t=np.arange(T) / 25.0, ball=bx, ballq=np.where(np.isnan(bx[:, 0]), 0, 1).astype(np.int8),
                            pl=PL, plq=plq, team=team, pid=np.array([str(p) for p in pids]), frame=np.arange(1, T + 1), home_dir=0,
                            ball_status_code=bst))
    rows = []
    for a in bas["actions"]:
        per = int(a["gameTime"].split(" - ")[0])
        pidv = int(a["player_id"]) if a.get("player_id") not in (None, "") else None
        tm = pid_team.get(pidv, -1)
        rows.append((per, int(a["position"]) / 1000.0, int(a["position"]) / 1000.0, a["label"], "", tm, str(pidv or ""), np.nan, np.nan, np.nan, np.nan, "", ""))
    ev = _ev(rows)
    # richer raw events
    pn = pd.read_csv(f"{R}/raw/{mid}/{mid}_player_nodes.csv")
    return dict(id=f"st_{mid}", provider="st", periods=periods, events=ev, pitch=(L, W), raw_events=pn, pid_team=pid_team)
