"""Shared scoring: symptom F1, duration acc, age acc, triage acc (per language + ALL)."""
from collections import defaultdict

from .lexicon import triage


def score(rows, preds):
    st = defaultdict(lambda: defaultdict(float))
    for r, p in zip(rows, preds):
        g = r["target"]
        gs = {c["symptom"]: c["duration_days"] for c in g["complaints"]}
        ps = {c["symptom"]: c.get("duration_days") for c in p.get("complaints", [])}
        for key in (r["lang"], "ALL"):
            s = st[key]
            s["tp"] += len(set(gs) & set(ps)); s["fp"] += len(set(ps) - set(gs))
            s["fn"] += len(set(gs) - set(ps))
            s["dur_ok"] += sum(gs[k] == ps.get(k) for k in gs); s["dur_n"] += len(gs)
            s["age_ok"] += g["age_years"] == p.get("age_years"); s["n"] += 1
            s["tri_ok"] += triage(g)[0] == triage(p)[0]
            s["exact"] += (gs == ps and g["age_years"] == p.get("age_years"))
    out = {}
    for k, s in st.items():
        out[k] = {"F1": 2 * s["tp"] / max(1, 2 * s["tp"] + s["fp"] + s["fn"]),
                  "duration": s["dur_ok"] / max(1, s["dur_n"]), "age": s["age_ok"] / s["n"],
                  "triage": s["tri_ok"] / s["n"], "exact_match": s["exact"] / s["n"], "n": int(s["n"])}
    return out


def table(res):
    lines = [f"{'lang':6}{'F1':>7}{'dur':>7}{'age':>7}{'triage':>8}{'exact':>8}{'n':>7}"]
    for k in sorted(res, key=lambda x: (x == "ALL", x)):
        m = res[k]
        lines.append(f"{k:6}{m['F1']:7.3f}{m['duration']:7.3f}{m['age']:7.3f}{m['triage']:8.3f}{m['exact_match']:8.3f}{m['n']:7d}")
    return "\n".join(lines)
