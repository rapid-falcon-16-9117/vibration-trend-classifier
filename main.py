"""Vibration trend classification and onset estimation.

Reads $MAKEFUN_INPUT_DIR/<id>.in (one JSON line: timestamps, values) and
writes $MAKEFUN_OUTPUT_DIR/<id>.out (one JSON line: label, onset_time).

Method (all in log10 space, robust medians throughout):
- Isolated glitches: a reading >0.6 dex from the median of its neighbours
  while the neighbours agree is dropped from analysis (kept for counts).
- Inactive floor readings: the largest gap (>=0.15 dex) in the lower 90%
  of sorted log-values splits off a low cluster; it is floor iff the two
  level medians differ by >=2.5x and the clusters are interleaved in time
  or the low cluster is much sparser than the high one (a pre-step baseline
  is dense and sequential, floor is interleaved or sparse).
- Rules A/B on the active set: <15 active readings, or active span <14 d
  -> insufficient_data.
- Change search on ~150 time bins: best two-level (step) fit and best
  constant-then-linear (rise) fit by L1 loss; a spike is a >=0.15 dex
  multi-reading (>=5 readings over >=2 d) elevation that recovers to near
  the earlier baseline. Rule C: a 2-5 reading elevated tail with
  <7 d from the pre/tail midpoint -> insufficient_data.
- Onset: step/spike = midpoint of the bracketing readings where the
  median-smoothed series crosses the halfway level, except a gradual
  (finite-ramp) step uses the start of the transition when the walk-back
  from the halfway crossing spans more than 4 days; rise = first sustained
  crossing of pre-level + 0.08 dex.
"""
import json
import math
import os
import statistics

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(a):
    return statistics.median(a)


def q(a, p):
    s = sorted(a)
    return s[min(len(s) - 1, max(0, int(p * len(s))))]


def prep(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]
    bad = [False] * n
    for _ in range(2):  # isolated glitch / dip pass
        for i in range(n):
            if bad[i]:
                continue
            nb = [y[j] for j in range(max(0, i - 3), min(n, i + 4))
                  if j != i and not bad[j]]
            if len(nb) < 2:
                continue
            if abs(y[i] - med(nb)) > 0.6 and (max(nb) - min(nb)) < 0.4:
                bad[i] = True
    floor = set()
    idx = [i for i in range(n) if not bad[i]]
    ys = sorted(y[i] for i in idx)
    best = (0.0, -1)  # largest gap in the lower 90% of log-values
    for j in range(len(ys) - 1):
        if j + 1 > 0.9 * len(ys):
            break
        g = ys[j + 1] - ys[j]
        if g > best[0]:
            best = (g, j)
    g, gj = best
    if g >= 0.15 and gj >= 0:
        cut = (ys[gj] + ys[gj + 1]) / 2
        lo = [i for i in idx if y[i] < cut]
        hi = [i for i in idx if y[i] >= cut]
        if lo and hi:
            tlo = [t[i] for i in lo]
            thi = [t[i] for i in hi]
            if med([v[i] for i in hi]) / max(1e-12, med([v[i] for i in lo])) >= 2.5:
                inter = (sum(1 for i in lo if t[i] > thi[0]) >= 2 and
                         sum(1 for i in hi if t[i] < tlo[-1]) >= 2)
                dlo = len(lo) / max(1.0, tlo[-1] - tlo[0])
                dhi = len(hi) / max(1.0, thi[-1] - thi[0])
                if inter or dlo < 0.5 * dhi:
                    floor.update(lo)
    return y, bad, floor


def step_onset(ts, ys, tstart, lo, hi):
    """Onset of a step: the halfway-level crossing, except for a finite
    ramp, where the onset is when the transition begins. Walk back from
    the halfway crossing while the smoothed series stays above lo+0.05
    dex; if that walk spans >4 days the transition is a ramp and the
    walk-back start is the onset, otherwise the halfway crossing stands
    (abrupt steps keep their exact bracket midpoint)."""
    thr = (lo + hi) / 2
    sm = [med(ys[max(0, p - 1):min(len(ys), p + 2)]) for p in range(len(ys))]
    cross = None
    for p in range(1, len(ys)):
        if ts[p] < tstart:
            continue
        if sm[p] >= thr and sm[p - 1] < thr and \
                med(sm[p:min(len(ys), p + 3)]) >= thr:
            cross = p
            break
    if cross is None:
        return None
    on = (ts[cross - 1] + ts[cross]) / 2
    low = lo + 0.05
    p = cross
    while p > 0 and sm[p - 1] >= low:
        p -= 1
    start = (ts[p - 1] + ts[p]) / 2 if p > 0 else ts[p]
    if on - start > 4:
        return start
    return on


def crossing(ts, ys, tstart, lo, hi):
    """First sustained crossing of the halfway level (log space)."""
    thr = (lo + hi) / 2
    sm = [med(ys[max(0, p - 1):min(len(ys), p + 2)]) for p in range(len(ys))]
    for p in range(1, len(ys)):
        if ts[p] < tstart:
            continue
        if sm[p] >= thr and sm[p - 1] < thr and \
                med(sm[p:min(len(ys), p + 3)]) >= thr:
            return (ts[p - 1] + ts[p]) / 2
    return None


def rise_onset(ts, ys, thr):
    """First crossing of thr sustained by median-of-3 and median-of-5."""
    for p in range(len(ys) - 2):
        if med(ys[p:p + 3]) >= thr and med(ys[p:min(len(ys), p + 5)]) >= thr:
            return (ts[p - 1] + ts[p]) / 2 if p > 0 else ts[p]
    return None


def rule_c(t, y, aall, ac):
    """Tail-only departure: rule C -> insufficient, else no_change."""
    if len(ac) < 5:
        return "no_change", None
    base = med([y[i] for i in ac[:-5]]) if len(ac) > 10 else med([y[i] for i in ac])
    for m in range(2, 6):
        tt = ac[-m:]
        if med([y[i] for i in tt]) - base >= 0.15 and \
                min(y[i] for i in tt) - base >= 0.10:
            early = [y[i] for i in ac[:-m]]
            if early and med(early) > base + 0.1:
                return "no_change", None  # return to an earlier high regime
            mid = (t[ac[-m - 1]] + t[tt[0]]) / 2 if len(ac) > m else t[tt[0]]
            if t[aall[-1]] - mid < 7:
                return "insufficient_data", None
            if y[tt[-1]] - base <= 0.05:
                return "no_change", None  # transient that recovered
            return "insufficient_data", None
    return "no_change", None


def spike_run_ok(ts, ys, pre, peak):
    """Elevated run must be multi-reading and multi-day (not a glitch or
    a brief restart transient)."""
    thr = (pre + peak) / 2
    best = (0, 0.0)
    run = []
    for p in range(len(ys)):
        if ys[p] >= thr:
            run.append(p)
        else:
            if len(run) >= 3:
                sp = ts[run[-1]] - ts[run[0]]
                if sp > best[1]:
                    best = (len(run), sp)
            run = []
    if len(run) >= 3:
        sp = ts[run[-1]] - ts[run[0]]
        if sp > best[1]:
            best = (len(run), sp)
    return best[0] >= 5 and best[1] >= 2.0


def spike_scan(b):
    """Best-contrast (peak minus tail) spike candidate over bin triples."""
    best = None
    for j in range(2, len(b) - 3):
        pre = med([x[1] for x in b[:j]])
        pc = sum(x[2] for x in b[:j])
        ps = b[j - 1][4] - b[0][3]
        if pc < 6 or ps < 10:
            continue
        peak = med([b[j][1], b[j + 1][1], b[j + 2][1]])
        if peak - pre < 0.15:
            continue
        rest = b[j + 3:]
        if len(rest) < 3:
            continue
        tail = med([x[1] for x in rest[-max(1, len(rest) // 4):]])
        qc = sum(x[2] for x in b[j:])
        qs = b[-1][4] - b[j][3]
        if tail - pre <= 0.15 and qc >= 7 and qs >= 14:
            score = (peak - pre) - (tail - pre)
            if best is None or score > best[0]:
                best = (score, (j, pre, peak, tail))
    return best[1] if best else None


def classify(t, v):
    n = len(t)
    y, bad, floor = prep(t, v)
    aall = [i for i in range(n) if i not in floor]  # active (glitches kept)
    ac = [i for i in aall if not bad[i]]            # active, glitches out
    if len(aall) < 15:
        return "insufficient_data", None  # rule A
    if t[aall[-1]] - t[aall[0]] < 14:
        return "insufficient_data", None  # rule B
    ts = [t[i] for i in ac]
    ys = [y[i] for i in ac]
    span = ts[-1] - ts[0]
    bw = max(0.5, span / 150.0)
    bins = {}
    for tt, yy in zip(ts, ys):
        bins.setdefault(int((tt - ts[0]) / bw), []).append((tt, yy))
    b = sorted((med([tt for tt, _ in w]), med([yy for _, yy in w]), len(w),
                min(tt for tt, _ in w), max(tt for tt, _ in w))
               for w in bins.values())
    m = len(b)
    bm = [x[1] for x in b]
    loss0 = sum(abs(z - med(bm)) for z in bm)
    best_step = None
    best_rise = None
    for k in range(1, m):  # model selection over split bins
        pc = sum(x[2] for x in b[:k])
        ps = b[k - 1][4] - b[0][3]
        qc = sum(x[2] for x in b[k:])
        qs = b[-1][4] - b[k][3]
        if pc < 6 or ps < 10 or qc < 7 or qs < 14:
            continue  # confirmation gates
        c1 = med(bm[:k])
        c2 = med(bm[k:])
        ls = sum(abs(z - c1) for z in bm[:k]) + sum(abs(z - c2) for z in bm[k:])
        if best_step is None or ls < best_step[0]:
            best_step = (ls, k, c1, c2)
        xs = [x[0] for x in b[k:]]
        zs = bm[k:]
        mx = sum(xs) / len(xs)
        mz = sum(zs) / len(zs)
        den = sum((a - mx) ** 2 for a in xs)
        s = sum((a - mx) * (z - mz) for a, z in zip(xs, zs)) / den if den > 0 else 0.0
        if s > 0:
            o = b[k][3]
            lr = sum(abs(z - c1) for z in bm[:k]) + \
                sum(abs(z - (c1 + s * (a - o))) for a, z in zip(xs, zs))
            if best_rise is None or lr < best_rise[0]:
                best_rise = (lr, k, c1, s)
    if best_step is None:
        return rule_c(t, y, aall, ac)
    ls, k, c1, c2 = best_step
    d = c2 - c1
    if d < 0.07 or ls > 0.95 * loss0:
        sp = spike_scan(b)
        if sp:
            j, pre, peak, tail = sp
            if spike_run_ok(ts, ys, pre, peak):
                on = crossing(ts, ys, b[j][3] - 5, pre, peak)
                return "spike_recovery", on or (b[j - 1][4] + b[j][3]) / 2
        return rule_c(t, y, aall, ac)
    if best_rise and best_rise[0] < 0.93 * ls:
        lr, kr, c1r, s = best_rise
        nb30 = max(3, int(0.3 * m))
        prelev = q([x[1] for x in b[:nb30]], 0.6)
        on = rise_onset(ts, ys, prelev + 0.08)
        return "sustained_rise", on or (b[kr - 1][4] + b[kr][3]) / 2
    sp = spike_scan(b)
    if sp:
        j, pre, peak, tail = sp
        if tail - pre <= max(0.08, 0.4 * (peak - pre)) and \
                spike_run_ok(ts, ys, pre, peak):
            on = crossing(ts, ys, b[j][3] - 5, pre, peak)
            return "spike_recovery", on or (b[j - 1][4] + b[j][3]) / 2
    on = step_onset(ts, ys, b[k][3] - 5, c1, c2)
    return "step_stable", on or (b[k - 1][4] + b[k][3]) / 2


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                data = json.loads(f.readline())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            order = sorted(range(len(t)), key=lambda i: t[i])
            t = [t[i] for i in order]
            v = [v[i] for i in order]
            label, onset = classify(t, v)
            if onset is not None:
                onset = round(min(max(onset, t[0]), t[-1]), 4)
        except Exception:
            label, onset = "no_change", None
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
