"""Vibration trend classification entrypoint.

Reads one UTF-8 JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes one UTF-8 JSON line
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR/<id>.out.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Python 3.13 standard library only. Deterministic:
no randomness, no wall-clock, no dict-order dependence.

Classifier pipeline
-------------------
1. Floor/active split: the inactive floor is a low, near-constant cluster
   separated from active readings by a >=2.5x multiplicative gap whose low
   cluster sits far below the high one (median ratio <= 0.15). Genuine
   recurring operating levels are close together and stay active. Floor
   readings only count as floor in runs of >= 3.
2. Rules A/B (override shape): < 15 active readings, or active span
   < 14 days -> insufficient_data.
3. Glitch removal on active readings only: a point far from both neighbours
   while the neighbours agree is a glitch (value dropped, timestamp kept
   for rule B spans).
4. Spike test first: rolling-median peak clearly above the baseline, a
   multi-reading (>= 4) multi-day (>= 2 d) elevated region, >= 7 recovery
   readings spanning >= 14 days after it, and the post level back near the
   pre level (75th-percentile operating levels for bimodal series).
5. Changepoint scan: Welch t-stat scan over splits with >= 6 readings /
   >= 10 days before and >= 7 readings / >= 14 days after; a step needs
   t-stat > 8, log shift > 0.12, and a sharp transition (< 10 readings
   for the rolling median to cross 20% -> 80% of the shift).
6. Rise model: continuous kink (flat baseline, then a line through the
   kink) fitted by prefix sums; a rise needs the kink SSE < 60% of the
   constant null, total rise > 0.5 log, and positive slope. When both step
   and rise fire, the SSE comparison decides (rise needs to be clearly
   better). A step whose post segment keeps rising is a two-stage rise.
   Rise onset comes from a kink fit in sqrt space (a compromise between
   log-linear and value-linear rise shapes).
7. Rule C last: a clear upward departure exists only at the very end
   (2-5 elevated tail readings, departure midpoint within 7 days of the
   end, not a restart transient or a return to an earlier high regime)
   -> insufficient_data.
8. Otherwise no_change.
"""

import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def median(xs):
    return statistics.median(xs)


def mad_sigma(xs, center=None):
    if not xs:
        return 0.0
    c = center if center is not None else median(xs)
    return 1.4826 * median([abs(x - c) for x in xs])


# ---------- floor detection ----------
def detect_active(t, v):
    """Return boolean mask of active (non-floor) readings."""
    n = len(v)
    if n < 4:
        return [True] * n
    sv = sorted(v)
    # Multiplicative gaps >= 2.5 across the whole sorted range (the floor
    # can be the majority, so the median may sit inside it -- do not stop
    # the search at the median).
    gaps = []
    for i in range(n - 1):
        if sv[i] <= 0:
            continue
        r = sv[i + 1] / sv[i]
        if r >= 2.5:
            gaps.append((i, r))
    if not gaps:
        return [True] * n
    # A gap is a floor gap when the low cluster sits far below the high
    # one; genuine recurring levels are close (ratio > 0.15) and stay
    # active.
    floor_gaps = []
    for i, r in gaps:
        low_vals = [x for x in sv if x <= sv[i]]
        high_vals = [x for x in sv if x >= sv[i + 1]]
        if not low_vals or not high_vals:
            continue
        if median(low_vals) / median(high_vals) <= 0.15:
            floor_gaps.append((i, r))
    if not floor_gaps:
        return [True] * n
    # Most separated floor gap.
    i, r = max(floor_gaps, key=lambda g: g[1])
    thr = math.sqrt(sv[i] * sv[i + 1])
    is_low = [x < thr for x in v]
    is_floor = [False] * n
    j = 0
    while j < n:
        if is_low[j]:
            k = j
            while k < n and is_low[k]:
                k += 1
            if k - j >= 3:
                for m in range(j, k):
                    is_floor[m] = True
            j = k
        else:
            j += 1
    return [not f for f in is_floor]


# ---------- glitch removal (values only; timestamps kept) ----------
def remove_glitches(t, y):
    n = len(y)
    if n < 5:
        return t, y
    res = []
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        res.append(y[i] - median(y[lo:hi]))
    sigma = mad_sigma(res, 0.0)
    if sigma <= 0:
        sigma = 0.05
    keep_t, keep_y = [], []
    for i in range(n):
        neigh = [y[j] for d in (-2, -1, 1, 2) if 0 <= (j := i + d) < n]
        if len(neigh) >= 3:
            mn = median(neigh)
            spread = max(neigh) - min(neigh)
            if abs(y[i] - mn) > max(6 * sigma, 0.5) and spread < max(4 * sigma, 0.4):
                continue
        keep_t.append(t[i])
        keep_y.append(y[i])
    return keep_t, keep_y


def rolling_median(y, w=5):
    n = len(y)
    h = w // 2
    return [median(y[max(0, i - h):min(n, i + h + 1)]) for i in range(n)]


# ---------- spike detection ----------
def detect_spike(t, y):
    n = len(y)
    if n < 15:
        return None
    R = rolling_median(y, 5)
    B = median(R)
    p = max(range(n), key=lambda i: R[i])
    Rpeak = R[p]
    if Rpeak - B < 0.35:
        return None
    thr = B + 0.6 * (Rpeak - B)
    a = p
    while a > 0 and R[a - 1] > thr:
        a -= 1
    b = p
    while b < n - 1 and R[b + 1] > thr:
        b += 1
    if b - a + 1 < 4:
        return None
    if t[b] - t[a] < 2.0:
        return None
    if a < 6 or t[a] - t[0] < 10.0:
        return None
    # Need real recovery readings after the peak region.
    if n - 1 - b < 7:
        return None
    # Recovery: from spike start to end must satisfy post-onset minima.
    if t[-1] - t[a] < 14.0:
        return None

    def q75(xs):
        s = sorted(xs)
        return s[min(len(s) - 1, int(0.75 * len(s)))]

    # 75th percentile as the operating level: in bimodal series the spike
    # must exceed the HIGHEST recurring level, and recovery returns to it.
    pre_med = q75(y[:a])
    post_med = q75(y[b + 1:])
    if Rpeak - post_med < 0.3:
        return None
    if post_med - pre_med > 0.5 * (Rpeak - pre_med) or post_med - pre_med > 0.35:
        return None
    elev_thr = pre_med + 0.5 * (Rpeak - pre_med)
    s = a
    while s > 0 and y[s - 1] > elev_thr:
        s -= 1
    first = s
    onset = t[0] if first == 0 else 0.5 * (t[first - 1] + t[first])
    return onset


# ---------- prefix sums ----------
class Prefix:
    def __init__(self, t, y):
        n = len(y)
        self.n = n
        self.S1 = [0.0] * (n + 1)
        self.S2 = [0.0] * (n + 1)
        self.ST = [0.0] * (n + 1)
        self.STT = [0.0] * (n + 1)
        self.STY = [0.0] * (n + 1)
        for i in range(n):
            self.S1[i + 1] = self.S1[i] + y[i]
            self.S2[i + 1] = self.S2[i] + y[i] * y[i]
            self.ST[i + 1] = self.ST[i] + t[i]
            self.STT[i + 1] = self.STT[i] + t[i] * t[i]
            self.STY[i + 1] = self.STY[i] + t[i] * y[i]

    def sse_const(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = self.S1[b] - self.S1[a]
        q = self.S2[b] - self.S2[a]
        return max(q - s * s / m, 0.0)

    def seg_stats(self, a, b):
        m = b - a
        return m, self.S1[b] - self.S1[a], self.S2[b] - self.S2[a]


def best_split(t, y, P):
    """Mean-based Welch t-stat scan. Returns (k, shift, tstat, sigma)."""
    n = len(y)
    best = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0 or t[-1] - t[k] < 14.0:
            continue
        n1, s1, q1 = P.seg_stats(0, k)
        n2, s2, q2 = P.seg_stats(k, n)
        m1, m2 = s1 / n1, s2 / n2
        v1 = max(q1 / n1 - m1 * m1, 1e-12)
        v2 = max(q2 / n2 - m2 * m2, 1e-12)
        se = math.sqrt(v1 / n1 + v2 / n2)
        if se <= 0:
            continue
        ts = abs(m2 - m1) / se
        if best is None or ts > best[2]:
            sig = math.sqrt((v1 * (n1 - 1) + v2 * (n2 - 1)) / max(n1 + n2 - 2, 1))
            best = (k, m2 - m1, ts, sig)
    return best


def best_step_fit(t, y, P):
    n = len(y)
    best = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0 or t[-1] - t[k] < 14.0:
            continue
        s = P.sse_const(0, k) + P.sse_const(k, n)
        if best is None or s < best[0]:
            best = (s, k)
    return best


def best_rise_fit(t, y, P):
    """Continuous kink model: constant L0 before k, line through L0 at t[k]
    after. Returns (sse, k, slope)."""
    n = len(y)
    best = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0 or t[-1] - t[k] < 14.0:
            continue
        m_pre = k
        L0 = (P.S1[k] - P.S1[0]) / m_pre
        sse_pre = P.sse_const(0, k)
        tk = t[k]
        m = n - k
        ST = P.ST[n] - P.ST[k]
        STT = P.STT[n] - P.STT[k]
        SY = P.S1[n] - P.S1[k]
        STY = P.STY[n] - P.STY[k]
        SYY = P.S2[n] - P.S2[k]
        NUM = STY - tk * SY - L0 * ST + L0 * tk * m
        DEN = STT - 2 * tk * ST + tk * tk * m
        if DEN <= 1e-12:
            continue
        s = NUM / DEN
        base = SYY - 2 * L0 * SY + L0 * L0 * m
        sse_post = max(base - 2 * s * NUM + s * s * DEN, 0.0)
        tot = sse_pre + sse_post
        if best is None or tot < best[0]:
            best = (tot, k, s)
    return best


def transition_width(t, R, k, pre, post):
    """Number of readings for the rolling median to go from pre+0.2*shift
    to pre+0.8*shift. A step transitions within ~1 window; a drift takes
    many."""
    shift = post - pre
    if shift <= 0:
        return None
    lo_thr = pre + 0.2 * shift
    hi_thr = pre + 0.8 * shift
    i1 = None
    for i in range(max(0, k - 5), len(R)):
        if R[i] >= hi_thr:
            i1 = i
            break
    if i1 is None:
        return None
    i0 = i1
    while i0 > 0 and R[i0 - 1] > lo_thr:
        i0 -= 1
    return i1 - i0


def sqrt_kink_onset(t, y):
    """Onset from a continuous kink fit in sqrt space (a compromise
    between log-linear and value-linear rise shapes). Returns onset time
    or None."""
    z = [math.sqrt(math.exp(v)) for v in y]
    n = len(z)
    S1 = [0.0] * (n + 1)
    S2 = [0.0] * (n + 1)
    ST = [0.0] * (n + 1)
    STT = [0.0] * (n + 1)
    STY = [0.0] * (n + 1)
    for i in range(n):
        S1[i + 1] = S1[i] + z[i]
        S2[i + 1] = S2[i] + z[i] * z[i]
        ST[i + 1] = ST[i] + t[i]
        STT[i + 1] = STT[i] + t[i] * t[i]
        STY[i + 1] = STY[i] + t[i] * z[i]
    best = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0 or t[-1] - t[k] < 14.0:
            continue
        L0 = S1[k] / k
        sse_pre = max(S2[k] - 2 * L0 * S1[k] + L0 * L0 * k, 0.0)
        tk = t[k]
        m = n - k
        sST = ST[n] - ST[k]
        sSTT = STT[n] - STT[k]
        sSY = S1[n] - S1[k]
        sSTY = STY[n] - STY[k]
        sSYY = S2[n] - S2[k]
        NUM = sSTY - tk * sSY - L0 * sST + L0 * tk * m
        DEN = sSTT - 2 * tk * sST + tk * tk * m
        if DEN <= 1e-12:
            continue
        s = NUM / DEN
        base = sSYY - 2 * L0 * sSY + L0 * L0 * m
        sse_post = max(base - 2 * s * NUM + s * s * DEN, 0.0)
        tot = sse_pre + sse_post
        if best is None or tot < best[0]:
            best = (tot, k, s)
    if best is None:
        return None
    kk = best[1]
    return 0.5 * (t[kk - 1] + t[kk])


def post_rises(t, y, k, sigma):
    """True if the post segment (excluding the transition zone) still
    rises significantly -- a two-stage rise masquerading as a step."""
    n = len(y)
    t0 = t[k]
    cut = t0 + 0.2 * (t[-1] - t0)
    idx = [i for i in range(k, n) if t[i] >= cut]
    if len(idx) < 4:
        idx = list(range(k, n))
    ts = [t[i] for i in idx]
    ys = [y[i] for i in idx]
    m = len(ts)
    mt = sum(ts) / m
    my = sum(ys) / m
    den = sum((x - mt) ** 2 for x in ts)
    if den <= 0:
        return False
    slope = sum((ts[i] - mt) * (ys[i] - my) for i in range(m)) / den
    return slope * (ts[-1] - ts[0]) > max(2.5 * sigma, 0.25)


def rule_c_check(tc, yc):
    """True when a clear upward departure exists only at the very end
    (2-5 elevated tail readings, departure midpoint within 7 days of the
    end, not a restart transient or a return to an earlier high regime)."""
    n = len(yc)
    if n < 7:
        return False
    base = median(yc)
    R = rolling_median(yc, 5)
    res = [yc[i] - R[i] for i in range(n)]
    sigma = mad_sigma(res, 0.0)
    if sigma <= 0:
        sigma = 0.05
    elev_thr = base + max(3 * sigma, 0.3)
    j = n - 1
    while j >= 0 and yc[j] > elev_thr:
        j -= 1
    tail = n - 1 - j
    if tail < 2 or tail > 5:
        return False
    first_tail_t = tc[j + 1]
    last_pre_t = tc[j]
    last_t = tc[-1]
    if last_t - 0.5 * (last_pre_t + first_tail_t) >= 7.0:
        return False
    tail_med = median(yc[j + 1:])
    earlier = [yc[i] for i in range(0, j + 1) if yc[i] > elev_thr]
    if earlier and abs(median(earlier) - tail_med) < max(2 * sigma, 0.2):
        return False
    return True


def classify(t, v):
    """Return (label, onset_time). onset_time is None for no_change and
    insufficient_data."""
    active = detect_active(t, v)
    ta = [t[i] for i in range(len(t)) if active[i]]
    va = [v[i] for i in range(len(t)) if active[i]]
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    y = [math.log(x) for x in va]
    tc, yc = remove_glitches(ta, y)
    sp = detect_spike(tc, yc)
    if sp is not None:
        return "spike_recovery", sp
    P = Prefix(tc, yc)
    n = len(yc)
    null_sse = P.sse_const(0, n)
    bs = best_split(tc, yc, P)
    R = rolling_median(yc, 5)
    step_ok = False
    step_k = None
    step_onset = None
    if bs is not None:
        k, shift, tstat, sigma = bs
        if shift > 0 and tstat > 8.0 and shift > 0.12:
            pre = median(yc[:k])
            post = median(yc[k:])
            w = transition_width(tc, R, k, pre, post)
            if w is not None and w < 10:
                step_ok = True
                step_k = k
                step_onset = 0.5 * (tc[k - 1] + tc[k])
    # Rise model.
    br = best_rise_fit(tc, yc, P)
    rise_ok = False
    rise_onset = None
    if br is not None:
        rsse, rk, slope = br
        total_rise = median(yc[int(0.8 * n):]) - median(yc[:max(1, int(0.2 * n))])
        if rsse < 0.6 * null_sse and total_rise > 0.5 and slope > 0:
            rise_ok = True
            rise_onset = 0.5 * (tc[rk - 1] + tc[rk])
    if step_ok and rise_ok:
        # Compare SSEs; the rise has 1 extra parameter, so it needs to be
        # clearly better.
        bsse = best_step_fit(tc, yc, P)[0]
        if br[0] < bsse * 0.95:
            return "sustained_rise", sqrt_kink_onset(tc, yc) or rise_onset
        return "step_stable", step_onset
    if step_ok:
        # Two-stage rise guard: post segment still rising -> it is a rise.
        if post_rises(tc, yc, step_k, bs[3]):
            return "sustained_rise", sqrt_kink_onset(tc, yc) or step_onset
        return "step_stable", step_onset
    if rise_ok:
        return "sustained_rise", sqrt_kink_onset(tc, yc) or rise_onset
    if rule_c_check(tc, yc):
        return "insufficient_data", None
    return "no_change", None


def process_case(data):
    """Classify one parsed input object; returns the output dict."""
    ts = data.get("timestamps")
    vs = data.get("values")
    if not isinstance(ts, list) or not isinstance(vs, list):
        return {"label": "insufficient_data", "onset_time": None}
    pairs = []
    for t, v in zip(ts, vs):
        try:
            tf = float(t)
            vf = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(tf) and math.isfinite(vf) and vf > 0:
            pairs.append((tf, vf))
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    # Sort by time (inputs are strictly increasing per spec; sorting is a
    # no-op there and guards against any out-of-order delivery).
    pairs.sort(key=lambda p: p[0])
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    label, onset = classify(t, v)
    if onset is not None:
        # Onset must lie inside the input time range; round to 6 decimals
        # for a stable, clean output (tolerance is 4 days, so this loses
        # nothing and keeps the JSON line byte-stable).
        onset = round(min(max(onset, t[0]), t[-1]), 6)
        if not math.isfinite(onset):
            onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir))
    inputs = [nm for nm in names if nm.endswith(".in")]
    if not inputs:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    for nm in inputs:
        stem = nm[:-3]
        with open(os.path.join(in_dir, nm), "r", encoding="utf-8") as fh:
            line = fh.readline()
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            data = {}
        result = process_case(data)
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
