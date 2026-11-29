"""Vibration trend classification and onset estimation.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input): one JSON line
with "timestamps" and "values". Writes one JSON line per case to the
matching .out file in MAKEFUN_OUTPUT_DIR (default /output) with exactly
the keys "label" and "onset_time".

Method (from the brief, no external data):
- Split readings into active vs low floor readings with a two-cluster
  split on the value distribution; floor readings carry no trend.
- Rules A/B first: fewer than 15 active readings, or an active span
  under 14 days, is insufficient_data whatever the shape.
- A spike is a multi-reading, multi-day elevation that recovers to the
  earlier baseline; a brief restart transient is not one.
- Otherwise a change-point search on the values (constant vs constant,
  constant vs rising line, both by least squares with prefix sums) finds
  a step or a sustained rise; a flat series is no_change. A detected
  change that cannot meet the confirmation counts/spans is
  insufficient_data.
"""

import json
import math
import os

# --- tunables (variant V1) ---
MEDWIN = 5            # median-filter window on active values
IMP_MIN = 0.20        # min relative SSE improvement for a change
STEP_RATIO = 1.15     # min post/pre level ratio for a step
RISE_END = 1.5        # min end/start ratio of the rising line
SPIKE_RATIO = 1.35    # elevation ratio that starts a spike run
SPIKE_MIN_N = 5       # min readings in a spike run
SPIKE_MIN_SPAN = 2.5  # min days a spike run spans
SPIKE_PEAK = 1.5      # min peak/baseline ratio of a spike
SPIKE_REC = 1.3       # recovery must return within this x baseline
RISE_WALK = 1.15      # walk the rise onset back to the first reading
                      # whose smoothed value stays above this x pre-level


def rise_onset(ts, sv, kc, c1):
    """Onset of a sustained rise: walk back from the change-point split
    while the smoothed series stays above RISE_WALK x the pre-level.
    The split itself lands where the rise is already steep; the walk
    back finds where it first left the baseline. Returns the index."""
    thr = RISE_WALK * c1
    i = kc
    while i > 6 and sv[i - 1] >= thr:
        i -= 1
    return i


def confirmed_change(ts, sv, onset_idx, pre_level):
    """Rule C / confirmation for a step or rise: the departure must be
    carried by at least 7 elevated readings spanning at least 14 days.
    A tail-only elevation (a few high readings at the very end) is not
    a confirmed change, whatever the split search said.

    The 1.08x bar sits below the smallest step the detector accepts
    (1.15x), so genuine post-onset readings count while flat readings
    (1.00x) do not."""
    thr = 1.08 * pre_level
    elev = [i for i in range(onset_idx, len(ts)) if sv[i] >= thr]
    if len(elev) < 7:
        return False
    return ts[-1] - ts[elev[0]] >= 14.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def medfilt(xs, w):
    n = len(xs)
    h = w // 2
    out = []
    for i in range(n):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > n:
            hi = n
        out.append(median(xs[lo:hi]))
    return out


def dbg(msg):
    if os.environ.get("DEBUG"):
        print(msg, file=os.sys.stderr)


def active_readings(t, v):
    """Return (times, values) of active readings; floor readings dropped.

    A floor cluster exists only when the lowest readings form a tight
    band far below the active level: in a rising series the lowest
    readings are the early baseline, not a floor, and their band is
    wide, so they stay active.
    """
    n = len(v)
    s = sorted(v)
    k_lo = max(1, n // 10)
    k_hi = max(1, n // 4)
    lo_vals = s[:k_lo]
    floor_c = median(lo_vals)
    act_c = median(s[-k_hi:])
    tight = (max(lo_vals) - min(lo_vals)) <= max(floor_c, 0.05 * act_c)
    if tight and act_c > 4.0 * max(floor_c, 1e-9) \
            and floor_c < 0.5 * act_c:
        if floor_c > 0:
            thr = math.sqrt(floor_c * act_c)
        else:
            thr = 0.2 * act_c
        pairs = [(ti, vi) for ti, vi in zip(t, v) if vi > thr]
    else:
        pairs = list(zip(t, v))
    if not pairs:
        return [], []
    at = [p[0] for p in pairs]
    av = [p[1] for p in pairs]
    return at, av


def find_spike(at, av, b0):
    """First shape-valid spike run, or None.

    Returns (onset_time, confirmed) where confirmed means the post-onset
    group meets the confirmation counts/spans.
    """
    thr = SPIKE_RATIO * b0
    n = len(av)
    i = 0
    while i < n:
        if av[i] < thr:
            i += 1
            continue
        above = []
        gap = 0
        j = i
        while j < n:
            if av[j] >= thr:
                above.append(j)
                gap = 0
            else:
                gap += 1
                if gap >= 3:
                    break
            j += 1
        if len(above) >= SPIKE_MIN_N:
            t0 = at[above[0]]
            t1 = at[above[-1]]
            peak = max(av[a] for a in above)
            pre_n = above[0]
            pre_span = t0 - at[0] if pre_n > 0 else 0.0
            # a run starting right after a long inactive gap is a restart
            # transient, not a spike, unless it lasts a while
            follows_gap = False
            if above[0] > 0:
                g = t0 - at[above[0] - 1]
                follows_gap = g >= 7.0 and (t1 - t0) < 5.0
            post = av[above[-1] + 1:][:15]
            rec_ok = len(post) >= 5 and median(post) <= SPIKE_REC * b0
            dbg("spike candidate t=%.2f n=%d span=%.2f peak/b0=%.2f "
                "pre_n=%d pre_span=%.1f gap=%s rec=%s" % (
                    t0, len(above), t1 - t0, peak / b0,
                    pre_n, pre_span, follows_gap, rec_ok))
            if (t1 - t0) >= SPIKE_MIN_SPAN and peak >= SPIKE_PEAK * b0 \
                    and pre_n >= 6 and pre_span >= 10.0 \
                    and not follows_gap and rec_ok:
                post_n = n - above[0]
                post_span = at[-1] - t0
                return (t0, post_n >= 7 and post_span >= 14.0)
        i = above[-1] + 1 if above else j + 1
    return None


def seg_sse(py, py2, a, b):
    m = b - a
    if m <= 0:
        return 0.0
    s = py[b] - py[a]
    s2 = py2[b] - py2[a]
    return s2 - s * s / m


def anchored_line_sse(pt, pt2, pty, py, py2, a, b, tk, c1):
    """SSE of a line through (tk, c1) fitted to (t[a:b], y[a:b])."""
    m = b - a
    if m <= 0:
        return 0.0
    st = pt[b] - pt[a]
    st2 = pt2[b] - pt2[a]
    sty = pty[b] - pty[a]
    sy = py[b] - py[a]
    sy2 = py2[b] - py2[a]
    # u = t - tk, w = y - c1; slope = sum(u*w)/sum(u*u)
    sum_uw = sty - c1 * st - tk * sy + c1 * tk * m
    sum_uu = st2 - 2.0 * tk * st + m * tk * tk
    sum_ww = sy2 - 2.0 * c1 * sy + m * c1 * c1
    if sum_uu <= 1e-12:
        return sum_ww
    return sum_ww - sum_uw * sum_uw / sum_uu


def anchored_line_slope(pt, pt2, pty, py, a, b, tk, c1):
    """Slope of the line through (tk, c1) fitted to (t[a:b], y[a:b])."""
    m = b - a
    if m <= 0:
        return 0.0
    st = pt[b] - pt[a]
    st2 = pt2[b] - pt2[a]
    sty = pty[b] - pty[a]
    sy = py[b] - py[a]
    sum_uw = sty - c1 * st - tk * sy + c1 * tk * m
    sum_uu = st2 - 2.0 * tk * st + m * tk * tk
    if sum_uu <= 1e-12:
        return 0.0
    return sum_uw / sum_uu


def classify(t, v):
    at, av = active_readings(t, v)
    n = len(av)
    if n < 15:
        return "insufficient_data", None
    span = at[-1] - at[0]
    if span < 14.0:
        return "insufficient_data", None

    # baseline: median of active values over the first 40% of the span
    cut = at[0] + 0.4 * span
    early = [x for ti, x in zip(at, av) if ti <= cut]
    b0 = median(early) if early else median(av)
    if b0 <= 0:
        b0 = median(av)
    dbg("n_active=%d span=%.1f b0=%.4g" % (n, span, b0))

    sp = find_spike(at, av, b0)
    if sp is not None:
        onset, confirmed = sp
        if confirmed:
            return "spike_recovery", onset
        return "insufficient_data", None

    # change-point search on median-filtered values (value space: the
    # rise is linear in value, so a log fit misplaces its onset)
    sv = medfilt(av, MEDWIN)
    ys = sv
    ts = at
    py = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        py[i + 1] = py[i] + ys[i]
        py2[i + 1] = py2[i] + ys[i] * ys[i]
        pt[i + 1] = pt[i] + ts[i]
        pt2[i + 1] = pt2[i] + ts[i] * ts[i]
        pty[i + 1] = pty[i] + ts[i] * ys[i]
    sse_a = seg_sse(py, py2, 0, n)
    if sse_a <= 0:
        return "no_change", None

    best_b = None
    best_c = None
    for k in range(n):
        if k < 6 or (n - k) < 7:
            continue
        if ts[k - 1] - ts[0] < 10.0 or ts[-1] - ts[k] < 14.0:
            continue
        sb = seg_sse(py, py2, 0, k) + seg_sse(py, py2, k, n)
        if best_b is None or sb < best_b[0]:
            best_b = (sb, k)
        # anchored rise: constant before k, line through (t[k], pre mean)
        c1 = (py[k] - py[0]) / k
        sc = (seg_sse(py, py2, 0, k)
              + anchored_line_sse(pt, pt2, pty, py, py2, k, n, ts[k], c1))
        if best_c is None or sc < best_c[0]:
            best_c = (sc, k)
    if best_b is None:
        return "insufficient_data", None

    imp_b = (sse_a - best_b[0]) / sse_a
    imp_c = (sse_a - best_c[0]) / sse_a
    kb = best_b[1]
    kc = best_c[1]
    mean_pre = (py[kb] - py[0]) / kb
    mean_post = (py[n] - py[kb]) / (n - kb)
    ratio_b = mean_post / mean_pre if mean_pre > 0 else 0.0
    c1c = (py[kc] - py[0]) / kc
    slope_c = anchored_line_slope(pt, pt2, pty, py, kc, n, ts[kc], c1c)
    line_end = c1c + slope_c * (ts[-1] - ts[kc])
    if c1c > 0 and slope_c > 0:
        ratio_r = line_end / c1c
    else:
        ratio_r = 0.0
    dbg("k_b=%d t=%.2f ratio_b=%.3f imp_b=%.3f | k_c=%d t=%.2f "
        "ratio_r=%.3f imp_c=%.3f" % (
            kb, ts[kb], ratio_b, imp_b, kc, ts[kc], ratio_r, imp_c))

    if imp_c >= IMP_MIN and ratio_r >= RISE_END and imp_c >= imp_b * 1.05:
        oi = rise_onset(ts, sv, kc, c1c)
        if confirmed_change(ts, sv, oi, c1c):
            return "sustained_rise", ts[oi]
        return "insufficient_data", None
    if imp_b >= IMP_MIN and ratio_b >= STEP_RATIO:
        if confirmed_change(ts, sv, kb, mean_pre):
            return "step_stable", ts[kb]
        return "insufficient_data", None
    if imp_c >= IMP_MIN and ratio_r >= RISE_END:
        oi = rise_onset(ts, sv, kc, c1c)
        if confirmed_change(ts, sv, oi, c1c):
            return "sustained_rise", ts[oi]
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        t = data["timestamps"]
        v = data["values"]
        label, onset = classify(t, v)
        if onset is not None:
            onset = round(min(max(onset, t[0]), t[-1]), 4)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
