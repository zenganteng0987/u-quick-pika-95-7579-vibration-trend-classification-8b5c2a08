"""Vibration trend classification and onset estimation.

Reads every ``.in`` file in MAKEFUN_INPUT_DIR (default ``/input``). Each file
holds one JSON object with ``timestamps`` and ``values`` (equal length, 4 to
30000 entries; times are elapsed days, strictly increasing; values are
positive amplitudes). For each case the program writes a ``.out`` file with
the same stem into MAKEFUN_OUTPUT_DIR (default ``/output``) containing one
JSON line with exactly two keys: ``label`` and ``onset_time``.

Labels: ``sustained_rise``, ``step_stable``, ``spike_recovery``,
``no_change`` and ``insufficient_data``. ``onset_time`` is a finite number
inside the input time range for the three change labels, and ``null``
otherwise.

Method, in order:
  1. Split off low floor readings (inactive periods log a low floor level)
     with a two-cluster split on the log values. The split only fires when
     the low cluster sits far below the active level and its largest value
     is small in absolute terms, so a real step or rise is never mistaken
     for a floor.
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means ``insufficient_data`` whatever the shape.
  3. A multi-reading, multi-day elevation that clearly peaks and then
     returns to the earlier baseline is a ``spike_recovery``. A short
     restart transient after a long gap is not a spike.
  4. Change-point scan on the median-filtered (window 5) active series.
     Prefix sums make the scan linear time. Two least-squares models are
     compared: constant-then-constant (step) and constant-then-anchored
     rising line (rise). A change needs a relative SSE improvement of at
     least 0.20, a step needs post/pre >= 1.15, a rise needs its fitted
     end value >= 1.5x the pre level and must keep gaining in the last
     third of the post segment (a ramp that levels off is a step, not a
     rise).
  5. Onset: for a step, the midpoint of the gap between the last pre
     reading and the first post reading. For a rise, walk back from the
     split while the smoothed series stays above 1.15x the pre level,
     then step forward to the first reading that actually clears that
     level (the least-squares split can land a few readings early).
  6. Rule C confirmation: a step or rise only counts when at least 7
     readings at >= 1.08x the pre level span at least 14 days after the
     onset, with at least 6 pre readings spanning at least 10 days;
     otherwise ``insufficient_data``. A flat series is ``no_change``.

Standard library only. Deterministic: no randomness anywhere, so two runs
on the same inputs write identical bytes.
"""

import json
import math
import os
import statistics

# --- tunables ---------------------------------------------------------------
MEDIAN_WINDOW = 5
MIN_ACTIVE_COUNT = 15
MIN_ACTIVE_SPAN_DAYS = 14.0
MIN_PRE_COUNT = 6
MIN_PRE_SPAN_DAYS = 10.0
MIN_POST_COUNT = 7
MIN_POST_SPAN_DAYS = 14.0
MIN_SSE_IMPROVEMENT = 0.20
STEP_LEVEL_RATIO = 1.15
RISE_END_RATIO = 1.5
RISE_ONSET_RATIO = 1.15
RISE_TAIL_GAIN_RATIO = 0.25
SPIKE_START_RATIO = 1.35
SPIKE_MIN_COUNT = 5
SPIKE_MIN_SPAN_DAYS = 2.5
SPIKE_PEAK_RATIO = 1.5
SPIKE_RECOVERY_RATIO = 1.3
CONFIRM_ELEVATION_RATIO = 1.08
CONFIRM_MIN_COUNT = 7
CONFIRM_MIN_SPAN_DAYS = 14.0
FLOOR_MEDIAN_RATIO = 0.5
FLOOR_GAP_RATIO = 1.5
FLOOR_MAX_VALUE = 0.25


# --- small helpers ----------------------------------------------------------
def _mid(values):
    """Median of a non-empty list."""
    return statistics.median(values)


def _median_filter(values, width=MEDIAN_WINDOW):
    """Centred running median; edges use the available window."""
    n = len(values)
    half = width // 2
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(_mid(values[lo:hi]))
    return out


# --- floor separation -------------------------------------------------------
def _two_log_clusters(values):
    """1-D 2-means on log values. Returns (low, high, cut) or None.

    ``cut`` is the log-space midpoint between the two centres; values with
    log <= cut belong to the low cluster.
    """
    logs = [math.log(v) for v in values]
    low_end, high_end = min(logs), max(logs)
    if high_end - low_end < 1e-9:
        return None
    centre_lo, centre_hi = low_end, high_end
    for _ in range(100):
        sum_lo = sum_hi = 0.0
        count_lo = count_hi = 0
        for x in logs:
            if abs(x - centre_lo) <= abs(x - centre_hi):
                sum_lo += x
                count_lo += 1
            else:
                sum_hi += x
                count_hi += 1
        if count_lo == 0 or count_hi == 0:
            return None
        new_lo, new_hi = sum_lo / count_lo, sum_hi / count_hi
        if abs(new_lo - centre_lo) < 1e-12 and abs(new_hi - centre_hi) < 1e-12:
            break
        centre_lo, centre_hi = new_lo, new_hi
    cut = (centre_lo + centre_hi) / 2.0
    low = [v for v in values if math.log(v) <= cut]
    high = [v for v in values if math.log(v) > cut]
    if not low or not high:
        return None
    return low, high, cut


def separate_floor(times, values):
    """Return (active_times, active_values, floor_was_split).

    Zero values are floor readings by definition. Positive values are
    split by the two-cluster rule; the split only fires when the low
    cluster is far below the active level (median ratio under 0.5 and a
    gap of at least 1.5x between the clusters) and its largest value is
    small (<= 0.25). That last condition keeps a genuine abrupt step
    (whose lower level is a real baseline, not a floor) intact.
    """
    positives = [v for v in values if v > 0]
    split_at = None
    if len(positives) >= 4:
        found = _two_log_clusters(positives)
        if found is not None:
            low, high, cut = found
            if (_mid(low) < FLOOR_MEDIAN_RATIO * _mid(high)
                    and min(high) >= FLOOR_GAP_RATIO * max(low)
                    and max(low) <= FLOOR_MAX_VALUE):
                split_at = cut
    active_t, active_v = [], []
    for t, v in zip(times, values):
        if v <= 0:
            continue
        if split_at is not None and math.log(v) <= split_at:
            continue
        active_t.append(t)
        active_v.append(v)
    return active_t, active_v, split_at is not None


# --- spike detection --------------------------------------------------------
def find_spike_onset(times, smooth, raw):
    """Return the onset time of a spike that recovers, else None.

    Works on the median-filtered active series. A candidate run is a
    stretch of at least 5 smoothed readings spanning at least 2.5 days
    above 1.35x the local baseline, with a peak of at least 1.5x and a
    post-run median back within 1.3x of the baseline. Runs starting
    before 6 readings of history exist are ignored, so a short restart
    transient after a long gap never counts as a spike. The onset is the
    first raw reading that clears the threshold.
    """
    n = len(smooth)
    if n < 12:
        return None
    early_base = _mid(smooth[:10])
    if early_base <= 0:
        return None
    start_level = SPIKE_START_RATIO * early_base
    i = 0
    while i < n:
        if smooth[i] < start_level or i < 6:
            i += 1
            continue
        j = i
        while j < n and smooth[j] >= start_level:
            j += 1
        before = smooth[max(0, i - 10):i]
        if len(before) < 6:
            i = j
            continue
        base = _mid(before)
        local_level = SPIKE_START_RATIO * base
        if smooth[i] < local_level:
            i = j
            continue
        k = i
        while k < n and smooth[k] >= local_level:
            k += 1
        run_count = k - i
        run_span = times[k - 1] - times[i]
        peak = max(smooth[i:k])
        after = smooth[k:]
        recovered = (len(after) >= 3
                     and _mid(after) <= SPIKE_RECOVERY_RATIO * base)
        if (run_count >= SPIKE_MIN_COUNT
                and run_span >= SPIKE_MIN_SPAN_DAYS
                and peak >= SPIKE_PEAK_RATIO * base
                and recovered):
            onset = None
            for m in range(max(0, i - 2), n):
                if raw[m] >= local_level:
                    onset = times[m]
                    break
            if onset is None:
                onset = times[i]
            post = [m for m in range(n) if times[m] >= onset]
            if (len(post) >= MIN_POST_COUNT
                    and times[post[-1]] - times[post[0]] >= MIN_POST_SPAN_DAYS):
                return onset
        i = j
    return None


# --- change-point scan ------------------------------------------------------
def scan_change_point(times, smooth):
    """Least-squares scan. Returns (flat_sse, best_step, best_rise) or None.

    best_step is (sse, split_index, pre_mean); best_rise is
    (sse, split_index, pre_mean, slope, fitted_end_value). Both SSEs are
    computed in O(1) per split from prefix sums of t, t^2, y, y^2 and t*y.
    """
    n = len(smooth)
    pre_t = [0.0] * (n + 1)
    pre_tt = [0.0] * (n + 1)
    pre_y = [0.0] * (n + 1)
    pre_yy = [0.0] * (n + 1)
    pre_ty = [0.0] * (n + 1)
    for j in range(n):
        t = times[j]
        y = smooth[j]
        pre_t[j + 1] = pre_t[j] + t
        pre_tt[j + 1] = pre_tt[j] + t * t
        pre_y[j + 1] = pre_y[j] + y
        pre_yy[j + 1] = pre_yy[j] + y * y
        pre_ty[j + 1] = pre_ty[j] + t * y

    def constant_sse(a, b):
        """SSE of the best constant fit on smooth[a:b]."""
        m = b - a
        if m <= 0:
            return 0.0
        s = pre_y[b] - pre_y[a]
        s2 = pre_yy[b] - pre_yy[a]
        return s2 - s * s / m

    flat_sse = pre_yy[n] - pre_y[n] * pre_y[n] / n
    if flat_sse <= 1e-12:
        return None
    best_step = None
    best_rise = None
    for k in range(MIN_PRE_COUNT, n - MIN_POST_COUNT + 1):
        post_count = n - k
        pre_mean = pre_y[k] / k
        step_sse = constant_sse(0, k) + constant_sse(k, n)
        if best_step is None or step_sse < best_step[0]:
            best_step = (step_sse, k, pre_mean)
        # Anchored rising line: passes through (times[k], pre_mean), slope >= 0.
        sum_t = pre_t[n] - pre_t[k]
        sum_tt = pre_tt[n] - pre_tt[k]
        sum_y = pre_y[n] - pre_y[k]
        sum_yy = pre_yy[n] - pre_yy[k]
        sum_ty = pre_ty[n] - pre_ty[k]
        t0 = times[k]
        a_term = sum_t - post_count * t0
        b_term = sum_tt - 2 * t0 * sum_t + post_count * t0 * t0
        c_term = sum_ty - t0 * sum_y - pre_mean * a_term
        slope = (c_term / b_term) if b_term > 0 else 0.0
        if slope < 0:
            slope = 0.0
        rise_sse = (constant_sse(0, k)
                    + (sum_yy - 2 * pre_mean * sum_y
                       + post_count * pre_mean * pre_mean
                       - 2 * slope * c_term + slope * slope * b_term))
        if best_rise is None or rise_sse < best_rise[0]:
            end_value = pre_mean + slope * (times[-1] - t0)
            best_rise = (rise_sse, k, pre_mean, slope, end_value)
    return flat_sse, best_step, best_rise


def _keeps_rising(times, smooth, k):
    """True when the post segment keeps gaining in its last third.

    A rise that levels off into a plateau is a step with a finite ramp,
    not a sustained rise: compare the median gains of the three thirds
    of the post segment. The thirds are cut by time span, not by reading
    count, so uneven sampling and long gaps cannot skew the split.
    """
    post_t = times[k:]
    post_v = smooth[k:]
    m = len(post_v)
    if m < 9:
        return True
    start, end = post_t[0], post_t[-1]
    span = end - start
    if span <= 0:
        return True
    cut1 = start + span / 3.0
    cut2 = start + 2.0 * span / 3.0
    thirds = [[], [], []]
    for t, v in zip(post_t, post_v):
        if t < cut1:
            thirds[0].append(v)
        elif t < cut2:
            thirds[1].append(v)
        else:
            thirds[2].append(v)
    if not thirds[0] or not thirds[1] or not thirds[2]:
        return True
    first_gain = _mid(thirds[1]) - _mid(thirds[0])
    last_gain = _mid(thirds[2]) - _mid(thirds[1])
    if first_gain <= 0:
        return True
    return last_gain >= RISE_TAIL_GAIN_RATIO * first_gain


# --- rule C confirmation -----------------------------------------------------
def confirm_change(times, raw, onset, pre_level):
    """Rule C: the change must be backed by enough elevated readings."""
    before = [i for i, t in enumerate(times) if t < onset]
    after = [i for i, t in enumerate(times) if t >= onset]
    if len(before) < MIN_PRE_COUNT or len(after) < MIN_POST_COUNT:
        return False
    if times[before[-1]] - times[before[0]] < MIN_PRE_SPAN_DAYS:
        return False
    if times[after[-1]] - times[after[0]] < MIN_POST_SPAN_DAYS:
        return False
    elevated = [times[i] for i in after
                if raw[i] >= CONFIRM_ELEVATION_RATIO * pre_level]
    if len(elevated) < CONFIRM_MIN_COUNT:
        return False
    if elevated[-1] - elevated[0] < CONFIRM_MIN_SPAN_DAYS:
        return False
    return True


# --- top-level classification -----------------------------------------------
def classify_series(times, values):
    """Return (label, onset_time) for one case."""
    active_t, active_v, _ = separate_floor(times, values)
    n = len(active_t)
    if n == 0:
        return "insufficient_data", None
    # Rules A/B first.
    if n < MIN_ACTIVE_COUNT or active_t[-1] - active_t[0] < MIN_ACTIVE_SPAN_DAYS:
        return "insufficient_data", None
    smooth = _median_filter(active_v)

    spike_onset = find_spike_onset(active_t, smooth, active_v)
    if spike_onset is not None:
        return "spike_recovery", spike_onset

    scanned = scan_change_point(active_t, smooth)
    if scanned is None:
        return "no_change", None
    flat_sse, best_step, best_rise = scanned
    candidates = []
    if best_step is not None:
        sse, k, pre_mean = best_step
        if (flat_sse - sse) / flat_sse >= MIN_SSE_IMPROVEMENT:
            post_level = _mid(smooth[k:])
            pre_level = _mid(smooth[:k])
            if post_level > pre_level and post_level >= STEP_LEVEL_RATIO * pre_level:
                candidates.append((sse, "step_stable", k, pre_mean))
    if best_rise is not None:
        sse, k, pre_mean, slope, end_value = best_rise
        if (flat_sse - sse) / flat_sse >= MIN_SSE_IMPROVEMENT:
            pre_level = _mid(smooth[:k])
            if (slope > 0 and end_value >= RISE_END_RATIO * pre_level
                    and _keeps_rising(active_t, smooth, k)):
                candidates.append((sse, "sustained_rise", k, pre_mean))
    if not candidates:
        return "no_change", None
    candidates.sort(key=lambda c: c[0])
    _, kind, k, pre_mean = candidates[0]
    if kind == "step_stable":
        onset = (active_t[k - 1] + active_t[k]) / 2.0
    else:
        threshold = RISE_ONSET_RATIO * pre_mean
        j = k
        while j > 0 and smooth[j - 1] > threshold:
            j -= 1
        while j < n and smooth[j] <= threshold:
            j += 1
        onset = active_t[j] if j < n else active_t[k]
    if not confirm_change(active_t, active_v, onset, pre_mean):
        return "insufficient_data", None
    return kind, onset


# --- entry point ------------------------------------------------------------
def process_case(case):
    """Classify one parsed input dict; never raises."""
    try:
        times = case["timestamps"]
        values = case["values"]
        label, onset = classify_series(times, values)
    except Exception:
        label, onset = "insufficient_data", None
    return {"label": label, "onset_time": onset}


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(
        name for name in os.listdir(input_dir) if name.endswith(".in")
    )
    for name in names:
        stem = name[:-3]
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                case = json.load(fh)
            result = process_case(case)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
