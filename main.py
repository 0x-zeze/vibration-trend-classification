import bisect
import json
import math
import os
from statistics import median


def quantile(sxs, q):
    n = len(sxs)
    if n == 1:
        return sxs[0]
    p = q * (n - 1)
    i = int(p)
    if i >= n - 1:
        return sxs[-1]
    return sxs[i] + (p - i) * (sxs[i + 1] - sxs[i])


def mad_sigma(xs, med=None):
    if len(xs) < 2:
        return 0.0
    m = median(xs) if med is None else med
    return 1.4826 * median([abs(x - m) for x in xs])


def find_active_mask(ts, vs):
    n = len(vs)
    lv = [math.log(v) for v in vs]
    slv = sorted(lv)
    if slv[-1] - slv[0] < 1.0:
        return [True] * n

    cands = []
    # Top gaps in sorted log-values
    gaps = []
    for k in range(n - 1):
        g = slv[k + 1] - slv[k]
        if g >= 0.32:
            gaps.append((g, 0.5 * (slv[k] + slv[k + 1])))
    gaps.sort(reverse=True)
    for _, thr in gaps[:12]:
        cands.append(thr)

    # Histogram valleys (handles large N with transition points bridging the gap)
    nb = 80
    lo_v, hi_v = slv[0], slv[-1]
    bw = (hi_v - lo_v) / nb
    if bw > 0:
        hist = [0] * nb
        for x in lv:
            b = int((x - lo_v) / bw)
            if b >= nb:
                b = nb - 1
            hist[b] += 1
        sm = [
            (hist[max(0, b - 1)] + 2 * hist[b] + hist[min(nb - 1, b + 1)]) * 0.25
            for b in range(nb)
        ]
        # Prefix/suffix max for left/right peaks
        lmax = [0.0] * nb
        rmax = [0.0] * nb
        cur = 0.0
        for b in range(nb):
            if sm[b] > cur:
                cur = sm[b]
            lmax[b] = cur
        cur = 0.0
        for b in range(nb - 1, -1, -1):
            if sm[b] > cur:
                cur = sm[b]
            rmax[b] = cur
        for b in range(2, nb - 2):
            pk = min(lmax[b - 1], rmax[b + 1])
            if pk > 0 and sm[b] <= sm[b - 1] and sm[b] <= sm[b + 1] and sm[b] <= 0.20 * pk:
                cands.append(lo_v + (b + 0.5) * bw)

    cands.sort()
    uniq = []
    for c in cands:
        if not uniq or c - uniq[-1] > 0.05:
            uniq.append(c)

    best_thr = None
    best_score = -1e18

    for thr in uniq:
        n_lo = bisect.bisect_left(slv, thr)
        n_hi = n - n_lo
        if n_lo == 0 or n_hi == 0:
            continue

        med_L = quantile(slv[:n_lo], 0.5)
        q10_L = quantile(slv[:n_lo], 0.1)
        q90_L = quantile(slv[:n_lo], 0.9)
        q20_H = quantile(slv[n_lo:], 0.2)
        med_H = quantile(slv[n_lo:], 0.5)
        mode_sep = q20_H - med_L
        med_sep = med_H - med_L

        if med_sep < math.log(2.8):
            continue

        gap = slv[n_lo] - slv[n_lo - 1]
        v_lo = bisect.bisect_left(slv, thr - 0.16)
        v_hi = bisect.bisect_right(slv, thr + 0.16)
        valley_frac = (v_hi - v_lo) / n
        if gap < 0.35 and (valley_frac > 0.025 or mode_sep < 1.1):
            continue

        # Temporal analysis
        n_HL = 0
        n_LH = 0
        n_H_upperL = 0
        max_run_H = 0
        cur_run_H = 0
        first_H = -1
        last_H = -1
        upper_L_cut = max(med_L - 0.1, thr - 0.9)
        prev_H = lv[0] >= thr
        if prev_H:
            cur_run_H = 1
            max_run_H = 1
            first_H = 0
            last_H = 0
        for i in range(1, n):
            is_H = lv[i] >= thr
            if is_H:
                cur_run_H += 1
                if cur_run_H > max_run_H:
                    max_run_H = cur_run_H
                if first_H < 0:
                    first_H = i
                last_H = i
                if not prev_H:
                    n_LH += 1
            else:
                cur_run_H = 0
                if prev_H:
                    n_HL += 1
                    if lv[i] >= upper_L_cut:
                        n_H_upperL += 1
            prev_H = is_H

        # Guard against isolated high sensor glitches
        if max_run_H == 1 and (n_hi <= 5 or n_hi < 0.08 * n):
            continue

        span_H = ts[last_H] - ts[first_H] if first_H >= 0 else 0.0
        spread_L = q90_L - q10_L

        accepted = False
        if n_HL == 0:
            # Prefix-only L -> H: require >=15x jump if H is a full >=14d span so large steps (e.g. 10x) aren't stripped
            if mode_sep >= math.log(15.0) and gap >= 0.45:
                accepted = True
            elif (n_hi < 15 or span_H < 14.0) and mode_sep >= math.log(4.0) and gap >= 0.40:
                accepted = True
        elif n_HL == 1 and n_LH == 1 and lv[0] < thr and lv[-1] < thr:
            # L -> H -> L: guard against mistaking a spike_recovery for an active island
            pre_L_end = first_H - 1
            post_L_start = last_H + 1
            pre_n = first_H
            post_n = n - post_L_start
            pre_span = ts[pre_L_end] - ts[0] if pre_n >= 2 else 0.0
            if pre_n >= 6 and pre_span >= 10.0 and post_n >= 3 and (mode_sep < math.log(8.0) or gap < 0.9):
                accepted = False
            elif mode_sep >= math.log(3.0):
                accepted = True
        else:
            # Returning or trailing low floor
            if spread_L > 2.0 and n_H_upperL == 0:
                accepted = False
            elif mode_sep >= math.log(2.8) or (med_sep >= math.log(3.2) and mode_sep >= math.log(2.4)):
                accepted = True

        if not accepted:
            continue

        score = gap + 0.55 * mode_sep - 4.0 * valley_frac - 0.35 * max(0.0, spread_L - 1.2)
        if score > best_score:
            best_score = score
            best_thr = thr

    if best_thr is None:
        return [True] * n

    mask = [x >= best_thr for x in lv]
    # Absorb spin-up / spin-down transition readings immediately adjacent to inactive readings
    h_vals = sorted(lv[i] for i in range(n) if mask[i])
    if len(h_vals) >= 4:
        q15_H = quantile(h_vals, 0.15)
        spin_cut = q15_H - math.log(2.2)
        changed = True
        for _ in range(3):
            if not changed:
                break
            changed = False
            new_mask = list(mask)
            for i in range(n):
                if mask[i] and lv[i] < spin_cut:
                    adj_low = (i > 0 and not mask[i - 1]) or (i + 1 < n and not mask[i + 1])
                    if adj_low:
                        new_mask[i] = False
                        changed = True
            mask = new_mask
    return mask


def remove_glitches(ats, alv):
    m = len(ats)
    if m < 6:
        return list(range(m))
    diffs = [abs(alv[i + 1] - alv[i]) for i in range(m - 1)]
    s_step = max(1.4826 * median(diffs), 0.04)
    thr_in = max(5.5 * s_step, 0.50)
    thr_end = max(6.0 * s_step, 0.55)

    keep = []
    for i in range(m):
        v = alv[i]
        glitch = False
        if 0 < i < m - 1:
            a, b = alv[i - 1], alv[i + 1]
            if v - (a if a > b else b) > thr_in:
                l_med = median(alv[max(0, i - 3) : i])
                r_med = median(alv[i + 1 : min(m, i + 4)])
                if v - max(l_med, r_med) > thr_in:
                    glitch = True
            elif (a if a < b else b) - v > thr_in:
                l_med = median(alv[max(0, i - 3) : i])
                r_med = median(alv[i + 1 : min(m, i + 4)])
                if min(l_med, r_med) - v > thr_in:
                    glitch = True
        elif i == 0:
            d1 = v - alv[1]
            if abs(d1) > thr_end:
                d2 = v - median(alv[1 : min(m, 5)])
                if abs(d2) > thr_end and d1 * d2 > 0:
                    glitch = True
        else:
            d1 = v - alv[-2]
            if abs(d1) > thr_end:
                d2 = v - median(alv[max(0, m - 5) : m - 1])
                if abs(d2) > thr_end and d1 * d2 > 0:
                    glitch = True
        if not glitch:
            keep.append(i)
    return keep if len(keep) >= 6 else list(range(m))


def fit_harmonic(ts, res, period, weights=None):
    w_tot = 0.0
    s_c = s_s = s_cc = s_ss = s_cs = s_cy = s_sy = s_y = 0.0
    omega = 2.0 * math.pi / period
    # Trim extreme residuals for robustness
    med_r = median(res)
    sig_r = max(mad_sigma(res, med_r), 0.02)
    cap = 2.8 * sig_r
    for idx, (t, r) in enumerate(zip(ts, res)):
        if abs(r - med_r) > cap:
            continue
        w = 1.0 if weights is None else weights[idx]
        c = math.cos(omega * t)
        s = math.sin(omega * t)
        w_tot += w
        s_c += w * c
        s_s += w * s
        s_cc += w * c * c
        s_ss += w * s * s
        s_cs += w * c * s
        s_cy += w * c * r
        s_sy += w * s * r
        s_y += w * r
    if w_tot < 8.0:
        return 0.0, 0.0, 0.0
    # Solve 3x3 for (mean, a, b)
    # Center c, s, y
    mc = s_c / w_tot
    ms = s_s / w_tot
    my = s_y / w_tot
    a11 = s_cc - w_tot * mc * mc
    a22 = s_ss - w_tot * ms * ms
    a12 = s_cs - w_tot * mc * ms
    b1 = s_cy - w_tot * mc * my
    b2 = s_sy - w_tot * ms * my
    det = a11 * a22 - a12 * a12
    if det <= 1e-12:
        return 0.0, 0.0, 0.0
    a = (a22 * b1 - a12 * b2) / det
    b = (a11 * b2 - a12 * b1) / det
    # Compute weighted R^2 on trimmed residuals
    ss_tot = 0.0
    ss_res = 0.0
    for idx, (t, r) in enumerate(zip(ts, res)):
        if abs(r - med_r) > cap:
            continue
        w = 1.0 if weights is None else weights[idx]
        pred = my + a * (math.cos(omega * t) - mc) + b * (math.sin(omega * t) - ms)
        ss_tot += w * (r - my) ** 2
        ss_res += w * (r - pred) ** 2
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return a, b, r2


def remove_daily_cycle(cts, clv):
    if len(cts) < 20 or cts[-1] - cts[0] < 5.0:
        return clv
    t0 = cts[0]
    day_groups = {}
    for i, t in enumerate(cts):
        d = int(math.floor(t - t0))
        day_groups.setdefault(d, []).append(i)
    multi_days = [idxs for idxs in day_groups.values() if len(idxs) >= 2]
    if len(multi_days) < 5:
        return clv
    sub_t = []
    sub_r = []
    sub_w = []
    for idxs in multi_days:
        dm = median([clv[i] for i in idxs])
        w = 1.0 / len(idxs)
        for i in idxs:
            sub_t.append(cts[i])
            sub_r.append(clv[i] - dm)
            sub_w.append(w)
    a, b, r2 = fit_harmonic(sub_t, sub_r, 1.0, sub_w)
    if r2 >= 0.25 and math.hypot(a, b) >= 0.04:
        om = 2.0 * math.pi
        return [y - (a * math.cos(om * t) + b * math.sin(om * t)) for t, y in zip(cts, clv)]
    return clv


def build_daily_bins(cts, clv):
    t0 = cts[0]
    bins = {}
    for i, (t, y) in enumerate(zip(cts, clv)):
        b = int(math.floor(t - t0))
        bins.setdefault(b, []).append((t, y, i))
    bt = []
    by = []
    b_lo = []
    b_hi = []
    for b in sorted(bins):
        pts = bins[b]
        bt.append(median([p[0] for p in pts]))
        by.append(median([p[1] for p in pts]))
        b_lo.append(pts[0][2])
        b_hi.append(pts[-1][2])
    return bt, by, b_lo, b_hi


def remove_weekly_cycle(bt, by, cts, clv):
    B = len(bt)
    if B < 21 or bt[-1] - bt[0] < 21.0:
        return by, clv
    # 7-day sliding window median
    res = []
    l = 0
    r = 0
    for k in range(B):
        tk = bt[k]
        while l < B and bt[l] < tk - 3.5:
            l += 1
        while r < B and bt[r] <= tk + 3.5:
            r += 1
        res.append(by[k] - median(by[l:r]))
    a, b, r2 = fit_harmonic(bt, res, 7.0)
    if r2 >= 0.25 and math.hypot(a, b) >= 0.04:
        om = 2.0 * math.pi / 7.0
        by2 = [y - (a * math.cos(om * t) + b * math.sin(om * t)) for t, y in zip(bt, by)]
        clv2 = [y - (a * math.cos(om * t) + b * math.sin(om * t)) for t, y in zip(cts, clv)]
        return by2, clv2
    return by, clv


def lag1_acf_factor(bt, ys, med, sig):
    cap = 3.0 * sig
    e = [max(-cap, min(cap, y - med)) for y in ys]
    num = 0.0
    den = 0.0
    cnt = 0
    for i in range(len(e) - 1):
        if bt[i + 1] - bt[i] <= 3.0:
            num += e[i] * e[i + 1]
            den += 0.5 * (e[i] * e[i] + e[i + 1] * e[i + 1])
            cnt += 1
    if cnt < 5 or den <= 1e-12:
        return 1.0
    rho = max(0.0, min(0.85, num / den))
    return math.sqrt((1.0 + rho) / (1.0 - rho))


def prefix_sums(bt, by):
    B = len(bt)
    st = [0.0] * (B + 1)
    st2 = [0.0] * (B + 1)
    sy = [0.0] * (B + 1)
    sy2 = [0.0] * (B + 1)
    sty = [0.0] * (B + 1)
    for i in range(B):
        t = bt[i]
        y = by[i]
        st[i + 1] = st[i] + t
        st2[i + 1] = st2[i] + t * t
        sy[i + 1] = sy[i] + y
        sy2[i + 1] = sy2[i] + y * y
        sty[i + 1] = sty[i] + t * y
    return st, st2, sy, sy2, sty


def fit_ramp_o1(k0, k1, bt, ps):
    # y(t) = c0 + d * clip((t - t0)/(t1 - t0), 0, 1); k1 == k0 is abrupt step at k0
    st, st2, sy, sy2, sty = ps
    B = len(bt)
    S_y = sy[B]
    S_y2 = sy2[B]
    if k1 <= k0:
        n1 = k0
        n2 = B - k0
        if n1 < 1 or n2 < 1:
            return 1e18, 0.0, 0.0
        c0 = sy[k0] / n1
        c1 = (S_y - sy[k0]) / n2
        d = c1 - c0
        if d <= 0:
            return 1e18, c0, d
        rss = (sy2[k0] - sy[k0] * c0) + ((S_y2 - sy2[k0]) - (S_y - sy[k0]) * c1)
        return max(0.0, rss), c0, d

    t0 = bt[k0]
    t1 = bt[k1]
    L = t1 - t0
    if L <= 1e-9:
        return fit_ramp_o1(k0, k0, bt, ps)
    invL = 1.0 / L
    # Mid segment [k0, k1)
    nm = k1 - k0
    mt = st[k1] - st[k0]
    mt2 = st2[k1] - st2[k0]
    my = sy[k1] - sy[k0]
    mty = sty[k1] - sty[k0]

    sum_p_m = (mt - nm * t0) * invL
    sum_p2_m = (mt2 - 2.0 * t0 * mt + nm * t0 * t0) * invL * invL
    sum_py_m = (mty - t0 * my) * invL

    # Right segment [k1, B): phi = 1
    nr = B - k1
    sum_p = sum_p_m + nr
    sum_p2 = sum_p2_m + nr
    sum_py = sum_py_m + (S_y - sy[k1])

    den = B * sum_p2 - sum_p * sum_p
    if den <= 1e-12:
        return 1e18, 0.0, 0.0
    d = (B * sum_py - sum_p * S_y) / den
    if d <= 0:
        return 1e18, 0.0, d
    c0 = (S_y - d * sum_p) / B
    rss = S_y2 - c0 * S_y - d * sum_py
    return max(0.0, rss), c0, d


def fit_twostage_rise_o1(k0, km, bt, ps):
    # y(t) = c0 + m1 * clip(t - t0, 0, tm - t0) + m2 * max(0, t - tm), with m1 >= 0, m2 >= 0
    st, st2, sy, sy2, sty = ps
    B = len(bt)
    t0 = bt[k0]
    tm = bt[km]
    L1 = tm - t0
    if L1 <= 1e-9 or bt[-1] - tm <= 1e-9:
        return 1e18, 0.0, 0.0, 0.0

    # Segment 1 [k0, km): phi1 = t - t0, phi2 = 0
    n1 = km - k0
    s1_t = st[km] - st[k0]
    s1_t2 = st2[km] - st2[k0]
    s1_y = sy[km] - sy[k0]
    s1_ty = sty[km] - sty[k0]
    p1_1 = s1_t - n1 * t0
    p11_1 = s1_t2 - 2 * t0 * s1_t + n1 * t0 * t0
    p1y_1 = s1_ty - t0 * s1_y

    # Segment 2 [km, B): phi1 = L1, phi2 = t - tm
    n2 = B - km
    s2_t = st[B] - st[km]
    s2_t2 = st2[B] - st2[km]
    s2_y = sy[B] - sy[km]
    s2_ty = sty[B] - sty[km]
    p2_2 = s2_t - n2 * tm
    p22_2 = s2_t2 - 2 * tm * s2_t + n2 * tm * tm
    p2y_2 = s2_ty - tm * s2_y

    # Totals for [1, phi1, phi2]
    A00 = float(B)
    A01 = p1_1 + n2 * L1
    A02 = p2_2
    A11 = p11_1 + n2 * L1 * L1
    A12 = L1 * p2_2
    A22 = p22_2
    B0 = sy[B]
    B1 = p1y_1 + L1 * s2_y
    B2 = p2y_2

    # Solve 3x3 symmetric system via Gaussian elimination
    M = [
        [A00, A01, A02, B0],
        [A01, A11, A12, B1],
        [A02, A12, A22, B2],
    ]
    for col in range(3):
        piv = col
        for r in range(col + 1, 3):
            if abs(M[r][col]) > abs(M[piv][col]):
                piv = r
        if abs(M[piv][col]) < 1e-12:
            return 1e18, 0.0, 0.0, 0.0
        M[col], M[piv] = M[piv], M[col]
        inv = 1.0 / M[col][col]
        for r in range(col + 1, 3):
            f = M[r][col] * inv
            for c in range(col, 4):
                M[r][c] -= f * M[col][c]
    m2 = M[2][3] / M[2][2]
    m1 = (M[1][3] - M[1][2] * m2) / M[1][1]
    c0 = (M[0][3] - M[0][1] * m1 - M[0][2] * m2) / M[0][0]
    if m1 < -1e-9 or m2 <= 0:
        return 1e18, c0, m1, m2
    rss = sy2[B] - (c0 * B0 + m1 * B1 + m2 * B2)
    return max(0.0, rss), c0, max(0.0, m1), m2


def has_regime_match(bt, by, k_lo, k_hi, target_lvl, base_lvl, inactive_before_bin, min_span=4.5, min_bins=4, frac_cut=0.18):
    # Check if a sustained non-restart segment in [k_lo, k_hi) already operated near target_lvl
    length = k_hi - k_lo
    if length < min_bins:
        return False
    elev_cut = base_lvl + 0.65 * (target_lvl - base_lvl)
    hi_cut = target_lvl + 0.45 * max(target_lvl - base_lvl, 0.15)
    near_cnt = 0
    best_span = 0.0
    run_start = -1
    run_cnt = 0
    for k in range(k_lo, k_hi):
        is_restart = inactive_before_bin[k] or (k > 0 and inactive_before_bin[k - 1] and bt[k] - bt[k - 1] <= 2.5)
        if not is_restart and elev_cut <= by[k] <= hi_cut:
            near_cnt += 1
            if run_start < 0:
                run_start = k
                run_cnt = 1
            else:
                run_cnt += 1
            span = bt[k] - bt[run_start]
            if run_cnt >= min_bins and span > best_span:
                best_span = span
        else:
            run_start = -1
            run_cnt = 0
    if near_cnt >= max(min_bins, int(frac_cut * length)):
        return True
    if best_span >= min_span:
        return True
    return False


def has_earlier_regime(bt, by, k_end, target_lvl, base_lvl, inactive_before_bin):
    return has_regime_match(bt, by, 0, k_end, target_lvl, base_lvl, inactive_before_bin, min_span=4.5, min_bins=4, frac_cut=0.18)


def has_other_regime(bt, by, ka, kb, target_lvl, base_lvl, inactive_before_bin):
    if has_regime_match(bt, by, 0, ka, target_lvl, base_lvl, inactive_before_bin, min_span=3.0, min_bins=3, frac_cut=0.18):
        return True
    # Also check for a separate recurring high episode after the spike has returned to baseline
    base_cut = base_lvl + 0.35 * (target_lvl - base_lvl)
    k_after_rec = kb
    while k_after_rec < len(bt) and by[k_after_rec] > base_cut:
        k_after_rec += 1
    # Require at least 2 baseline bins before another high episode counts as a distinct recurrence
    low_seen = 0
    k_scan = k_after_rec
    while k_scan < len(bt) and low_seen < 2:
        if by[k_scan] <= base_cut:
            low_seen += 1
        k_scan += 1
    if low_seen >= 2 and has_regime_match(bt, by, k_scan, len(bt), target_lvl, base_lvl, inactive_before_bin, min_span=2.5, min_bins=3, frac_cut=0.22):
        return True
    return False


def is_restart_transient_spike(cts, clv, act_idx, clean_idx, start_c, end_c, base_lvl):
    # Check if elevated segment [start_c, end_c] begins immediately after an inactive period and decays
    if start_c <= 0:
        return False
    prev_orig = act_idx[clean_idx[start_c - 1]]
    curr_orig = act_idx[clean_idx[start_c]]
    had_floor = (curr_orig - prev_orig) > 1  # Excluded inactive floor readings between them
    dt_before = cts[start_c] - cts[start_c - 1]
    dts = [cts[i + 1] - cts[i] for i in range(len(cts) - 1)]
    med_dt = median(dts) if dts else 1.0
    had_gap = dt_before >= max(2.5, 4.0 * med_dt)
    if not (had_floor or had_gap):
        return False
    seg_t = cts[start_c : end_c + 1]
    seg_y = clv[start_c : end_c + 1]
    dur = seg_t[-1] - seg_t[0]
    if dur > 5.0:
        return False
    # Check if peak is near start (first 35% or first 2 readings) and decays toward end
    pk_i = max(range(len(seg_y)), key=lambda i: seg_y[i])
    pk_val = seg_y[pk_i]
    if pk_i <= max(1, int(0.35 * len(seg_y))) and (seg_t[pk_i] - seg_t[0]) <= 1.5:
        if len(seg_y) >= 2 and seg_y[-1] < pk_val - 0.25 * (pk_val - base_lvl):
            return True
    return False


def check_rule_c(act_idx, clean_idx, ats, cts, clv, bt, by, inactive_before_bin):
    # Rule C: clear upward departure ONLY at the very end, 2 to 5 elevated active readings after excluding glitches,
    # active_ts[-1] - mid(last_pre_active, first_elev_active) < 7.0 days using full active timestamps.
    m = len(cts)
    if m < 10:
        return False
    # Try suffix lengths k in 5, 4, 3, 2 (prefer maximal contiguous elevated suffix)
    # First get pre-tail baseline using everything except last 5 points
    base_bins = by[:-1] if len(by) > 6 else by
    base_med = median(base_bins)
    base_sig = max(mad_sigma(base_bins, base_med), mad_sigma(clv[:-5]), 0.03)

    # Find how many trailing cleaned points are elevated
    elev_thr = base_med + max(0.16, 2.2 * base_sig)
    k = 0
    while k < m and k < 8 and clv[m - 1 - k] >= elev_thr:
        k += 1
    if k < 2 or k > 5:
        return False

    start_c = m - k
    # Recompute pre-tail stats strictly before start_c
    pre_clv = clv[:start_c]
    pre_cts = cts[:start_c]
    if len(pre_clv) < 6 or pre_cts[-1] - pre_cts[0] < 7.0:
        return False
    pre_bt = [bt[j] for j in range(len(bt)) if bt[j] <= pre_cts[-1] + 1e-9]
    pre_by = [by[j] for j in range(len(bt)) if bt[j] <= pre_cts[-1] + 1e-9]
    if len(pre_by) < 4:
        pre_bt, pre_by = pre_cts, pre_clv

    b_pre = median(pre_by)
    s_pre = max(mad_sigma(pre_by, b_pre), mad_sigma(pre_clv), 0.03)
    # Recent pre-tail baseline (last 21 days or last 6 bins)
    rec_by = [y for t, y in zip(pre_bt, pre_by) if t >= pre_cts[-1] - 21.0]
    if len(rec_by) < 4:
        rec_by = pre_by[-min(6, len(pre_by)) :]
    b_rec = median(rec_by)

    tail_y = clv[start_c:]
    med_tail = median(tail_y)
    min_tail = min(tail_y)

    # (1) Exact time criterion using FULL active timestamps before glitch removal
    i_first_elev = clean_idx[start_c]
    if i_first_elev <= 0:
        return False
    mid = 0.5 * (ats[i_first_elev - 1] + ats[i_first_elev])
    if ats[-1] - mid >= 7.0:
        return False

    # (2) Clear upward departure check
    if med_tail - b_pre < max(0.22, 3.0 * s_pre):
        return False
    if med_tail - b_rec < max(0.18, 2.5 * s_pre):
        return False
    if min_tail - b_pre < max(0.14, 2.0 * s_pre):
        return False

    # Guard against heavy-tailed noise (tail must exceed 95th percentile of pre-tail)
    s_pre_clv = sorted(pre_clv)
    q95_pre = quantile(s_pre_clv, 0.95)
    if med_tail < q95_pre + max(0.06, 0.5 * s_pre) and s_pre > 0.10:
        return False

    # (3) Guard against return to an earlier high regime
    k_pre_bins = len(pre_by)
    if has_earlier_regime(pre_bt, pre_by, k_pre_bins, med_tail, b_pre, inactive_before_bin[:k_pre_bins]):
        return False

    # (4) Guard against restart transient at the very end
    prev_orig = act_idx[clean_idx[start_c - 1]]
    curr_orig = act_idx[clean_idx[start_c]]
    had_floor = (curr_orig - prev_orig) > 1
    dts = [pre_cts[i + 1] - pre_cts[i] for i in range(len(pre_cts) - 1)]
    med_dt = median(dts) if dts else 1.0
    had_gap = (cts[start_c] - cts[start_c - 1]) >= max(2.5, 4.0 * med_dt)
    if had_floor or had_gap:
        pk_i = max(range(k), key=lambda i: tail_y[i])
        pk_v = tail_y[pk_i]
        # Decaying after restart -> restart transient
        if pk_i <= 1 and tail_y[-1] < pk_v - 0.20 * (pk_v - b_pre):
            return False
        # Also check if earlier restarts in this series spiked to a similar height
        earlier_restart_highs = [
            pre_by[j] for j in range(k_pre_bins) if inactive_before_bin[j]
        ]
        if earlier_restart_highs and max(earlier_restart_highs) >= b_pre + 0.70 * (med_tail - b_pre):
            return False

    return True


def refine_step_onset(cts, clv, approx_t, c0, c1, window=5.0):
    # Exact 2-level split on cleaned active readings near approx_t
    lo = bisect.bisect_left(cts, approx_t - window)
    hi = bisect.bisect_right(cts, approx_t + window)
    lo = max(1, lo)
    hi = min(len(cts) - 1, hi)
    if lo > hi:
        return approx_t
    # Include a few context points on both sides for scoring
    ctx_lo = max(0, lo - 6)
    ctx_hi = min(len(cts), hi + 6)
    best_j = lo
    best_err = 1e18
    for j in range(lo, hi + 1):
        err = 0.0
        for i in range(ctx_lo, j):
            err += abs(clv[i] - c0)
        for i in range(j, ctx_hi):
            err += abs(clv[i] - c1)
        if err < best_err:
            best_err = err
            best_j = j
    return 0.5 * (cts[best_j - 1] + cts[best_j])


def refine_ramp_or_rise_onset(cts, b_lo, b_hi, bt, k0):
    # Only shift to gap midpoint when departure falls inside a real multi-day gap (>= 2.5d)
    if k0 + 1 < len(bt):
        t_left = cts[b_hi[k0]]
        t_right = cts[b_lo[k0 + 1]]
        if t_right - t_left >= 2.5:
            return 0.5 * (t_left + t_right)
    return bt[k0]


def refine_range(center, lo_b, hi_b, valid_set, radius, stride):
    out = []
    for k in range(max(lo_b, center - radius), min(hi_b, center + radius) + 1, stride):
        if valid_set is None or k in valid_set:
            out.append(k)
    return out


def estimate_rise_onset_k(bt, by, by_lin, scale_lin, valid_k, grid_k, best_rise2_lin):
    # Unified log-space NLL across 4 rise shapes (lin, exp, quad, sqrt) + 2-stage linear,
    # preferring lin unless a curved/2-stage shape reduces log-NLL decisively.
    B = len(bt)
    log_s = math.log(scale_lin)
    if B <= 160:
        base_eval = list(range(B))
    else:
        step = (B - 1) / 159.0
        base_eval = [int(round(g * step)) for g in range(160)]

    t_end = bt[-1]
    valid_set = set(valid_k)
    g_step = max(1, (valid_k[-1] - valid_k[0]) // max(1, len(grid_k) - 1)) if len(grid_k) > 1 else 1

    def make_eval(center=-1):
        if B <= 160 or center < 0:
            idxs = base_eval
        else:
            extra = range(max(0, center - 24), min(B, center + 25))
            idxs = sorted(set(base_eval).union(extra))
        return (
            [bt[i] for i in idxs],
            [by_lin[i] for i in idxs],
            [by[i] - log_s for i in idxs],
            [1.0 / (by_lin[i] * by_lin[i] + 1e-9) for i in idxs],
        )

    t_ev0, yl_ev0, ylog_ev0, w_ev0 = make_eval()

    def score_power(k_list, pwr, t_ev, yl_ev, ylog_ev, w_ev):
        best = (1e18, -1)
        for k0 in k_list:
            t0 = bt[k0]
            L = t_end - t0
            if L <= 1e-9:
                continue
            invL = 1.0 / L
            sw = sp = sp2 = sy = spy = 0.0
            for t, y, w in zip(t_ev, yl_ev, w_ev):
                if t > t0:
                    u = (t - t0) * invL
                    p = u if pwr == 1 else (u * u if pwr == 2 else math.sqrt(u))
                else:
                    p = 0.0
                sw += w
                sp += w * p
                sp2 += w * p * p
                sy += w * y
                spy += w * p * y
            den = sw * sp2 - sp * sp
            if den <= 1e-12:
                continue
            d_w = (sw * spy - sp * sy) / den
            c0_w = (sy - d_w * sp) / sw
            if d_w <= 0 or c0_w <= 1e-6:
                continue
            nll = 0.0
            for t, ylog in zip(t_ev, ylog_ev):
                if t > t0:
                    u = (t - t0) * invL
                    p = u if pwr == 1 else (u * u if pwr == 2 else math.sqrt(u))
                    pred = c0_w + d_w * p
                else:
                    pred = c0_w
                if pred <= 1e-9:
                    nll = 1e18
                    break
                err = ylog - math.log(pred)
                nll += err * err
            if nll < best[0]:
                best = (nll, k0)
        return best

    def score_exp(k_list, t_ev, ylog_ev):
        best = (1e18, -1)
        n_e = len(t_ev)
        for k0 in k_list:
            t0 = bt[k0]
            L = t_end - t0
            if L <= 1e-9:
                continue
            invL = 1.0 / L
            sp = sp2 = sy = spy = sy2 = 0.0
            for t, ylog in zip(t_ev, ylog_ev):
                p = (t - t0) * invL if t > t0 else 0.0
                sp += p
                sp2 += p * p
                sy += ylog
                spy += p * ylog
                sy2 += ylog * ylog
            den = n_e * sp2 - sp * sp
            if den <= 1e-12:
                continue
            d_e = (n_e * spy - sp * sy) / den
            if d_e <= 0:
                continue
            c0_e = (sy - d_e * sp) / n_e
            nll = max(0.0, sy2 - c0_e * sy - d_e * spy)
            if nll < best[0]:
                best = (nll, k0)
        return best

    def refine_shape(fn_coarse, fn_fine):
        nll, rk = fn_coarse(grid_k)
        if rk < 0:
            return nll, rk
        if g_step > 4:
            med_stride = max(1, g_step // 8)
            med_ks = refine_range(rk, 1, B - 2, valid_set, g_step, med_stride)
            if med_ks:
                nll, rk = fn_coarse(med_ks)
        fine_ks = refine_range(rk, 1, B - 2, valid_set, max(5, g_step // 8 + 2), 1)
        if not fine_ks:
            return nll, rk
        # Fine localize with dense evaluation around rk, then re-score on base_eval for fair cross-model comparison
        _, rk_best = fn_fine(fine_ks, rk)
        if rk_best >= 0:
            nll_cmp, _ = fn_coarse([rk_best])
            return nll_cmp, rk_best
        return nll, rk

    nll_lin, k_lin = refine_shape(
        lambda ks: score_power(ks, 1, t_ev0, yl_ev0, ylog_ev0, w_ev0),
        lambda ks, c: score_power(ks, 1, *make_eval(c)),
    )
    nll_quad, k_quad = refine_shape(
        lambda ks: score_power(ks, 2, t_ev0, yl_ev0, ylog_ev0, w_ev0),
        lambda ks, c: score_power(ks, 2, *make_eval(c)),
    )
    nll_sqrt, k_sqrt = refine_shape(
        lambda ks: score_power(ks, 0, t_ev0, yl_ev0, ylog_ev0, w_ev0),
        lambda ks, c: score_power(ks, 0, *make_eval(c)),
    )
    nll_exp, k_exp = refine_shape(
        lambda ks: score_exp(ks, t_ev0, ylog_ev0),
        lambda ks, c: (lambda te, _yl, yle, _w: score_exp(ks, te, yle))(*make_eval(c)),
    )

    # Also score the 2-stage linear rise in log-NLL (with mild BIC factor 1.10 for extra knot)
    nll_r2, k_r2 = 1e18, -1
    if best_rise2_lin[1] >= 0:
        _, rk0, rkm, c0_r, m1_r, m2_r = best_rise2_lin
        if c0_r > 1e-6 and m1_r * (bt[rkm] - bt[rk0]) >= 0.15:
            t0_r, tm_r = bt[rk0], bt[rkm]
            L1 = tm_r - t0_r
            nll_val = 0.0
            ok = True
            for t, ylog in zip(t_ev0, ylog_ev0):
                if t <= t0_r:
                    pred = c0_r
                elif t <= tm_r:
                    pred = c0_r + m1_r * (t - t0_r)
                else:
                    pred = c0_r + m1_r * L1 + m2_r * (t - tm_r)
                if pred <= 1e-9:
                    ok = False
                    break
                err = ylog - math.log(pred)
                nll_val += err * err
            if ok:
                nll_r2, k_r2 = nll_val * 1.10, rk0

    cand_alts = [(nll_exp, k_exp), (nll_sqrt, k_sqrt), (nll_r2, k_r2)]
    if k_quad >= 0 and nll_quad < 0.85 * nll_exp:
        cand_alts.append((nll_quad, k_quad))
    best_alt = min(cand_alts)
    if best_alt[1] >= 0 and best_alt[0] < 0.70 * nll_lin:
        return best_alt[1]
    return k_lin if k_lin >= 0 else best_alt[1]


def refine_spike_onset(cts, b_lo, b_hi, clv, bt, by, ka, kb, pm, sp_med):
    # Compare abrupt box bump vs smooth triangular bump in a local window around [ka, kb)
    B = len(bt)
    w_lo = max(0, ka - 8)
    w_hi = min(B, kb + 8)
    # Local box RSS
    c_hi = sum(by[ka:kb]) / max(1, kb - ka)
    c_pre = sum(by[w_lo:ka]) / max(1, ka - w_lo)
    c_rec = sum(by[kb:w_hi]) / max(1, w_hi - kb)
    box_rss = 0.0
    for i in range(w_lo, w_hi):
        p = c_pre if i < ka else (c_hi if i < kb else c_rec)
        d = by[i] - p
        box_rss += d * d

    # Peak bin inside [ka, kb)
    kp = max(range(ka, kb), key=lambda i: by[i])
    best_tri = (1e18, ka)
    if kp > w_lo + 1 and kp < w_hi - 1:
        tp = bt[kp]
        for ta_i in range(max(w_lo + 1, ka - 6), kp):
            ta = bt[ta_i]
            if tp - ta < 1.5:
                continue
            inv_up = 1.0 / (tp - ta)
            for tb_i in range(kp + 1, min(w_hi - 1, kb + 6)):
                tb = bt[tb_i]
                if tb - tp < 1.5:
                    continue
                inv_dn = 1.0 / (tb - tp)
                n_w = w_hi - w_lo
                s_p = s_p2 = s_y = s_py = s_y2 = 0.0
                for i in range(w_lo, w_hi):
                    t = bt[i]
                    y = by[i]
                    if t <= ta or t >= tb:
                        p = 0.0
                    elif t <= tp:
                        p = (t - ta) * inv_up
                    else:
                        p = (tb - t) * inv_dn
                    s_p += p
                    s_p2 += p * p
                    s_y += y
                    s_py += p * y
                    s_y2 += y * y
                den = n_w * s_p2 - s_p * s_p
                if den <= 1e-12:
                    continue
                h = (n_w * s_py - s_p * s_y) / den
                if h <= 0:
                    continue
                c0 = (s_y - h * s_p) / n_w
                rss = max(0.0, s_y2 - c0 * s_y - h * s_py)
                if rss < best_tri[0]:
                    best_tri = (rss, ta_i)

    if best_tri[0] < 0.72 * box_rss and (bt[kp] - bt[best_tri[1]]) >= 2.0:
        return refine_ramp_or_rise_onset(cts, b_lo, b_hi, bt, best_tri[1])
    return refine_step_onset(cts, clv, bt[ka], pm, sp_med, window=4.0)


def fit_persistent_models(bt, by, valid_k, grid_k, all_grid):
    B = len(bt)
    ps = prefix_sums(bt, by)
    _, _, sy, sy2, _ = ps
    mean_all = sy[B] / B
    rss0 = max(1e-12, sy2[B] - B * mean_all * mean_all)
    valid_set = set(valid_k)

    best_step = (1e18, -1, 0.0, 0.0)
    for k in valid_k:
        rss, c0, d = fit_ramp_o1(k, k, bt, ps)
        if rss < best_step[0]:
            best_step = (rss, k, c0, d)

    best_ramp = (best_step[0], best_step[1], best_step[1], best_step[2], best_step[3])
    for k0 in grid_k:
        t0 = bt[k0]
        min_plat_t = max(6.5, 0.25 * (bt[-1] - t0))
        for k1 in all_grid:
            if k1 <= k0 or (B - k1) < 4 or bt[-1] - bt[k1] < min_plat_t:
                continue
            rss, c0, d = fit_ramp_o1(k0, k1, bt, ps)
            if rss < best_ramp[0]:
                best_ramp = (rss, k0, k1, c0, d)
    # Also seed ramp locally around best_step so 5-35d ramps in long (up to 3650d) series are always resolved
    if best_step[1] >= 0 and B > 100:
        sk = best_step[1]
        for k0 in refine_range(sk - 12, 1, sk, valid_set, 24, 2):
            min_plat_t = max(6.5, 0.25 * (bt[-1] - bt[k0]))
            for k1 in refine_range(sk + 12, k0 + 1, B - 4, None, 24, 2):
                if bt[-1] - bt[k1] < min_plat_t:
                    continue
                rss, c0, d = fit_ramp_o1(k0, k1, bt, ps)
                if rss < best_ramp[0]:
                    best_ramp = (rss, k0, k1, c0, d)
    g_step = max(1, B // 80)
    if best_ramp[1] >= 0 and best_ramp[2] > best_ramp[1]:
        for rad, stp in ((g_step, max(1, g_step // 6)), (5, 1)):
            rk0, rk1 = best_ramp[1], best_ramp[2]
            for k0 in refine_range(rk0, 1, B - 2, valid_set, rad, stp):
                min_plat_t = max(6.5, 0.25 * (bt[-1] - bt[k0]))
                for k1 in refine_range(rk1, k0 + 1, B - 4, None, rad, stp):
                    if bt[-1] - bt[k1] < min_plat_t:
                        continue
                    rss, c0, d = fit_ramp_o1(k0, k1, bt, ps)
                    if rss < best_ramp[0]:
                        best_ramp = (rss, k0, k1, c0, d)

    best_hinge = (1e18, -1, 0.0, 0.0)
    for k0 in valid_k:
        rss, c0, d = fit_ramp_o1(k0, B - 1, bt, ps)
        if rss < best_hinge[0]:
            best_hinge = (rss, k0, c0, d)

    best_rise2 = (1e18, -1, -1, 0.0, 0.0, 0.0)
    for k0 in grid_k:
        t0 = bt[k0]
        for km in all_grid:
            if km <= k0 + 2 or km >= B - 3:
                continue
            if bt[km] - t0 < 3.0 or bt[-1] - bt[km] < 4.0:
                continue
            rss, c0, m1, m2 = fit_twostage_rise_o1(k0, km, bt, ps)
            if rss < best_rise2[0]:
                best_rise2 = (rss, k0, km, c0, m1, m2)
    if best_rise2[1] >= 0:
        for rad, stp in ((g_step, max(1, g_step // 6)), (5, 1)):
            rk0, rkm = best_rise2[1], best_rise2[2]
            for k0 in refine_range(rk0, 1, B - 5, valid_set, rad, stp):
                for km in refine_range(rkm, k0 + 3, B - 3, None, rad, stp):
                    if bt[km] - bt[k0] < 3.0 or bt[-1] - bt[km] < 4.0:
                        continue
                    rss, c0, m1, m2 = fit_twostage_rise_o1(k0, km, bt, ps)
                    if rss < best_rise2[0]:
                        best_rise2 = (rss, k0, km, c0, m1, m2)

    return rss0, ps, best_step, best_ramp, best_hinge, best_rise2


def classify(ts, vs):
    n = len(ts)
    active_mask = find_active_mask(ts, vs)
    act_idx = [i for i in range(n) if active_mask[i]]

    # Rule A & Rule B (on full active readings BEFORE glitch removal)
    if len(act_idx) < 15:
        return "insufficient_data", None
    ats = [ts[i] for i in act_idx]
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    alv = [math.log(vs[i]) for i in act_idx]
    clean_idx = remove_glitches(ats, alv)
    cts = [ats[i] for i in clean_idx]
    clv = [alv[i] for i in clean_idx]

    # Periodic cycle removal (1d then 7d, only when strong)
    clv = remove_daily_cycle(cts, clv)
    bt, by, b_lo, b_hi = build_daily_bins(cts, clv)
    by, clv = remove_weekly_cycle(bt, by, cts, clv)

    B = len(bt)
    # Mark bins that immediately follow an inactive period (floor readings or large gap)
    bin_dts = [bt[k + 1] - bt[k] for k in range(B - 1)]
    med_bdt = median(bin_dts) if bin_dts else 1.0
    inactive_before_bin = [False] * B
    for k in range(1, B):
        prev_orig = act_idx[clean_idx[b_hi[k - 1]]]
        curr_orig = act_idx[clean_idx[b_lo[k]]]
        if curr_orig - prev_orig > 1 or (bt[k] - bt[k - 1] >= max(3.0, 4.0 * med_bdt)):
            inactive_before_bin[k] = True

    if B < 6:
        if check_rule_c(act_idx, clean_idx, ats, cts, clv, bt, by, inactive_before_bin):
            return "insufficient_data", None
        return "no_change", None

    valid_k = []
    for k in range(1, B):
        t_cut = 0.5 * (bt[k - 1] + bt[k])
        pos = bisect.bisect_left(ats, t_cut)
        if pos < 6 or (len(ats) - pos) < 7:
            continue
        pre_span = ats[pos - 1] - ats[0]
        post_span = ats[-1] - ats[pos]
        if pre_span >= 9.5 and post_span >= 11.5:
            valid_k.append(k)

    if not valid_k:
        if check_rule_c(act_idx, clean_idx, ats, cts, clv, bt, by, inactive_before_bin):
            return "insufficient_data", None
        return "no_change", None

    def make_grid(indices, max_g=90):
        if len(indices) <= max_g:
            return indices
        step = (len(indices) - 1) / (max_g - 1)
        out = []
        for g in range(max_g):
            v = indices[int(round(g * step))]
            if not out or v != out[-1]:
                out.append(v)
        return out

    grid_k = make_grid(valid_k, 90)
    all_grid = make_grid(list(range(B)), 100)

    # Fit persistent models in BOTH log space and normalized linear space
    rss0, ps, best_step, best_ramp, best_hinge, best_rise2 = fit_persistent_models(
        bt, by, valid_k, grid_k, all_grid
    )
    _, _, sy, sy2, _ = ps

    scale_lin = math.exp(quantile(sorted(by), 0.25))
    by_lin = [math.exp(y) / scale_lin for y in by]
    rss0_lin, _, best_step_lin, best_ramp_lin, best_hinge_lin, best_rise2_lin = fit_persistent_models(
        bt, by_lin, valid_k, grid_k, all_grid
    )

    # --- Fit spike_recovery (3-segment box bump [ka, kb)) ---
    best_spike = (1e18, -1, -1, 0.0, 0.0, 0.0)
    valid_set = set(valid_k)

    def try_spike(ka, kb):
        nonlocal best_spike
        if kb <= ka + 1 or kb >= B - 1:
            return
        if bt[kb - 1] - bt[ka] < 1.2:
            return
        if (b_hi[kb - 1] - b_lo[ka] + 1) < 3 or (len(cts) - b_lo[kb]) < 3:
            return
        c0 = sy[ka] / ka
        sh = sy[kb] - sy[ka]
        sr = sy[B] - sy[kb]
        ch = sh / (kb - ka)
        cr = sr / (B - kb)
        if ch <= c0 or ch <= cr:
            return
        rec_log = (ch - cr) / (ch - c0)
        rec_lin = (math.exp(ch) - math.exp(cr)) / max(math.exp(ch) - math.exp(c0), 1e-12)
        if rec_log < 0.50 and rec_lin < 0.58:
            return
        rss = max(0.0, (sy2[ka] - sy[ka] * c0) + ((sy2[kb] - sy2[ka]) - sh * ch) + ((sy2[B] - sy2[kb]) - sr * cr))
        if rss < best_spike[0]:
            best_spike = (rss, ka, kb, c0, ch, cr)

    for ka in grid_k:
        for kb in all_grid:
            try_spike(ka, kb)
    # Also seed directly around top elevated bins so short 2-15d spikes in long (up to 3650d) series are never missed
    if B > 100:
        top_peaks = sorted(valid_k, key=lambda k: by[k], reverse=True)
        seeded = []
        for kp in top_peaks:
            if all(abs(kp - s) >= 8 for s in seeded):
                seeded.append(kp)
                if len(seeded) >= 12:
                    break
        for kp in seeded:
            for ka in range(max(1, kp - 10), kp + 1):
                if ka not in valid_set:
                    continue
                for kb in range(max(ka + 2, kp + 1), min(B - 1, kp + 12)):
                    try_spike(ka, kb)
    if best_spike[1] >= 0:
        g_step = max(1, B // 80)
        for rad, stp in ((g_step, max(1, g_step // 6)), (5, 1)):
            rka, rkb = best_spike[1], best_spike[2]
            for ka in refine_range(rka, 1, B - 3, valid_set, rad, stp):
                for kb in refine_range(rkb, ka + 2, B - 2, None, rad, stp):
                    try_spike(ka, kb)

    def pre_stats(k):
        py = by[:k]
        pt = bt[:k]
        pm = median(py)
        psig = max(mad_sigma(py, pm), 0.025)
        acf = lag1_acf_factor(pt, py, pm, psig)
        return pm, psig, acf

    def robust_slope(xs, ys):
        if len(xs) < 3 or xs[-1] - xs[0] < 1.0:
            return 0.0
        idx = make_grid(list(range(len(xs))), 40)
        slopes = []
        for a in range(len(idx)):
            ia = idx[a]
            for b in range(a + 1, len(idx)):
                ib = idx[b]
                dt = xs[ib] - xs[ia]
                if dt > 0.5:
                    slopes.append((ys[ib] - ys[ia]) / dt)
        return median(slopes) if slopes else 0.0

    # --- Candidate A: Spike Recovery ---
    spike_valid = False
    spike_onset = None
    if best_spike[1] >= 0:
        rss_sp, ka, kb, c0_sp, ch_sp, cr_sp = best_spike
        pm, psig, acf = pre_stats(ka)
        sp_bins = by[ka:kb]
        rec_bins = by[kb:]
        sp_med = median(sp_bins)
        sp_pk = max(sp_bins)
        rec_med = median(rec_bins)
        elev_med = sp_med - pm
        elev_pk = sp_pk - pm
        drop = sp_med - rec_med
        rec_log = drop / max(elev_med, 1e-9)
        rec_lin = (math.exp(sp_med) - math.exp(rec_med)) / max(math.exp(sp_med) - math.exp(pm), 1e-9)
        rec_pk_log = (sp_pk - rec_med) / max(elev_pk, 1e-9)
        se_elev = psig * acf * math.sqrt(1.0 / max(1, ka) + 1.0 / max(1, kb - ka))
        se_drop = psig * acf * math.sqrt(1.0 / max(1, kb - ka) + 1.0 / max(1, B - kb))
        t_elev = elev_med / max(se_elev, 1e-6)
        t_drop = drop / max(se_drop, 1e-6)
        is_rt = is_restart_transient_spike(
            cts, clv, act_idx, clean_idx, b_lo[ka], b_hi[kb - 1], pm
        )
        is_reg = has_other_regime(bt, by, ka, kb, sp_med, pm, inactive_before_bin)
        r2_sp = 1.0 - rss_sp / rss0
        s2_sp = max(rss_sp / max(1, B - 3), psig * psig * 0.25) * acf * acf
        f_sp_null = (rss0 - rss_sp) / max(s2_sp, 1e-12)
        f_sp_step = (best_ramp[0] - rss_sp) / max(s2_sp, 1e-12)
        logB = math.log(max(B, 3))
        if (
            not is_rt
            and not is_reg
            and elev_med >= max(0.25, 2.2 * psig)
            and elev_pk >= max(0.32, 3.0 * psig)
            and (rec_log >= 0.55 or rec_lin >= 0.62 or rec_pk_log >= 0.62)
            and t_elev >= 3.0
            and t_drop >= 2.5
            and (r2_sp >= 0.25 or f_sp_null >= max(24.0, 5.0 * logB))
            and (rss_sp < 0.78 * best_ramp[0] or f_sp_step >= max(18.0, 4.0 * logB))
        ):
            spike_valid = True
            spike_onset = refine_spike_onset(cts, b_lo, b_hi, clv, bt, by, ka, kb, pm, sp_med)

    # --- Candidate B: Persistent upward change (step_stable vs sustained_rise) ---
    best_pers_rss = min(best_step[0], best_ramp[0], best_hinge[0], best_rise2[0])
    best_rise_log = min(best_hinge[0], best_rise2[0])
    best_plat_log = min(best_step[0], best_ramp[0])
    best_rise_lin = min(best_hinge_lin[0], best_rise2_lin[0])
    best_plat_lin = min(best_step_lin[0], best_ramp_lin[0])

    # Choose best onset index k_pers for persistent significance check
    rise_beats_plat_log = best_rise_log < best_plat_log * 0.85
    rise_beats_plat_lin = best_rise_lin < best_plat_lin * 0.82
    rise_k0_cached = -1
    if rise_beats_plat_lin or rise_beats_plat_log:
        rise_k0_cached = estimate_rise_onset_k(bt, by, by_lin, scale_lin, valid_k, grid_k, best_rise2_lin)
        k_pers = rise_k0_cached
    else:
        k_pers = best_ramp[1]

    pers_valid = False
    pers_label = None
    pers_onset = None
    if k_pers >= 0:
        pm, psig, acf = pre_stats(k_pers)
        post_t = bt[k_pers:]
        post_y = by[k_pers:]
        post_med = median(post_y)
        end_n = max(3, int(0.30 * len(post_y)))
        end_med = median(post_y[-end_n:])
        net_shift = max(post_med - pm, end_med - pm)
        end_elev = end_med - pm
        se_pers = psig * acf * math.sqrt(1.0 / max(1, k_pers) + 1.0 / max(1, len(post_y)))
        t_pers = (post_med - pm) / max(se_pers, 1e-6)
        t_end = end_elev / max(psig * acf * math.sqrt(1.0 / max(1, k_pers) + 1.0 / end_n), 1e-6)
        r2_pers = 1.0 - best_pers_rss / rss0

        is_reg = has_earlier_regime(bt, by, k_pers, end_med, pm, inactive_before_bin)

        # Pre-tail guard: a confirmed persistent change MUST already show departure
        # strictly before the final tail (excluding last 5 cleaned points and last 6.5 days)
        # so Rule C tail departures and trailing restart transients never hijack pers_valid!
        t_tail_cut = ats[-1] - 6.5
        raw_start = b_lo[k_pers]
        raw_end_pretail = max(raw_start, len(cts) - 5)
        pretail_raw = [clv[i] for i in range(raw_start, raw_end_pretail) if cts[i] < t_tail_cut]
        pretail_bins = [y for t, y in zip(post_t, post_y) if t < t_tail_cut]
        if len(pretail_raw) >= 2 and pretail_bins:
            s_pt = sorted(pretail_bins)
            pt_hi = max(median(s_pt), quantile(s_pt, 0.75))
            has_pretail_dep = (pt_hi - pm) >= max(0.12, 1.6 * psig)
        else:
            has_pretail_dep = False

        if (
            not is_reg
            and has_pretail_dep
            and end_elev >= max(0.16, 2.2 * psig)
            and net_shift >= max(0.17, 2.4 * psig)
            and max(t_pers, t_end) >= 3.5
            and t_end >= 2.8
            and r2_pers >= 0.22
        ):
            pers_valid = True
            t_post_span = post_t[-1] - post_t[0]
            t_mid = post_t[0] + 0.5 * t_post_span
            early_p = [y for t, y in zip(post_t, post_y) if t < t_mid]
            late_p = [y for t, y in zip(post_t, post_y) if t >= t_mid]
            t_q1 = post_t[0] + 0.25 * t_post_span
            t_q3 = post_t[0] + 0.70 * t_post_span
            mid_p = [y for t, y in zip(post_t, post_y) if t_q1 <= t < t_q3] or early_p
            tail_p = [y for t, y in zip(post_t, post_y) if t >= t_q3] or late_p

            gain_halves = (median(late_p) - median(early_p)) if (early_p and late_p) else 0.0
            gain_late = (median(tail_p) - median(mid_p)) if (mid_p and tail_p) else 0.0

            late_t_arr = [t for t in post_t if t >= t_mid]
            late_y_arr = [y for t, y in zip(post_t, post_y) if t >= t_mid]
            slope_late = robust_slope(late_t_arr, late_y_arr)
            late_rise_amt = slope_late * (late_t_arr[-1] - late_t_arr[0]) if len(late_t_arr) >= 2 else 0.0

            rk1 = best_ramp[2]
            plat_slope = robust_slope(bt[rk1:], by[rk1:]) if (rk1 >= 0 and B - rk1 >= 3) else 0.0
            plat_gain = plat_slope * (bt[-1] - bt[rk1]) if rk1 >= 0 else 0.0

            still_rising = (
                gain_halves >= max(0.10, 0.18 * end_elev)
                and gain_late >= max(0.04, 0.06 * end_elev)
                and late_rise_amt >= max(0.06, 0.75 * psig)
                and (rise_beats_plat_log or rise_beats_plat_lin or plat_gain >= max(0.12, 1.5 * psig))
            )

            if still_rising:
                pers_label = "sustained_rise"
                rk0 = rise_k0_cached if rise_k0_cached >= 0 else estimate_rise_onset_k(bt, by, by_lin, scale_lin, valid_k, grid_k, best_rise2_lin)
                pers_onset = refine_ramp_or_rise_onset(cts, b_lo, b_hi, bt, rk0)
            else:
                pers_label = "step_stable"
                # Prefer ramp onset if finite ramp substantially beats abrupt step (in either log or lin)
                f_ramp_log = (best_step[0] - best_ramp[0]) / max(best_ramp[0] / max(1, B - 3), 1e-12)
                f_ramp_lin = (best_step_lin[0] - best_ramp_lin[0]) / max(best_ramp_lin[0] / max(1, B - 3), 1e-12)
                f_cut = 16.0 * acf * acf
                ramp_beats_log = best_ramp[2] > best_ramp[1] and (bt[best_ramp[2]] - bt[best_ramp[1]]) >= 2.5 and (best_ramp[0] < best_step[0] * 0.75 or f_ramp_log >= f_cut)
                ramp_beats_lin = best_ramp_lin[2] > best_ramp_lin[1] and (bt[best_ramp_lin[2]] - bt[best_ramp_lin[1]]) >= 2.5 and (best_ramp_lin[0] < best_step_lin[0] * 0.75 or f_ramp_lin >= f_cut)
                if ramp_beats_log or ramp_beats_lin:
                    rk0 = best_ramp_lin[1] if (ramp_beats_lin and (1.0 - best_ramp_lin[0] / rss0_lin) >= (1.0 - best_ramp[0] / rss0)) else best_ramp[1]
                    pers_onset = refine_ramp_or_rise_onset(cts, b_lo, b_hi, bt, rk0)
                else:
                    sk = best_step[1]
                    c0_s = median(by[:sk])
                    c1_s = median(by[sk:])
                    pers_onset = refine_step_onset(cts, clv, 0.5 * (bt[sk - 1] + bt[sk]), c0_s, c1_s, window=5.0)

    # --- Choose final winner ---
    if spike_valid and pers_valid:
        if best_spike[0] < best_pers_rss * 0.85:
            return "spike_recovery", spike_onset
        return pers_label, pers_onset
    if spike_valid:
        return "spike_recovery", spike_onset
    if pers_valid:
        return pers_label, pers_onset

    # No earlier confirmed change -> check Rule C (tail insufficient_data)
    if check_rule_c(act_idx, clean_idx, ats, cts, clv, bt, by, inactive_before_bin):
        return "insufficient_data", None

    return "no_change", None


def solve_one(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = max(ts[0], min(ts[-1], float(onset)))
        onset = round(onset, 6)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}, separators=(",", ":")) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            stem = name[:-3]
            solve_one(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
