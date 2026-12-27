"""
An exact, slow reference for claim → active recovery with benefit-pool rules,
used by `tests/test_recovery_pool.py` to check the engine's recovery walk.

It tracks every open claim by claim duration and every recovered life by the
benefit months it has already used, month by month, so it needs no averaging:

    a0[p]        never claimed, or recovered before benefits began: full benefit
                 period, elimination period still to serve
    ad[p, u, k]  recovered after benefits began, `u` months of the pool used, `k`
                 months since recovering (`k` only matters with restoration)
    af[p]        recovered, with the full benefit period back (restored after the
                 policy's claim-free months, or every claim separate)
    cf[p, d]     first claims by claim duration `d`
    cr[p, u, d]  claims made again by lives who had used `u` months (`af`'s claims
                 sit at `u = 0`)

A claim recovering between durations `d` and `d + 1` has been paid at durations
`EP .. d`. A first claim has then used `d - EP + 1` months; a re-claim, `u` more
than that from its own elimination period. A claim that recovers in the month its
pool runs out ends the policy (unless every claim is separate). Each claim's
termination rates come from the continuance curve of its own disabled-age band.
"""

from __future__ import annotations

import numpy as np

from amw.projection.engine.active import _active_at_start


def exact_pool_reference(model_points, decrements, design, n_months, reclaim_incidence=1.0):
    """Active lives, new claims and benefits, `(policies x months)` each, with
    recovered lives tracked exactly by the months of benefit they have used.

    Every policy must share one `benefit_restoration_months` value, and the
    continuance curves must start at 1 (no overlay), so lives on claim are the
    claim-survival fractions themselves."""
    curves = design.claim_curves
    P, N = len(model_points), n_months
    q, w, i = decrements.mortality, decrements.lapse, decrements.incidence
    f = float(reclaim_incidence)
    ep = design.elimination.astype(int)
    bp = np.asarray(design.benefit_period, dtype=float)
    restoration = np.unique(design.restoration_months)
    assert restoration.size == 1, "the reference takes one restoration rule for the batch"
    restoration = float(restoration[0])
    separate = restoration == 0.0
    clocked = np.isfinite(restoration) and restoration >= 1.0
    K = int(restoration) if clocked else 1
    ep_r = np.where(design.elimination_once, 0, ep)

    finite = np.isfinite(bp)
    n_d = int(min(curves.durations, N))
    if finite.all():
        n_d = int(min(n_d, int(np.max(ep + bp)) + 1))
    U = int(np.max(bp[finite])) if finite.any() else 1
    C = curves.continuance[curves.cell][:, :, :n_d]          # (policies x bands x durations)
    band_idx = curves.band
    assert np.allclose(C[..., 0], 1.0), "the reference needs continuance curves that start at 1"
    later = np.zeros_like(C)
    later[..., :-1] = C[..., 1:]
    haz = np.clip(1.0 - np.divide(later, C, out=np.zeros_like(C), where=C > 0.0), 0.0, 1.0)
    haz[..., -1] = 1.0
    share = curves.recovery_share[curves.cell][:, :, :n_d]

    d = np.arange(n_d)
    u = np.arange(U + 1)
    within_f = (d[None, :] < (ep + bp)[:, None]).astype(float)
    pay_f = within_f * (d[None, :] >= ep[:, None])
    bp_left = bp[:, None] if separate else bp[:, None] - u[None, :]
    bp_left = np.broadcast_to(bp_left, (P, U + 1))
    within_r = (d[None, None, :] < (ep_r[:, None] + bp_left)[:, :, None]).astype(float)
    pay_r = within_r * (d[None, None, :] >= ep_r[:, None, None])

    # Where recovering lives go: bins 0..U are ad[u]; then a0, af, and the policy ending.
    A0, AF, DROP, NB = U + 1, U + 2, U + 3, U + 4
    used_f = d[None, :] - ep[:, None] + 1
    if separate:
        dest_f = np.where(d[None, :] < ep[:, None], A0, AF)
    else:
        dest_f = np.where(d[None, :] < ep[:, None], A0,
                          np.where(used_f >= bp[:, None], DROP, np.clip(used_f, 0, U)))
    used_r = u[None, :, None] + np.maximum(d[None, None, :] - ep_r[:, None, None] + 1, 0)
    if separate:
        dest_r = np.full(used_r.shape, AF)
    else:
        dest_r = np.where(used_r >= bp[:, None, None], DROP, np.minimum(used_r, U))
    off_f = (np.arange(P)[:, None] * NB + dest_f).ravel()
    off_r = (np.arange(P)[:, None, None] * NB + dest_r).ravel()

    survive = np.clip(1.0 - q - w - i, 0.0, 1.0)
    survive_r = np.clip(1.0 - q - w - f * i, 0.0, 1.0)
    a0 = _active_at_start(model_points).astype(float)
    ad = np.zeros((P, U + 1, K))
    af = np.zeros(P)
    cf = np.zeros((P, n_d))
    cr = np.zeros((P, U + 1, n_d))
    ben, infl = design.benefit_monthly, design.inflation_factor
    active = np.zeros((P, N))
    new_claims = np.zeros((P, N))
    benefit = np.zeros((P, N))
    rows = np.arange(P)[:, None]
    for t in range(N):
        active[:, t] = a0 + ad.sum(axis=(1, 2)) + af
        c0 = a0 * i[:, t]
        c_ad = ad.sum(axis=2) * (f * i[:, t])[:, None]
        c_af = af * f * i[:, t]
        new_claims[:, t] = c0 + c_ad.sum(axis=1) + c_af
        cf[:, 0] += c0 * within_f[:, 0]
        cr[:, :, 0] += c_ad * within_r[:, :, 0]
        cr[:, 0, 0] += c_af * within_r[:, 0, 0]
        # each open claim's termination rate, from the band it was incurred in
        band = band_idx[:, np.maximum(t - d, 0)]
        h, rec = haz[rows, band, d[None, :]], share[rows, band, d[None, :]]
        benefit[:, t] = ((cf * pay_f).sum(axis=1) + (cr * pay_r).sum(axis=(1, 2))) * ben * infl[:, t]
        rf = cf * h * rec
        rr = cr * (h * rec)[:, None, :]
        bins = (np.bincount(off_f, weights=rf.ravel(), minlength=P * NB)
                + np.bincount(off_r, weights=rr.ravel(), minlength=P * NB)).reshape(P, NB)
        stay = cf * (1.0 - h)
        cf[:, 1:] = stay[:, :-1]
        cf[:, 0] = 0.0
        cf *= within_f
        stay = cr * (1.0 - h)[:, None, :]
        cr[:, :, 1:] = stay[:, :, :-1]
        cr[:, :, 0] = 0.0
        cr *= within_r
        a0 = a0 * survive[:, t] + bins[:, A0]
        af = af * survive_r[:, t] + bins[:, AF]
        ad = ad * survive_r[:, t][:, None, None]
        if clocked:
            af = af + ad[:, :, -1].sum(axis=1)             # off claim long enough: pool restored
            ad[:, :, 1:] = ad[:, :, :-1].copy()
            ad[:, :, 0] = 0.0
        ad[:, :, 0] += bins[:, :U + 1]
    return active, new_claims, benefit
