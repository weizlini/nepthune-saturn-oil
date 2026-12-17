"""Saturn–Neptune hard aspects vs oil-price turbulence.

Implements HYPOTHESIS.txt (v1, locked in 98be2aa) as amended before any
run by HYPOTHESIS_v2.txt. Run from the repo root:
    .venv/bin/python -I saturn-neptune-oil-volatility/saturn_neptune_oil_test.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import swisseph as swe

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
DATA = ROOT / "data-sets"
ORB = 8.0
FLAGS = swe.FLG_MOSEPH | swe.FLG_SPEED


# ---------------------------------------------------------------- ephemeris
def daily_separation(start="1850-01-01", end="2030-12-31") -> pd.Series:
    dates = pd.date_range(start, end, freq="D")
    sep = np.empty(len(dates))
    for i, d in enumerate(dates):
        jd = swe.julday(d.year, d.month, d.day, 12.0)
        s = swe.calc_ut(jd, swe.SATURN, FLAGS)[0][0]
        n = swe.calc_ut(jd, swe.NEPTUNE, FLAGS)[0][0]
        x = (s - n) % 360.0
        sep[i] = min(x, 360.0 - x)
    return pd.Series(sep, index=dates, name="sep")


def hard(sep, orb=ORB, which=(0, 90, 180)):
    sep = np.asarray(sep)
    m = np.zeros(sep.shape, bool)
    for a in which:
        m |= np.abs(sep - a) < orb
    return m


def exact_first_passes(sep: pd.Series, lo, hi, gap_days=900):
    """First exact pass (local minimum of |s - a| below 1°) of each episode."""
    out = []
    for a in (0, 90, 180):
        dev = (sep - a).abs()
        loc = (dev < 1) & (dev <= dev.shift(1)) & (dev <= dev.shift(-1))
        last = None
        for d in dev[loc].index:
            if lo <= d <= hi and (last is None or (d - last).days > gap_days):
                out.append((d, a))
            last = d
    return sorted(out)


# ------------------------------------------------------------ permutation
def circ_shift_diff(y, mask, min_shift):
    """D = mean(y|mask) - mean(y|~mask) for every circular shift of y
    by k in [min_shift, N - min_shift]. Uses FFT cross-correlation."""
    y = np.asarray(y, float)
    m = np.asarray(mask, float)
    n = len(y)
    nm = m.sum()
    # sum_t y[(t - k) mod n] * m[t] for all k
    corr = np.real(np.fft.ifft(np.conj(np.fft.fft(y)) * np.fft.fft(m)))
    # corr[k] = sum_t y[t] m[t+k]  -> y shifted forward by k against m
    tot = y.sum()
    in_mean = corr / nm
    out_mean = (tot - corr) / (n - nm)
    d_all = in_mean - out_mean
    obs = d_all[0]
    ks = np.arange(min_shift, n - min_shift + 1)
    null = d_all[ks]
    return obs, null


def p_upper(obs, null):
    return (np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)


def p_two(obs, null):
    up = (np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)
    lo = (np.sum(null <= obs + 1e-12) + 1) / (len(null) + 1)
    return min(1.0, 2 * min(up, lo))


# ------------------------------------------------------------------- data
def load_fred(name):
    df = pd.read_csv(DATA / "fred" / f"{name}.csv", parse_dates=["observation_date"])
    s = pd.to_numeric(df[name], errors="coerce")
    return pd.Series(s.values, index=df["observation_date"], name=name).dropna()


def monthly_real_wti():
    wti = load_fred("WTISPLC")
    cpi = load_fred("CPIAUCNS")
    real = (wti / cpi.reindex(wti.index)).loc["1946-01-01":"2024-12-01"]
    return real


def annual_real_crude():
    p = pd.read_csv(DATA / "owid" / "crude-oil-prices.csv")
    p = p[p.Entity == "World"].set_index("Year").iloc[:, -1].astype(float)
    cpi = pd.read_csv(DATA / "minneapolis-fed" / "cpi_annual_1800.csv")
    cpi = cpi.set_index("year")["cpi"].astype(float)
    return (p / cpi.reindex(p.index)).dropna()


def world_production():
    p = pd.read_csv(DATA / "owid" / "oil-production-by-country.csv")
    return p[p.Entity == "World"].set_index("Year")["Oil"].astype(float)


def year_mask(sep: pd.Series, years, orb=ORB):
    h = pd.Series(hard(sep.values, orb), index=sep.index)
    frac = h.groupby(h.index.year).mean()
    return (frac.reindex(years) >= 0.5).values


# ------------------------------------------------------------------- main
def main():
    sep = daily_separation()
    sep_m = sep.resample("MS").mean()
    rows = []

    def record(name, obs, null, p, n, n_in, note=""):
        rows.append(dict(test=name, D=obs, null_mean=float(np.mean(null)),
                         null_sd=float(np.std(null)), n_shifts=len(null),
                         p=p, n=n, n_in_mask=int(n_in), note=note))
        print(f"{name:42s} D={obs:+.5f}  null {np.mean(null):+.5f}±{np.std(null):.5f}"
              f"  p={p:.4f}  n={n} in={int(n_in)} {note}")

    # ---------------- PRIMARY
    real = monthly_real_wti()
    lr = np.log(real).diff().dropna()          # 1946-02 .. 2024-12
    r = lr.abs()
    sm = sep_m.reindex(r.index)
    mask = hard(sm.values)
    obs, null = circ_shift_diff(r.values, mask, 120)
    record("PRIMARY WTI real monthly |dln|", obs, null, p_upper(obs, null), len(r), mask.sum())
    primary_null = null

    monthly = pd.DataFrame({"real_wti": real.reindex(r.index), "dln": lr, "abs_dln": r,
                            "sep_mean": sm.values, "hard8": mask})
    monthly.to_csv(OUT / "monthly_wti_mask.csv", index_label="month")
    pd.DataFrame({"shift_months": np.arange(120, len(r) - 120 + 1), "D": primary_null}) \
        .to_csv(OUT / "primary_null_distribution.csv", index=False)

    # Descriptives: per-episode mean |dln|
    ep = []
    in_run = False
    for t, (m_, v) in enumerate(zip(mask, r.values)):
        if m_ and not in_run:
            ep.append([r.index[t], r.index[t], [v]]); in_run = True
        elif m_:
            ep[-1][1] = r.index[t]; ep[-1][2].append(v)
        else:
            in_run = False
    ep_df = pd.DataFrame([dict(start=a.date(), end=b.date(), months=len(v),
                               mean_abs_dln=float(np.mean(v))) for a, b, v in ep])
    ep_df.to_csv(OUT / "primary_episodes.csv", index=False)
    print(ep_df.to_string(index=False))
    print(f"mean |dln| outside mask: {r.values[~mask].mean():.5f}")

    # ---------------- SECONDARY 1861-1945 annual
    a = annual_real_crude().loc[1861:1945]
    ar = np.log(a).diff().dropna()
    ya = year_mask(sep, ar.index)
    obs, null = circ_shift_diff(ar.abs().values, ya, 10)
    record("SECONDARY annual real crude 1862-1945", obs, null, p_upper(obs, null), len(ar), ya.sum())
    pd.DataFrame({"year": ar.index, "real_price": a.reindex(ar.index).values,
                  "dln": ar.values, "hard8_year": ya}).to_csv(OUT / "annual_1861_1945_mask.csv", index=False)

    # ---------------- EXPLORATORY
    for nm, wh in (("E1 conjunction", (0,)), ("E2 square", (90,)), ("E3 opposition", (180,))):
        mk = hard(sm.values, ORB, wh)
        obs, null = circ_shift_diff(r.values, mk, 120)
        record(nm, obs, null, p_upper(obs, null), len(r), mk.sum())

    for orb in (5.0, 10.0):
        mk = hard(sm.values, orb)
        obs, null = circ_shift_diff(r.values, mk, 120)
        record(f"E4 orb {orb:.0f}", obs, null, p_upper(obs, null), len(r), mk.sum(),
               "E4 counts once (smaller p)")

    fall = (lr.values < 0).astype(float)
    obs, null = circ_shift_diff(fall, mask, 120)
    record("E5 share of falls (two-sided)", obs, null, p_two(obs, null), len(r), mask.sum())

    passes = exact_first_passes(sep, pd.Timestamp("1946-01-01"), pd.Timestamp("2024-12-31"))
    print("first exact passes:", [(d.date(), a_) for d, a_ in passes])
    lag = np.zeros(len(r), bool)
    for d, _ in passes:
        m0 = pd.Timestamp(d.year, d.month, 1)
        lo, hi = m0 + pd.DateOffset(months=1), m0 + pd.DateOffset(months=24)
        lag |= (r.index >= lo) & (r.index <= hi)
    obs, null = circ_shift_diff(r.values, lag, 120)
    record("E6 lag 1-24 months after exact", obs, null, p_upper(obs, null), len(r), lag.sum())

    b = load_fred("DCOILBRENTEU").loc[:"2024-12-31"]
    b = b[b > 0]
    br = np.log(b).diff().dropna().abs()
    bm = hard(sep.reindex(br.index).values)
    obs, null = circ_shift_diff(br.values, bm, 365)
    record("E7 Brent daily |dln| 1987-2024", obs, null, p_upper(obs, null), len(br), bm.sum())

    w = world_production().loc[1965:2024]
    wr = np.log(w).diff().dropna().abs()
    wm = year_mask(sep, wr.index)
    obs, null = circ_shift_diff(wr.values, wm, 10)
    record("E8 world production |dln| 1966-2024", obs, null, p_upper(obs, null), len(wr), wm.sum())

    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)

    # Sanity: shift 0 of the FFT equals direct computation
    direct = r.values[mask].mean() - r.values[~mask].mean()
    print(f"check: direct D primary = {direct:+.5f}")


if __name__ == "__main__":
    main()
