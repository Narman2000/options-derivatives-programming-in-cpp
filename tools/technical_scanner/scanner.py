#!/usr/bin/env python3
"""Multi-timeframe technical scanner for stocks and stock pairs.

Usage:
    python scanner.py AAPL                 # single-symbol report
    python scanner.py AAPL MSFT            # two reports + pair/ratio analysis
    python scanner.py AAPL/MSFT            # same as above
    python scanner.py NVDA --no-context    # skip SPY/QQQ/VIX backdrop
    python scanner.py AAPL --json out.json # also dump raw numbers

Data comes from Yahoo Finance via yfinance (daily: 1y, hourly: 60d).
4-hour bars are built from regular-session hourly bars
(09:30-13:30 and 13:30-16:00 ET).

Not financial advice.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    sys.exit("yfinance is required: pip install -r requirements.txt")


# --------------------------------------------------------------------------- data

def fetch(symbol: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.download(symbol, period=period, interval=interval,
                     progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df.empty:
        raise ValueError(f"No {interval} data returned for {symbol}")
    return df


def to_h4(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate regular-session hourly bars into two 4h-ish bars per day."""
    h = hourly.copy()
    idx = h.index.tz_convert("America/New_York") if h.index.tz else h.index
    h.index = idx
    block = np.where(idx.hour < 13, 0, 1)
    g = h.groupby([idx.date, block])
    out = g.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
                Close=("Close", "last"), Volume=("Volume", "sum"))
    return out.reset_index(drop=True)


# --------------------------------------------------------------------- indicators

def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df.Close.shift()
    return pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()],
                     axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14):
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), df.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), df.index)
    a = atr(df, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    ndi = 100 * ndm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, ndi


def indicators(df: pd.DataFrame) -> dict:
    c, v = df.Close, df.Volume
    o: dict = {"close": float(c.iloc[-1])}

    e9, e21 = ema(c, 9), ema(c, 21)
    o["ema9"], o["ema21"] = float(e9.iloc[-1]), float(e21.iloc[-1])
    o["ema_bull"] = bool(e9.iloc[-1] > e21.iloc[-1])
    sign = np.sign(e9 - e21)
    flips = np.where(sign.ne(sign.shift()))[0]
    o["ema_cross_bars_ago"] = int(len(sign) - 1 - flips[-1]) if len(flips) else None

    r = rsi(c)
    o["rsi"], o["rsi_5ago"] = float(r.iloc[-1]), float(r.iloc[-6])

    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    hist = macd - sig
    o.update(macd=float(macd.iloc[-1]), macd_signal=float(sig.iloc[-1]),
             macd_hist=float(hist.iloc[-1]), macd_hist_prev=float(hist.iloc[-2]))

    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    upper, lower = mid + 2 * sd, mid - 2 * sd
    bw = (upper - lower) / mid
    o.update(bb_mid=float(mid.iloc[-1]), bb_upper=float(upper.iloc[-1]),
             bb_lower=float(lower.iloc[-1]),
             pct_b=float(((c - lower) / (upper - lower)).iloc[-1]),
             bb_width_pctile=float((bw.iloc[-120:] <= bw.iloc[-1]).mean()))

    a = atr(df)
    o.update(atr=float(a.iloc[-1]),
             atr_vs_avg=float(a.iloc[-1] / a.rolling(20).mean().iloc[-1]),
             atr_pctile=float((a.iloc[-100:] <= a.iloc[-1]).mean()))

    o["vol_vs_avg"] = float(v.iloc[-1] / v.rolling(20).mean().iloc[-1])
    chg = c.diff().iloc[-20:]
    vv = v.iloc[-20:]
    dn_mean = vv[chg < 0].mean()
    o["updown_vol"] = float(vv[chg > 0].mean() / dn_mean) if dn_mean else float("nan")

    ad, pdi, ndi = adx(df)
    o.update(adx=float(ad.iloc[-1]), adx_5ago=float(ad.iloc[-6]),
             plus_di=float(pdi.iloc[-1]), minus_di=float(ndi.iloc[-1]))
    return o


# ------------------------------------------------------------------------ scoring

def _rsi_pts(x: float) -> int:
    if x >= 75 or x <= 25:   # stretched: no directional credit
        return 0
    return 1 if x >= 58 else -1 if x <= 42 else 0


def _vol_pts(x: float) -> int:
    return 1 if x > 1.2 else -1 if x < 0.8 else 0


def score(d1: dict, h4: dict) -> dict:
    """Each indicator: -2..+2 (one point per timeframe, D1 and H4)."""
    pm = lambda b: 1 if b else -1  # noqa: E731
    s = {
        "EMA 9/21": pm(d1["ema_bull"]) + pm(h4["ema_bull"]),
        "RSI(14)": _rsi_pts(d1["rsi"]) + _rsi_pts(h4["rsi"]),
        "MACD": pm(d1["macd_hist"] > 0) + pm(h4["macd_hist"] > 0),
        "BB(20,2)": pm(d1["close"] > d1["bb_mid"]) + pm(h4["close"] > h4["bb_mid"]),
        # ATR is non-directional: only counts when volatility expands with the DI trend
        "ATR(14)": 0 if d1["atr_vs_avg"] < 1.15 else pm(d1["plus_di"] > d1["minus_di"]),
        "Volume": _vol_pts(d1["updown_vol"]) + _vol_pts(h4["updown_vol"]),
    }
    return s


def verdict(total: int) -> str:
    if total >= 6:
        return "STRONG BUY"
    if total >= 3:
        return "BUY"
    if total <= -6:
        return "STRONG SELL"
    if total <= -3:
        return "SELL"
    return "NEUTRAL / WAIT"


def regime(d1: dict) -> str:
    if d1["atr_vs_avg"] > 1.5:
        return "Volatile"
    if d1["bb_width_pctile"] <= 0.10:
        return "Compressing"
    if d1["adx"] > 25 and d1["close"] > d1["ema21"] and d1["ema_bull"]:
        return "Trending Up"
    if d1["adx"] > 25 and d1["close"] < d1["ema21"] and not d1["ema_bull"]:
        return "Trending Down"
    if d1["adx"] < 20:
        return "Ranging"
    return "Transitional"


# ------------------------------------------------------------------------- levels

@dataclass
class Level:
    price: float
    sources: list[str] = field(default_factory=list)
    touches: int = 0

    @property
    def strength(self) -> str:
        score = len(self.sources) + (2 if self.touches >= 15 else 1 if self.touches >= 6 else 0)
        return "Strong" if score >= 4 else "Moderate" if score >= 2 else "Weak"


def swing_points(df: pd.DataFrame, k: int = 2):
    highs, lows = [], []
    for i in range(k, len(df) - k):
        win = df.iloc[i - k:i + k + 1]
        if df.High.iloc[i] == win.High.max():
            highs.append(float(df.High.iloc[i]))
        if df.Low.iloc[i] == win.Low.min():
            lows.append(float(df.Low.iloc[i]))
    return highs, lows


def _prev_period(d: pd.DataFrame, freq: str) -> pd.DataFrame:
    per = d.index.to_period(freq)
    prev = per[-1] - 1
    return d[per == prev]


def candidate_levels(d: pd.DataFrame) -> tuple[dict[str, float], float]:
    last = d.iloc[-1]
    H, L, C = float(last.High), float(last.Low), float(last.Close)
    pp = (H + L + C) / 3
    cand = {
        "Pivot R1": 2 * pp - L, "Pivot S1": 2 * pp - H,
        "Pivot R2": pp + (H - L), "Pivot S2": pp - (H - L),
    }
    highs, lows = swing_points(d.iloc[-22:])
    for i, x in enumerate(sorted(set(highs))):
        cand[f"Swing high #{i + 1}"] = x
    for i, x in enumerate(sorted(set(lows))):
        cand[f"Swing low #{i + 1}"] = x
    pm, pq = _prev_period(d, "M"), _prev_period(d, "Q")
    if not pm.empty:
        cand["Prev-month high"], cand["Prev-month low"] = float(pm.High.max()), float(pm.Low.min())
    if not pq.empty:
        cand["Prev-quarter high"], cand["Prev-quarter low"] = float(pq.High.max()), float(pq.Low.min())
    cand["52w high"], cand["52w low"] = float(d.High.max()), float(d.Low.min())
    cand["EMA 21"] = float(ema(d.Close, 21).iloc[-1])
    cand["SMA 50"] = float(d.Close.rolling(50).mean().iloc[-1])
    if len(d) >= 200:
        cand["SMA 200"] = float(d.Close.rolling(200).mean().iloc[-1])
    cand["EMA 200"] = float(ema(d.Close, 200).iloc[-1])
    return {k: v for k, v in cand.items() if np.isfinite(v)}, pp


def cluster_levels(d: pd.DataFrame, cands: dict[str, float], tol_atr: float = 0.5) -> list[Level]:
    """Merge candidates within tol_atr * ATR into confluence zones."""
    a = float(atr(d).iloc[-1])
    items = sorted(cands.items(), key=lambda kv: kv[1])
    zones: list[list[tuple[str, float]]] = []
    for name, px in items:
        # compare to the zone's first member so zones can't chain wider than tol_atr * ATR
        if zones and px - zones[-1][0][1] <= tol_atr * a:
            zones[-1].append((name, px))
        else:
            zones.append([(name, px)])
    out = []
    recent = d.iloc[-120:]
    for z in zones:
        px = float(np.mean([p for _, p in z]))
        tol = 0.006 * px
        touches = int(((recent.Low <= px + tol) & (recent.High >= px - tol)).sum())
        out.append(Level(px, [n for n, _ in z], touches))
    return out


def ladder(d: pd.DataFrame):
    cands, pp = candidate_levels(d)
    px = float(d.Close.iloc[-1])
    above = {k: v for k, v in cands.items() if v > px * 1.002}
    below = {k: v for k, v in cands.items() if v < px * 0.998}
    res = sorted(cluster_levels(d, above), key=lambda z: z.price)[:3]
    sup = sorted(cluster_levels(d, below), key=lambda z: -z.price)[:3]
    return res, sup, pp


# ---------------------------------------------------------------------- risk/R:R

def rr_plans(px: float, a: float, res: list[Level], sup: list[Level]) -> list[str]:
    lines = []
    if sup:
        stop = min(sup[0].price - 0.25 * a, px - a)  # never tighter than 1x ATR
        risk = px - stop
        for i, r in enumerate(res[:2], 1):
            lines.append(f"Long @ {px:.2f}, stop {stop:.2f} (risk {risk:.2f}) -> R{i} {r.price:.2f}: "
                         f"R:R {(r.price - px) / risk:.2f}")
    if res and sup:
        entry = res[0].price
        stop = entry + a  # 1x ATR above the resistance zone
        risk = stop - entry
        tgt = sup[0].price
        lines.append(f"Short on rejection @ {entry:.2f}, stop {stop:.2f} (risk {risk:.2f}) -> S1 {tgt:.2f}: "
                     f"R:R {(entry - tgt) / risk:.2f}")
    return lines


# ------------------------------------------------------------------------ reports

def fmt_lvl(tag: str, z: Level) -> str:
    return f"| {tag} | {z.price:.2f} | {', '.join(z.sources)} | {z.strength} ({z.touches} touches) |"


def scan_symbol(sym: str) -> dict:
    d = fetch(sym, "1y", "1d")
    h = fetch(sym, "60d", "1h")
    h4 = to_h4(h)
    D1, H4, H1 = indicators(d), indicators(h4), indicators(h)
    sc = score(D1, H4)
    res, sup, pp = ladder(d)
    return dict(symbol=sym, daily=d, D1=D1, H4=H4, H1=H1, score=sc, total=sum(sc.values()),
                regime=regime(D1), res=res, sup=sup, pp=pp,
                last_bar=d.index[-1], last_hour=h.index[-1])


def report(r: dict) -> str:
    d, D1, H4, H1 = r["daily"], r["D1"], r["H4"], r["H1"]
    c = d.Close
    px = D1["close"]
    age_h = (datetime.now(timezone.utc) - pd.Timestamp(r["last_hour"]).tz_convert("UTC")).total_seconds() / 3600
    out = [f"# {r['symbol']} Technical Analysis",
           f"Generated {datetime.now():%Y-%m-%d %H:%M} | Data: Yahoo Finance, last daily bar "
           f"{r['last_bar']:%Y-%m-%d} | Regime: **{r['regime']}** (ADX {D1['adx']:.1f}, "
           f"5 bars ago {D1['adx_5ago']:.1f}; +DI {D1['plus_di']:.1f} / -DI {D1['minus_di']:.1f})"]
    if age_h > 24:
        out.append(f"> Data is {age_h:.0f}h old (weekend/holiday or delayed feed).")
    out += ["", "## Price snapshot",
            f"- Close: {px:.2f}  | 1d {100 * (c.iloc[-1] / c.iloc[-2] - 1):+.2f}%  "
            f"| 5d {100 * (c.iloc[-1] / c.iloc[-6] - 1):+.2f}%  | 20d {100 * (c.iloc[-1] / c.iloc[-21] - 1):+.2f}%",
            f"- 20-day range: {d.Low.iloc[-20:].min():.2f} - {d.High.iloc[-20:].max():.2f}",
            f"- ATR(14) D1: {D1['atr']:.2f} ({D1['atr_vs_avg']:.2f}x avg, {100 * D1['atr_pctile']:.0f}th pct)",
            "", "## Key levels (confluence zones)", "| Level | Price | Sources | Strength |", "|---|---|---|---|"]
    for i, z in reversed(list(enumerate(r["res"], 1))):
        out.append(fmt_lvl(f"R{i}", z))
    out.append(f"| **PP** | {r['pp']:.2f} | Daily pivot | - |")
    for i, z in enumerate(r["sup"], 1):
        out.append(fmt_lvl(f"S{i}", z))

    def ema_s(o): return ("bull" if o["ema_bull"] else "bear") + f" ({o['ema_cross_bars_ago']} bars)"
    def macd_s(o):
        side = "above" if o["macd"] > 0 else "below"
        rel = "> signal" if o["macd_hist"] > 0 else "< signal"
        trend = "rising" if o["macd_hist"] > o["macd_hist_prev"] else "falling"
        return f"{rel}, {side} zero, hist {trend}"
    sc = r["score"]
    out += ["", "## Indicator dashboard", "| Indicator | D1 | H4 | H1 (timing) | Score |", "|---|---|---|---|---|",
            f"| EMA 9/21 | {ema_s(D1)} | {ema_s(H4)} | {ema_s(H1)} | {sc['EMA 9/21']:+d} |",
            f"| RSI(14) | {D1['rsi']:.1f} | {H4['rsi']:.1f} | {H1['rsi']:.1f} | {sc['RSI(14)']:+d} |",
            f"| MACD | {macd_s(D1)} | {macd_s(H4)} | {macd_s(H1)} | {sc['MACD']:+d} |",
            f"| BB %B | {D1['pct_b']:.2f} | {H4['pct_b']:.2f} | {H1['pct_b']:.2f} | {sc['BB(20,2)']:+d} |",
            f"| ATR(14) | {D1['atr']:.2f} ({D1['atr_vs_avg']:.2f}x) | {H4['atr']:.2f} | {H1['atr']:.2f} | {sc['ATR(14)']:+d} |",
            f"| Volume (last vs avg / up:down) | {D1['vol_vs_avg']:.2f}x / {D1['updown_vol']:.2f} | "
            f"{H4['vol_vs_avg']:.2f}x / {H4['updown_vol']:.2f} | {H1['vol_vs_avg']:.2f}x | {sc['Volume']:+d} |",
            "", f"## Composite score: {r['total']:+d}/12 -> **{verdict(r['total'])}**", "",
            "## Risk considerations"]
    out += [f"- {x}" for x in rr_plans(px, D1["atr"], r["res"], r["sup"])]

    notes = []
    if D1["ema_bull"] != H4["ema_bull"] or (D1["macd_hist"] > 0) != (H4["macd_hist"] > 0):
        notes.append("D1 and H4 disagree - conflicting signals, no clean setup.")
    if H1["ema_bull"] != D1["ema_bull"]:
        notes.append("H1 is moving against the D1 trend (counter-trend move).")
    if D1["vol_vs_avg"] >= 3:
        notes.append("Volume climax (>=3x avg) - check for opex/index rebalance before reading it as exhaustion.")
    if D1["bb_width_pctile"] <= 0.1:
        notes.append("Bollinger squeeze - expect expansion; first breakout candles often fail.")
    if H1["rsi"] >= 70 or H1["rsi"] <= 30:
        notes.append(f"H1 RSI stretched ({H1['rsi']:.0f}) - poor spot for a fresh entry in that direction.")
    if notes:
        out += ["", "## Notes"] + [f"- {n}" for n in notes]
    return "\n".join(out)


def pair_report(a: dict, b: dict) -> str:
    df = pd.concat([a["daily"].Close, b["daily"].Close], axis=1, keys=["A", "B"]).dropna()
    A, B = a["symbol"], b["symbol"]
    ratio = df.A / df.B
    lr = np.log(df)
    rets = lr.diff().dropna()
    out = [f"# Pair: {A}/{B}", f"- Ratio: {ratio.iloc[-1]:.4f} | 1y range {ratio.min():.4f}-{ratio.max():.4f} "
           f"| percentile {100 * (ratio <= ratio.iloc[-1]).mean():.0f}",
           f"- Ratio change: 20d {100 * (ratio.iloc[-1] / ratio.iloc[-21] - 1):+.2f}% | "
           f"60d {100 * (ratio.iloc[-1] / ratio.iloc[-61] - 1):+.2f}%"]
    for n in (20, 60):
        z = (ratio - ratio.rolling(n).mean()) / ratio.rolling(n).std()
        out.append(f"- Ratio z-score ({n}d): {z.iloc[-1]:+.2f} (5 bars ago {z.iloc[-6]:+.2f})")
    out.append("- Return correlation: " + ", ".join(
        f"{n}d {rets.A.iloc[-n:].corr(rets.B.iloc[-n:]):.2f}" for n in (20, 60, 120)))
    out += ["", "| Window | Hedge beta (log OLS) | Spread z | Half-life (d) | ADF t (EG 5% ~ -3.34) |",
            "|---|---|---|---|---|"]
    coint_any = False
    for n in (60, 120, 250):
        n = min(n, len(lr))
        y, x = lr.A.iloc[-n:], lr.B.iloc[-n:]
        beta, alpha = np.polyfit(x, y, 1)
        sp = y - beta * x - alpha
        ds, lag = sp.diff().dropna(), sp.shift().dropna()
        g, c0 = np.polyfit(lag, ds, 1)
        resid = ds - (g * lag + c0)
        se = np.sqrt((resid ** 2).sum() / (len(ds) - 2) / ((lag - lag.mean()) ** 2).sum())
        t = g / se
        hl = -np.log(2) / g if g < 0 else float("inf")
        coint_any |= t < -3.34
        out.append(f"| {n}d | {beta:.3f} | {(sp.iloc[-1] - sp.mean()) / sp.std():+.2f} | {hl:.1f} | {t:.2f} |")
    rr = pd.DataFrame({"Open": ratio, "High": ratio, "Low": ratio, "Close": ratio, "Volume": 1.0})
    R = indicators(rr)
    out += ["", f"- Ratio trend: EMA9 {'>' if R['ema_bull'] else '<'} EMA21 ({R['ema21']:.4f}), "
                f"RSI {R['rsi']:.1f}, %B {R['pct_b']:.2f}, MACD hist {R['macd_hist']:+.4f}"]
    va = rets.A.iloc[-20:].std() * np.sqrt(252)
    vb = rets.B.iloc[-20:].std() * np.sqrt(252)
    out.append(f"- 20d realized vol: {A} {100 * va:.1f}% | {B} {100 * vb:.1f}% -> "
               f"vol-matched notional {A}:{B} = {vb / va:.2f}:1")
    out.append("- " + ("Spread passes the Engle-Granger cutoff in at least one window - mean-reversion is plausible."
                       if coint_any else
                       "**Not cointegrated** in any window - treat ratio trades as relative momentum, not stat-arb."))
    return "\n".join(out)


def context_report() -> str:
    lines = ["# Market backdrop"]
    for s in ("SPY", "QQQ", "^VIX"):
        try:
            c = fetch(s, "6mo", "1d").Close
            lines.append(f"- {s.strip('^')}: {c.iloc[-1]:.2f} | 5d {100 * (c.iloc[-1] / c.iloc[-6] - 1):+.2f}% "
                         f"| vs EMA21 {100 * (c.iloc[-1] / ema(c, 21).iloc[-1] - 1):+.2f}% | RSI {rsi(c).iloc[-1]:.1f}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"- {s}: unavailable ({e})")
    return "\n".join(lines)


def earnings_note(sym: str) -> str | None:
    try:
        cal = yf.Ticker(sym).calendar or {}
        dates = cal.get("Earnings Date") or []
        if dates:
            return f"- {sym} next earnings: {dates[0]}" + (" (estimate)" if cal.get("Is Earnings Date Estimate") else "")
    except Exception:  # noqa: BLE001
        pass
    return None


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("symbols", nargs="+", help="One or two tickers, or A/B for a pair")
    p.add_argument("--no-context", action="store_true", help="Skip SPY/QQQ/VIX backdrop")
    p.add_argument("--json", metavar="PATH", help="Write raw indicator values to a JSON file")
    args = p.parse_args(argv)

    syms = [s.upper() for tok in args.symbols for s in tok.split("/") if s]
    results = [scan_symbol(s) for s in syms]

    parts = []
    if not args.no_context:
        parts.append(context_report())
    parts += [report(r) for r in results]
    if len(results) == 2:
        parts.append(pair_report(*results))
    ev = [n for n in (earnings_note(s) for s in syms) if n]
    if ev:
        parts.append("# Event check\n" + "\n".join(ev))
    parts.append("_Not financial advice._")
    print("\n\n".join(parts))

    if args.json:
        dump = {r["symbol"]: {"D1": r["D1"], "H4": r["H4"], "H1": r["H1"], "score": r["score"],
                              "total": r["total"], "regime": r["regime"]} for r in results}
        with open(args.json, "w") as f:
            json.dump(dump, f, indent=2, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
