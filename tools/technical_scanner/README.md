# Technical Scanner

Command-line technical scanner for stocks and stock pairs, using three timeframes: daily (D1), 4-hour (H4) and 1-hour (H1).

```bash
pip install -r tools/technical_scanner/requirements.txt
python tools/technical_scanner/scanner.py AAPL            # one symbol
python tools/technical_scanner/scanner.py AAPL/MSFT       # two symbols + pair analysis
python tools/technical_scanner/scanner.py NVDA --no-context --json nvda.json
```

## What it reports
- **Market backdrop**: SPY, QQQ, VIX (skip with `--no-context`).
- **Key levels**: candidate levels from daily pivots, recent swing highs and lows, previous month and quarter highs and lows, the 52-week high and low, and EMA 21 / SMA 50 / SMA 200 / EMA 200. Levels within 0.5 ATR of each other are merged into zones. The 3 nearest zones above price become R1–R3 and the 3 nearest below become S1–S3. Each zone's strength comes from how many sources agree and how many times price touched it in the last 120 days.
- **Indicator dashboard**: EMA 9/21, RSI 14, MACD 12/26/9, Bollinger Bands 20/2 (%B), ATR 14 and volume, on D1, H4 and H1.
- **Composite score**: each indicator gets one point per timeframe (D1 and H4), so it ranges from -2 to +2, and the total ranges from -12 to +12. ≥6 Strong Buy, 3–5 Buy, -2–2 Neutral, -3 to -5 Sell, ≤-6 Strong Sell. ATR only counts when volatility is expanding (≥1.15x its average), in the direction of +DI vs -DI.
- **Regime**: Volatile, Compressing, Trending Up/Down (ADX above 25), Ranging (ADX below 20), or Transitional.
- **Risk**: reward-to-risk for a long trade (stop below S1, at least 1 ATR away) and for a short on rejection at R1 (stop 1 ATR above).
- **Pair** (when two symbols are given): ratio level and percentile, 20- and 60-day z-scores, return correlations, log-OLS hedge beta, spread z-score, half-life and an Engle-Granger style ADF t-statistic over 60, 120 and 250 days. Also the ratio's own trend indicators and volatility-matched sizing between the two legs.
- **Events**: next earnings dates.

H4 bars are built from regular-session hourly bars (09:30–13:30 and 13:30–16:00 ET). Data comes from Yahoo Finance: 1 year of daily bars and 60 days of hourly bars.

Not financial advice.
