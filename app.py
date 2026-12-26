"""Supply-zone bearish-sweep & bullish breakout scanner (crypto + forex).

Pattern (left to right):
1. 1 to 4 small candles forming a tight supply/resistance zone.
2. 1 big bearish candle sweeping/dropping below or into the zone.
3. 2 to 5 consolidation candles staying inside the bearish candle / supply box.
4. 1 big bullish breakout candle closing above the box top.

Scans all 4 timeframes automatically: 1h, 4h, 8h, and 1d.
Looks back over the last 3 months (90 days by default, adjustable).
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

BINANCE = "https://data-api.binance.vision/api/v3"
TF = {
    "1h": pd.Timedelta("1h"),
    "4h": pd.Timedelta("4h"),
    "8h": pd.Timedelta("8h"),
    "1d": pd.Timedelta("1d"),
}
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "USD1", "USDE"}
FOREX = (
    "EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
    "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
    "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY"
).split()


# ---------- pattern ----------
def find_supply_breakout(
    df,
    min_supply=1,
    max_supply=4,
    min_cons=2,
    max_cons=5,
    bear_mult=1.5,
    bull_mult=1.8,
    bull_body_ratio=0.55,
    tol=0.05,
    lookback_days=90,
):
    """
    Detect the most recent occurrence within the last `lookback_days` of:
      [1..4 small supply candles] -> [1 big bearish candle] ->
      [2..5 consolidation candles] -> [1 big bullish breakout candle]
    Returns the most recent matching setup or None.
    """
    min_needed = 20 + min_supply + 1 + min_cons + 1
    if df is None or len(df) < min_needed:
        return None

    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    n = len(df)
    avg_body = (df.close - df.open).abs().rolling(20).mean().shift(1).to_numpy()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=lookback_days)
    min_b_idx = 20 + min_supply + 1 + min_cons

    # Check closed bars from newest backward, stopping once older than lookback_days
    for b_idx in range(n - 1, min_b_idx - 1, -1):
        if df.index[b_idx] < cutoff:
            break

        b_avg = avg_body[b_idx]
        if pd.isna(b_avg) or b_avg <= 0:
            continue

        b_body = c[b_idx] - o[b_idx]
        b_rng = h[b_idx] - l[b_idx]
        # 4) Must be a big bullish candle
        if not (
            b_body > 0
            and b_rng > 0
            and b_body >= bull_mult * b_avg
            and (b_body / b_rng) >= bull_body_ratio
        ):
            continue

        # Try consolidation window lengths (2..5 candles immediately before breakout)
        for cons_len in range(min_cons, max_cons + 1):
            d_idx = b_idx - cons_len - 1  # big bearish candle index
            if d_idx < 20 + min_supply:
                continue

            d_avg = avg_body[d_idx]
            if pd.isna(d_avg) or d_avg <= 0:
                continue

            d_body = o[d_idx] - c[d_idx]  # positive if bearish
            d_rng = h[d_idx] - l[d_idx]
            # 2) Must be a big bearish candle
            if not (d_body > 0 and d_rng > 0 and d_body >= bear_mult * d_avg):
                continue

            # Try supply zone lengths (1..4 small candles immediately before bearish candle)
            for sup_len in range(min_supply, max_supply + 1):
                s_start = d_idx - sup_len
                if s_start < 20:
                    continue

                sup_high = float(h[s_start:d_idx].max())
                sup_low = float(l[s_start:d_idx].min())
                sup_bodies = [abs(c[k] - o[k]) for k in range(s_start, d_idx)]
                # Supply candles should be smaller than the bearish impulse candle
                if max(sup_bodies) >= d_body:
                    continue

                box_top = max(sup_high, float(h[d_idx]))
                box_bottom = min(sup_low, float(l[d_idx]))
                box_rng = box_top - box_bottom
                if box_rng <= 0:
                    continue

                # 3) Consolidation candles stay inside the box (with tolerance)
                cons_closes = c[d_idx + 1 : b_idx]
                in_box = (cons_closes >= box_bottom - tol * box_rng) & (
                    cons_closes <= box_top + tol * box_rng
                )
                if not in_box.all():
                    continue

                # 4) Bullish breakout candle closes above the box top
                if c[b_idx] <= box_top:
                    continue

                bars_ago = (n - 1) - b_idx
                days_ago = round((pd.Timestamp.now(tz="UTC") - df.index[b_idx]).total_seconds() / 86400, 1)
                return {
                    "status": "Fresh Breakout" if bars_ago == 0 else f"Breakout ({bars_ago} bar{'s' if bars_ago > 1 else ''} ago)",
                    "days_ago": days_ago,
                    "supply_candles": sup_len,
                    "cons_candles": cons_len,
                    "box_high": round(box_top, 6),
                    "box_low": round(box_bottom, 6),
                    "breakout_close": round(float(c[b_idx]), 6),
                    "last_close": round(float(c[-1]), 6),
                    "bull_gain_%": round(float((c[b_idx] / o[b_idx] - 1) * 100), 2),
                    "bear_drop_%": round(float((c[d_idx] / o[d_idx] - 1) * 100), 2),
                    "breakout_time": df.index[b_idx],
                }
    return None


# ---------- data ----------
def get_json(path, **params):
    for _ in range(3):
        r = requests.get(f"{BINANCE}/{path}", params=params, timeout=20)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 5)))
            continue
        if r.status_code == 418:
            raise RuntimeError("Temporarily banned by Binance (HTTP 418); wait before retrying.")
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Rate limited by Binance")


def crypto_pairs(quote, min_volume):
    info = get_json("exchangeInfo")["symbols"]
    volume = {t["symbol"]: float(t["quoteVolume"]) for t in get_json("ticker/24hr")}
    return [
        s["symbol"]
        for s in info
        if s["status"] == "TRADING"
        and s["quoteAsset"] == quote
        and s["baseAsset"] not in STABLES
        and volume.get(s["symbol"], 0) >= min_volume
    ]


def crypto_candles(symbol, tf, lookback_days=90):
    """Fetch enough Binance klines to cover `lookback_days` plus indicator warmup."""
    bar_ms = int(TF[tf].total_seconds() * 1000)
    needed_bars = int((lookback_days * 86400 * 1000) / bar_ms) + 60
    all_rows = []
    end_time = None

    while len(all_rows) < needed_bars:
        batch_limit = min(1000, needed_bars - len(all_rows))
        params = {"symbol": symbol, "interval": tf, "limit": batch_limit}
        if end_time is not None:
            params["endTime"] = end_time
        rows = get_json("klines", **params)
        if not rows:
            break
        all_rows = rows + all_rows
        if len(rows) < batch_limit:
            break
        end_time = rows[0][0] - 1

    if not all_rows:
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    df = pd.DataFrame([r[:5] for r in all_rows], columns=["time", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset="time").sort_values("time")
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    return df.astype(float)


def forex_candles(pair, tf, lookback_days=90):
    import yfinance as yf

    # Ensure enough 1h/1d history for 3-month lookback + 20-bar warmup
    days_with_buffer = max(lookback_days + 35, 120)
    if tf == "1d":
        period = f"{max(lookback_days + 60, 365)}d"
        interval = "1d"
    else:
        period = f"{min(days_with_buffer, 700)}d"
        interval = "1h"

    df = yf.Ticker(f"{pair}=X").history(period=period, interval=interval)
    if df.empty:
        raise ValueError("No data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    if tf in ("4h", "8h"):
        df = (
            df.resample(tf)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
        )
    return df


def scan_all_timeframes(symbols, loader, settings, progress):
    timeframes = list(TF.keys())
    total_tasks = len(symbols) * len(timeframes)
    done = 0
    hits, errors = [], []
    lookback_days = settings["lookback_days"]

    for tf in timeframes:
        def one(sym, _tf=tf):
            try:
                df = loader(sym, _tf, lookback_days=lookback_days)
                df = df[df.index + TF[_tf] <= pd.Timestamp.now(tz="UTC")]  # closed candles only
                hit = find_supply_breakout(df, **settings)
                return sym, hit, None
            except Exception as e:
                return sym, None, str(e)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for sym, hit, err in pool.map(one, symbols):
                done += 1
                progress.progress(done / total_tasks, f"[{tf}] {done}/{total_tasks} {sym}")
                if hit:
                    hits.append({"pair": sym, "timeframe": tf, **hit})
                if err:
                    errors.append(f"[{tf}] {sym}: {err}")
    return hits, errors


# ---------- UI ----------
def main():
    st.set_page_config(page_title="Supply Breakout Scanner", layout="wide")
    st.title("Supply Zone → Bearish Sweep → Breakout Scanner (1h / 4h / 8h / 1d)")

    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        if market == "Crypto":
            quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])
            min_vol = st.number_input("Min 24h volume (quote)", min_value=0.0, value=0.0, step=100000.0)
        lookback_days = st.slider("Lookback window (days)", 7, 180, 90, help="Default 90 days = last 3 months.")
        min_supply, max_supply = st.slider("Supply zone candles", 1, 6, (1, 4))
        min_cons, max_cons = st.slider("Consolidation candles", 2, 10, (2, 5))
        bear_mult = st.slider("Bearish candle body vs avg", 1.0, 5.0, 1.5, 0.1)
        bull_mult = st.slider("Bullish breakout body vs avg", 1.0, 5.0, 1.8, 0.1)
        bull_ratio = st.slider("Bullish breakout body / range", 0.3, 1.0, 0.55, 0.05)
        tol = st.slider("Box close tolerance (%)", 0, 20, 5) / 100
        st.caption(f"Automatically scans all 4 timeframes (1h, 4h, 8h, 1d) over the last {lookback_days} days.")
        go = st.button("Run scan", type="primary")

    if go:
        settings = dict(
            min_supply=min_supply,
            max_supply=max_supply,
            min_cons=min_cons,
            max_cons=max_cons,
            bear_mult=bear_mult,
            bull_mult=bull_mult,
            bull_body_ratio=bull_ratio,
            tol=tol,
            lookback_days=lookback_days,
        )
        try:
            if market == "Crypto":
                symbols, loader = crypto_pairs(quote, min_vol), crypto_candles
            else:
                symbols, loader = FOREX, forex_candles
        except Exception as e:
            st.error(f"Could not load pair list: {e}")
            return
        if not symbols:
            st.warning("No pairs match your volume filter.")
            return
        hits, errors = scan_all_timeframes(symbols, loader, settings, st.progress(0.0))
        st.session_state.supply_result = (market, len(symbols), lookback_days, hits, errors)

    if "supply_result" not in st.session_state:
        st.info("Adjust parameters in the sidebar and click **Run scan**.")
        return

    market, total, lb_days, hits, errors = st.session_state.supply_result
    st.subheader(
        f"{len(hits)} matches across 1h / 4h / 8h / 1d in last {lb_days} days "
        f"({total} {market.lower()} pairs scanned)"
    )
    if errors:
        with st.expander(f"{len(errors)} pair-timeframe scans failed"):
            st.write(errors[:50])

    if hits:
        table = pd.DataFrame(hits).sort_values(["breakout_time", "timeframe"], ascending=[False, True])
        prefix = "BINANCE:" if market == "Crypto" else "FX:"
        table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
        cols = [
            "pair",
            "timeframe",
            "status",
            "days_ago",
            "supply_candles",
            "cons_candles",
            "box_high",
            "box_low",
            "breakout_close",
            "last_close",
            "bear_drop_%",
            "bull_gain_%",
            "breakout_time",
            "chart",
        ]
        table = table[cols]
        st.dataframe(
            table,
            hide_index=True,
            column_config={"chart": st.column_config.LinkColumn(display_text="Open")},
        )
        st.download_button(
            "Download CSV",
            table.to_csv(index=False).encode("utf-8"),
            f"supply_breakout_{market.lower()}_{lb_days}d_1h_4h_8h_1d.csv",
            mime="text/csv",
        )
    else:
        st.info(f"No matching supply-zone breakouts found in the last {lb_days} days.")


if __name__ == "__main__":
    main()
