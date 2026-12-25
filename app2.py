"""Box Scanner 2: base -> big bear -> small candles -> big bull -> pullback -> breakout.
Standalone app."""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

BINANCE = "https://data-api.binance.vision/api/v3"
TF = {"4h": pd.Timedelta("4h"), "8h": pd.Timedelta("8h"), "1d": pd.Timedelta("1d")}
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "USD1", "USDE"}
FOREX = ("EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
         "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
         "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY").split()


# ---------- data ----------
def get_json(path, **params):
    for attempt in range(3):
        r = requests.get(f"{BINANCE}/{path}", params=params, timeout=20)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 5)))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Rate limited by Binance")


def crypto_pairs(quote, min_volume):
    info = get_json("exchangeInfo")["symbols"]
    volume = {t["symbol"]: float(t["quoteVolume"]) for t in get_json("ticker/24hr")}
    return [s["symbol"] for s in info
            if s["status"] == "TRADING" and s["quoteAsset"] == quote
            and s["baseAsset"] not in STABLES
            and volume.get(s["symbol"], 0) >= min_volume]


def crypto_candles(symbol, tf):
    rows = get_json("klines", symbol=symbol, interval=tf, limit=200)
    df = pd.DataFrame([r[:5] for r in rows],
                      columns=["time", "open", "high", "low", "close"])
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    return df.astype(float)


def forex_candles(pair, tf):
    import yfinance as yf
    df = yf.Ticker(f"{pair}=X").history(
        period="1y" if tf == "1d" else "120d",
        interval="1d" if tf == "1d" else "1h")
    if df.empty:
        raise ValueError("No data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    df.index = df.index.tz_convert("UTC")
    if tf != "1d":  # Yahoo has no 4h/8h forex feed here, so build from 1h
        df = df.resample(tf).agg({"open": "first", "high": "max",
                                  "low": "min", "close": "last"}).dropna()
    return df


# ---------- pattern ----------
def find_pattern(df, big=2.0, small=0.6, base_n=3, gap_max=5, pb_min=5,
                 pb_max=12, level="close", tol=0.10, recent=1):
    """df: closed candles, oldest first. Returns the latest signal or None."""
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    body = abs(c - o)
    avg = pd.Series(body).rolling(20).mean().shift(1).to_numpy()
    n = len(df)
    for t in range(n - 1, max(n - 1 - recent, 0), -1):        # t = breakout candle
        if c[t] <= o[t]:
            continue
        for pb in range(pb_min, pb_max + 1):
            b = t - pb - 1                                    # b = big bull
            if b < 30:
                break
            top = c[b] if level == "close" else h[b]
            if c[b] <= o[b] or c[t] <= top:
                continue
            pull = c[b + 1:t]
            margin = tol * (c[b] - o[b])
            # pullback closes stay in the bull body and drift downwards
            if (pull.min() < o[b] - margin or pull.max() > c[b] + margin
                    or pull[-1] >= c[b]):
                continue
            for gap in range(1, gap_max + 1):
                s = b - gap - 1                               # s = big bear
                if s - base_n < 20:
                    break
                ref = avg[s - base_n]   # normal body size before the base
                if not (c[s] < o[s] and body[s] >= big * ref
                        and body[b] >= big * ref and c[b] > h[s]):
                    continue
                limit = small * body[s]
                if (body[s - base_n:s] > limit).any() or (body[s + 1:b] > limit).any():
                    continue
                return {"signal_time": df.index[t], "entry_close": float(c[t]),
                        "pattern_low": float(l[s:b + 1].min()),
                        "risk_%": round((c[t] - l[s:b + 1].min()) / c[t] * 100, 2),
                        "small_candles": gap, "pullback_candles": pb,
                        "bear_time": df.index[s], "bull_time": df.index[b]}
    return None


def main():
    st.set_page_config(page_title="Box Scanner 2", layout="wide")
    st.title("Box scanner 2")
    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        tf = st.selectbox("Timeframe", list(TF))
        quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])
        big = st.slider("Big candle: body vs average", 1.2, 4.0, 2.0, 0.1)
        small = st.slider("Small candle: max size vs big bear", 0.3, 0.9, 0.6, 0.05)
        base_n = st.slider("Small candles before big bear", 2, 4, 3)
        gap_max = st.slider("Max small candles between bear and bull", 1, 5, 5)
        pb_min, pb_max = st.slider("Pullback candles", 2, 20, (5, 12))
        level = st.radio("Entry candle must close above big bull's", ["close", "high"])
        tol = st.slider("Pullback tolerance (% of bull body)", 0, 30, 10) / 100
        recent = st.slider("Show signals from last N closed candles", 1, 5, 1)
        go = st.button("Run scan", type="primary")

    if go:
        settings = dict(big=big, small=small, base_n=base_n, gap_max=gap_max,
                        pb_min=pb_min, pb_max=pb_max, level=level, tol=tol,
                        recent=recent)
        try:
            if market == "Crypto":
                symbols, load = crypto_pairs(quote, 0), crypto_candles
            else:
                symbols, load = FOREX, forex_candles
        except Exception as e:
            st.error(f"Could not load the pair list: {e}")
            return

        def one(sym):
            try:
                df = load(sym, tf)
                df = df[df.index + TF[tf] <= pd.Timestamp.now(tz="UTC")]  # closed only
                return sym, find_pattern(df, **settings), None
            except Exception as e:
                return sym, None, f"{sym}: {e}"

        bar, hits, errors = st.progress(0.0), [], []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for k, (sym, hit, err) in enumerate(pool.map(one, symbols), 1):
                bar.progress(k / len(symbols), f"{k}/{len(symbols)} {sym}")
                if hit:
                    hits.append({"pair": sym, **hit})
                if err:
                    errors.append(err)
        st.session_state.result = (market, tf, len(symbols), hits, errors)

    if "result" not in st.session_state:
        st.info("Choose your settings, then press Run scan.")
        return
    market, tf, total, hits, errors = st.session_state.result
    st.subheader(f"{len(hits)} of {total} pairs matched on {tf}")
    if errors:
        with st.expander(f"{len(errors)} pairs failed to load"):
            st.write(errors[:50])
    if hits:
        table = pd.DataFrame(hits).sort_values("signal_time", ascending=False)
        prefix = "BINANCE:" if market == "Crypto" else "FX:"
        table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
        st.dataframe(table, hide_index=True,
                     column_config={"chart": st.column_config.LinkColumn(display_text="Open")})
        st.download_button("Download CSV", table.to_csv(index=False), f"scan2_{tf}.csv")


if __name__ == "__main__":
    main()
