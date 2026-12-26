# Supply Zone Breakout Scanner (1h / 4h / 8h / 1d)

## Pattern Logic
1. **Supply zone:** 1 to 4 small candles.
2. **Bearish impulse:** 1 big bearish candle larger than the supply candles.
3. **Consolidation:** 2 to 5 candles closing inside the `[box_low, box_high]` range.
4. **Bullish breakout:** 1 big bullish candle closing above `box_high`.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free on Streamlit Community Cloud
1. Create a public GitHub repository and upload `app.py` and `requirements.txt`.
2. Go to [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, and click **New app**.
3. Select your repository, branch (`main`), and main file path (`app.py`), then click **Deploy**.
