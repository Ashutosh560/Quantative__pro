import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np
from sklearn.ensemble import RandomForestRegressor

app = FastAPI(title="QuantView Pro API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TradingAlgo:

    @staticmethod
    def calculate_indicators(df):

        df["RSI"] = ta.rsi(df["Close"], length=14)
        df["SMA20"] = ta.sma(df["Close"], length=20)
        df["SMA50"] = ta.sma(df["Close"], length=50)
        df["ATR"] = ta.atr(df["High"], df["Low"], df["Close"], length=14)

        macd = ta.macd(df["Close"])
        if macd is not None:
            df["MACD"] = macd["MACD_12_26_9"]

        df["Support"] = df["Low"].rolling(20).min()
        df["Resistance"] = df["High"].rolling(20).max()

        df.fillna(0, inplace=True)

        return df

    @staticmethod
    def generate_signal(row):

        rsi = row["RSI"]
        price = row["Close"]
        sma20 = row["SMA20"]

        if rsi < 35 and price > sma20:
            return {"action": "BUY", "color": "#10b981"}
        elif rsi > 65 and price < sma20:
            return {"action": "SELL", "color": "#ef4444"}
        else:
            return {"action": "HOLD", "color": "#6b7280"}

    @staticmethod
    def analyze_price(row):

        price = row["Close"]
        atr = row["ATR"]

        stop_loss_buy = price - (1.5 * atr)
        take_profit_buy = price + (3 * atr)

        stop_loss_sell = price + (1.5 * atr)
        take_profit_sell = price - (3 * atr)

        return {
            "buy_sl": round(stop_loss_buy, 2),
            "buy_tp": round(take_profit_buy, 2),
            "sell_sl": round(stop_loss_sell, 2),
            "sell_tp": round(take_profit_sell, 2),
            "support": round(row["Support"], 2),
            "resistance": round(row["Resistance"], 2),
        }

    @staticmethod
    def predict(df):

        df["Day"] = range(len(df))
        df["Lag1"] = df["Close"].shift(1)
        df["Lag5"] = df["Close"].shift(5)

        df = df.dropna()

        X = df[["Day", "Lag1", "Lag5"]]
        y = df["Close"]

        model = RandomForestRegressor(n_estimators=50)
        model.fit(X, y)

        last_day = df["Day"].iloc[-1]
        last_price = df["Close"].iloc[-1]

        preds = []

        for i in range(1, 8):

            arr = np.array([[last_day + i, last_price, last_price]])
            pred = model.predict(arr)[0]

            preds.append(round(float(pred), 2))

            last_price = pred

        return preds


@app.get("/api/stock/{ticker}")
async def stock(ticker: str):

    try:

        stock = yf.Ticker(ticker)
        hist = stock.history(period="1y")

        if hist.empty:
            raise HTTPException(status_code=404, detail="Invalid ticker")

        df = TradingAlgo.calculate_indicators(hist)

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        signal = TradingAlgo.generate_signal(latest)

        pa = TradingAlgo.analyze_price(latest)

        trade = {
            "entry": round(latest["Close"], 2),
            "stop_loss": pa["buy_sl"] if signal["action"] == "BUY" else pa["sell_sl"],
            "take_profit": pa["buy_tp"] if signal["action"] == "BUY" else pa["sell_tp"],
            "support": pa["support"],
            "resistance": pa["resistance"],
            "volume_bias": "Neutral"
        }

        indicators = {
            "rsi": round(latest["RSI"], 2),
            "macd": round(latest.get("MACD", 0), 2),
            "atr": round(latest["ATR"], 2),
        }

        forecast = TradingAlgo.predict(df)

        chart = {
            "dates": df.tail(120).index.strftime("%Y-%m-%d").tolist(),
            "prices": df.tail(120)["Close"].tolist(),
        }

        return {
            "live": {
                "symbol": ticker.upper(),
                "currentPrice": round(latest["Close"], 2),
                "change": round(latest["Close"] - prev["Close"], 2),
            },
            "signal": signal,
            "trade_setup": trade,
            "indicators": indicators,
            "forecast": forecast,
            "chart": chart,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)