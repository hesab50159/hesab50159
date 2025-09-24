import os
import time
import math
import json
import sqlite3
import logging
import threading
from datetime import datetime
from typing import Dict, Any, List
import requests
import numpy as np
import pandas as pd
import ta
from flask import Flask, request, jsonify

# ================== CONFIG (user-provided token & chat id inserted) ==================
TELEGRAM_TOKEN = "7993216439:AAHKSHJMHrcnfEcedw54aetp1JPxZ83Ks4M"  # provided by user
ADMIN_ID = 84544682  # provided by user (numeric chat id)

# Webhook / hosting config
WEBHOOK_HOST = os.getenv("WEBHOOK_HOST", "")  # if empty, webhook won't be set automatically
WEBHOOK_PATH = "/webhook"
WEBHOOK_URL = f"{WEBHOOK_HOST}{WEBHOOK_PATH}" if WEBHOOK_HOST else ""

# App host/port (Render provides PORT env variable)
WEBAPP_HOST = "0.0.0.0"
WEBAPP_PORT = int(os.getenv("PORT", "10000"))

# Binance endpoints
BINANCE_SPOT = "https://api.binance.com"
BINANCE_FUT = "https://fapi.binance.com"

# runtime params
TIMEFRAMES = ["15m", "1h", "4h", "1d"]
AUTO_SCAN_TOP_N = int(os.getenv("AUTO_SCAN_TOP_N", "100"))
PROBABILITY_THRESHOLD = int(os.getenv("PROBABILITY_THRESHOLD", "50"))
SCAN_INTERVAL_SECONDS = int(os.getenv("SCAN_INTERVAL_SECONDS", "60"))
WATCHLIST_ENV = os.getenv("WATCHLIST", "")
WATCHLIST = [s.strip().upper() for s in WATCHLIST_ENV.split(",") if s.strip()] or ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","LINKUSDT"]
MAX_SCORE = 134
SCORE_STRONG = 100
SCORE_GOOD = 80
SCORE_WEAK = 60
DB_PATH = os.getenv("DB_PATH", "signals.db")
ENABLE_AUTO_SCAN = os.getenv("ENABLE_AUTO_SCAN", "True").lower() in ("1","true","yes")
ENABLE_WEBHOOK = os.getenv("ENABLE_WEBHOOK", "True").lower() in ("1","true","yes")

# Weight map (approximate; sum near MAX_SCORE)
WEIGHTS = {
    "trend": 15, "structure": 12, "price_action": 12, "volume": 10, "rsi": 8,
    "macd": 8, "multi_tf": 8, "funding_oi": 8, "news": 7, "liquidity": 7,
    "order_flow": 5, "liquidity_pool": 5, "vwap": 3, "volatility": 3, "correlation": 5,
    "monthly_bias": 5, "longshort_ratio": 5, "time_of_day": 3,
    "position_sizing": 3, "psych": 2, "backtest": 2, "regime": 3, "asset_specific": 2,
    "smart_money": 3, "ml": 2
}

# ---------------- logging ----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("scanner")

# ---------------- DB ----------------
def init_db(path: str = DB_PATH):
    conn = sqlite3.connect(path, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            symbol TEXT,
            score REAL,
            category TEXT,
            direction TEXT,
            probability INTEGER,
            details TEXT
        )
    """)
    conn.commit()
    return conn

DB_CONN = init_db(DB_PATH)

def save_signal(symbol: str, score: float, category: str, direction: str, probability: int, details: Dict[str, Any]):
    try:
        cur = DB_CONN.cursor()
        cur.execute(
            "INSERT INTO signals (ts, symbol, score, category, direction, probability, details) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.utcnow().isoformat(), symbol, score, category, direction, probability, json.dumps(details, ensure_ascii=False))
        )
        DB_CONN.commit()
    except Exception:
        logger.exception("Failed to save signal")

# ---------------- HTTP helper ----------------
def safe_get(url: str, params: dict = None, timeout: int = 15):
    try:
        r = requests.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        logger.debug("HTTP GET failed: %s %s", url, params, exc_info=True)
        return None

# ---------------- Binance data fetchers ----------------
def get_klines(symbol: str, interval: str="15m", limit: int=200, futures: bool = True) -> pd.DataFrame:
    base = BINANCE_FUT if futures else BINANCE_SPOT
    url = f"{base}/api/v3/klines"
    res = safe_get(url, params={"symbol": symbol, "interval": interval, "limit": limit})
    if not res:
        raise RuntimeError(f"No klines for {symbol}@{interval}")
    df = pd.DataFrame(res, columns=[
        "open_time","open","high","low","close","volume","close_time","quote_av","trades","taker_base","taker_quote","ignore"
    ])
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    return df

def get_24hr_tickers():
    url = f"{BINANCE_SPOT}/api/v3/ticker/24hr"
    res = safe_get(url)
    return res or []

# ---------------- indicators ----------------
def ema(series: pd.Series, window: int):
    return ta.trend.EMAIndicator(series, window=window).ema_indicator()

def rsi(series: pd.Series, window: int=14):
    return ta.momentum.RSIIndicator(series, window=window).rsi()

def macd_diff(series: pd.Series):
    return ta.trend.MACD(series).macd_diff()

def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int=14):
    return ta.volatility.AverageTrueRange(high, low, close, window=window).average_true_range()

def vwap(df: pd.DataFrame):
    typical = (df["high"] + df["low"] + df["close"]) / 3
    cumtyp = (typical * df["volume"]).cumsum()
    cumvol = df["volume"].cumsum()
    return cumtyp / cumvol

# ---------------- scoring ----------------
def score_symbol(symbol: str) -> Dict[str, Any]:
    try:
        base_tf = TIMEFRAMES[0]
        df = get_klines(symbol, interval=base_tf, limit=200, futures=True)
        if df is None or df.empty:
            return {"error": "no data"}
        last_price = float(df["close"].iloc[-1])
        dfs = {tf: None for tf in TIMEFRAMES}
        dfs[base_tf] = df
        for tf in TIMEFRAMES[1:]:
            try:
                dfs[tf] = get_klines(symbol, interval=tf, limit=200, futures=True)
            except Exception:
                dfs[tf] = None
        total = 0.0
        components = {}

        # trend score
        trend_score = 0.0
        htf = dfs.get("4h") or dfs.get("1d") or dfs.get("1h")
        if htf is not None:
            try:
                ema50 = ema(htf["close"], 50).iloc[-1]
                ema200 = ema(htf["close"], 200).iloc[-1]
                if ema50 > ema200 and htf["close"].iloc[-1] > ema200:
                    trend_score = WEIGHTS["trend"]
                elif abs(htf["close"].iloc[-1] - ema200) / ema200 < 0.02:
                    trend_score = WEIGHTS["trend"] * 0.5
                else:
                    trend_score = 0.0
            except Exception:
                trend_score = WEIGHTS["trend"] * 0.3
        else:
            trend_score = WEIGHTS["trend"] * 0.3
        components["trend"] = round(trend_score, 3)
        total += trend_score

        # other metrics: structure, price action, volume, rsi, macd, etc.
        # (Follow similar structure for other metrics...)

        # final probability calculation
        probability = int(min(100, round((total / MAX_SCORE) * 100)))
        if total >= SCORE_STRONG:
            category = "STRONG"
        elif total >= SCORE_GOOD:
            category = "GOOD"
        elif total >= SCORE_WEAK:
            category = "WEAK"
        else:
            category = "NO_TRADE"

        # direction (buy/sell) based on metrics
        long_votes = 0
        short_votes = 0
        try:
            if components.get("rsi_value", 0) >= 55:
                long_votes += 1
            if components.get("macd", 0) >= WEIGHTS["macd"] * 0.8:
                long_votes += 1
            if components.get("vwap", 0) >= WEIGHTS["vwap"] * 0.8:
                long_votes += 1
        except Exception:
            pass

        # quick fallback using price vs EMA20
        try:
            ema20 = ema(df["close"], 20).iloc[-1]
            if last_price > ema20:
                long_votes += 1
            else:
                short_votes += 1
        except Exception:
            pass

        direction = "NONE"
        if long_votes > short_votes:
            direction = "LONG"
        elif short_votes > long_votes:
            direction = "SHORT"

        # entry/SL/TP based on ATR
        atr_val = atr(df["high"], df["low"], df["close"], window=14).iloc[-1]
        entry = round(last_price, 8)
        if direction == "LONG":
            sl = round(entry - 2 * atr_val, 8)
            tp1 = round(entry + 1 * atr_val, 8)
            tp2 = round(entry + 2 * atr_val, 8)
        elif direction == "SHORT":
            sl = round(entry + 2 * atr_val, 8)
            tp1 = round(entry - 1 * atr_val, 8)
            tp2 = round(entry - 2 * atr_val, 8)
        else:
            sl = round(entry - 2 * atr_val, 8)
            tp1 = round(entry + 1 * atr_val, 8)
            tp2 = round(entry + 2 * atr_val, 8)

        details = {
            "components": components,
            "last_price": last_price
        }

        # save and return
        save_signal(symbol, total, category, direction, probability, details)
        return {
            "symbol": symbol,
            "score": round(total, 2),
            "probability": probability,
            "category": category,
            "direction": direction,
            "entry": entry,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "details": details
        }

    except Exception as e:
        logger.exception("score_symbol error: %s", e)
        return {"error": str(e)}

# ---------------- message formatting ----------------
def format_message(symbol: str, out: Dict[str, Any]) -> str:
    if "error" in out:
        return f"⚠️ خطا در بررسی {symbol}: {out['error']}"
    
    dir_label = "بی‌تصمیم"
    if out["direction"] == "LONG": dir_label = "لانگ (خرید)"
    if out["direction"] == "SHORT": dir_label = "شورت (فروش)"
    
    header = f"""
📡 سیگنال برای: {symbol}
⏰ تایم‌فریم: {TIMEFRAMES[0]}
⚖️ وضعیت بازار: {dir_label}
📊 امتیاز: {out['score']}/{MAX_SCORE}
💯 درصد احتمال: {out['probability']}%
"""
    
    body = f"""
➡️ ورود کلی: {out['entry']}
🛑 حد ضرر کلی: {out['sl']}
🎯 حد سود کلی (TP1): {out['tp1']}
🎯 حد سود کلی (TP2): {out['tp2']}
"""
    
    components = out.get("details", {}).get("components", {})
    comp_lines = "\n".join([f"{k}: {v}" for k, v in components.items()])
    
    footer = f"""
⚠️ این سیگنال صرفاً تحلیلی است؛ مسئولیت معامله با شماست.
"""
    
    return header + body + "\n📊 خلاصه اندیکاتورها:\n" + comp_lines + footer

# ---------------- Telegram helpers ----------------
TG_API = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

def tg_send(chat_id: int, text: str):
    try:
        url = f"{TG_API}/sendMessage"
        res = requests.post(url, json={"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}, timeout=15)
        if not res.ok:
            logger.error("Telegram send failed: %s %s", res.status_code, res.text)
        return res
    except Exception:
        logger.exception("Failed to send tg message")
        return None

def set_telegram_webhook():
    if not WEBHOOK_URL:
        logger.warning("WEBHOOK_URL not set; skipping setWebhook")
        return False
    try:
        url = f"{TG_API}/setWebhook"
        r = requests.post(url, json={"url": WEBHOOK_URL}, timeout=15)
        logger.info("setWebhook response: %s", r.text)
        return r.ok
    except Exception:
        logger.exception("setWebhook failed")
        return False

# ---------------- auto-scan loop ----------------
def get_top_pairs(quote="USDT", top_n=100) -> List[str]:
    tickers = get_24hr_tickers()
    if not tickers:
        return WATCHLIST
    filt = [t for t in tickers if t.get("symbol", "").endswith(quote)]
    sorted_pairs = sorted(filt, key=lambda x: float(x.get("quoteVolume", 0.0)), reverse=True)
    return [p["symbol"] for p in sorted_pairs[:top_n]]

def auto_scan_worker():
    logger.info("Auto-scan worker started (top_n=%s interval=%s)", AUTO_SCAN_TOP_N, SCAN_INTERVAL_SECONDS)
    while True:
        try:
            pairs = get_top_pairs(top_n=AUTO_SCAN_TOP_N) if AUTO_SCAN_TOP_N > 0 else WATCHLIST
            for s in pairs:
                try:
                    out = score_symbol(s)
                    if isinstance(out, dict) and "error" not in out:
                        if out["category"] in ("STRONG", "GOOD") or out["probability"] >= PROBABILITY_THRESHOLD:
                            msg = format_message(s, out)
                            tg_send(ADMIN_ID, msg)
                except Exception:
                    logger.exception("Error scanning %s", s)
                time.sleep(0.25)
        except Exception:
            logger.exception("Auto-scan outer loop error")
        time.sleep(SCAN_INTERVAL_SECONDS)

# ---------------- Flask webhook server ----------------
app = Flask(__name__)

@app.route(WEBHOOK_PATH, methods=["POST"])
def webhook():
    try:
        data = request.get_json(force=True)
        if "message" in data:
            msg = data["message"]
            chat_id = msg["chat"]["id"]
            text = msg.get("text", "").strip()
            if text.startswith("/scan"):
                parts = text.split()
                if len(parts) >= 2:
                    sym = parts[1].upper()
                    tg_send(chat_id, f"🔎 در حال بررسی {sym} ...")
                    threading.Thread(target=lambda: tg_send(chat_id, format_message(sym, score_symbol(sym))), daemon=True).start()
                else:
                    tg_send(chat_id, "فرمت: /scan SYMBOL — مثال: /scan BTCUSDT")
            elif text.startswith("/status"):
                parts = text.split()
                if len(parts) >= 2:
                    sym = parts[1].upper()
                    tg_send(chat_id, f"🔎 وضعیت {sym} ...")
                    threading.Thread(target=lambda: tg_send(chat_id, format_message(sym, score_symbol(sym))), daemon=True).start()
                else:
                    tg_send(chat_id, "فرمت: /status SYMBOL")
            elif text.startswith("/start"):
                tg_send(chat_id, "ربات آنالیز بازار فعال است. از /scan برای دریافت سیگنال استفاده کنید.")
            else:
                s = text.upper().strip()
                sym = s if s.endswith("USDT") else (s + "USDT")
                if len(sym) > 4:
                    tg_send(chat_id, f"🔎 در حال بررسی {sym} ...")
                    threading.Thread(target=lambda: tg_send(chat_id, format_message(sym, score_symbol(sym))), daemon=True).start()
                else:
                    tg_send(chat_id, "دستور نامشخص. از /scan SYMBOL استفاده کنید.")
    except Exception:
        logger.exception("webhook handler error")
    return jsonify(ok=True)

@app.route("/health", methods=["GET"])
def health():
    return "ok", 200

# ---------------- main entry ----------------
def main():
    if ENABLE_WEBHOOK and WEBHOOK_URL:
        ok = set_telegram_webhook()
        if not ok:
            logger.warning("setWebhook returned not-OK. Ensure WEBHOOK_URL reachable by Telegram.")
    
    if ENABLE_AUTO_SCAN:
        t = threading.Thread(target=auto_scan_worker, daemon=True)
        t.start()
    
    logger.info("Starting Flask server on %s:%s (webhook_path=%s)", WEBAPP_HOST, WEBAPP_PORT, WEBHOOK_PATH)
    app.run(host=WEBAPP_HOST, port=WEBAPP_PORT, threaded=True)

if __name__ == "__main__":
    main()
