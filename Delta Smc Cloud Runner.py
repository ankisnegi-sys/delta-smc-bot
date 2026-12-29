```python
"""
Delta Exchange India - SMC v3 Cloud Runner (SINGLE ACTIVE TRADE EDITION)
========================================================================
Persists pending_order, active_trade, and cooldown_until in bot_state.json.
Strictly blocks ALL overlapping signals on BTCUSD & ETHUSD until the current
limit order expires (60m) or the active trade hits SL / BE / TP / News Exit.
"""

import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
CHAT_ID = os.environ.get("CHAT_ID", "")

CONFIG = {
    "symbols": ["BTCUSD", "ETHUSD"],
    "capital_inr": 1000.0,
    "max_sl_inr": 50.0,
    "target_inr": 150.0,
    "move_sl_to_be_at_r": 2.0,
    "max_fee_pct_of_sl": 0.12,          # Fee-Guard: max INR 6 round-trip fee+GST
    "max_leverage": 15.0,
    "max_signals_per_day": 3,
    "limit_expiry_minutes": 60,
    "post_trade_cooldown_minutes": 30,
    "usd_to_inr": 93.5,
    "news_blackout_minutes": 10,
    "session_start_ist": 12,
    "session_end_ist": 24,
    "gst_rate": 0.18,
    "swing_lookback": 10,
    "sl_atr_buffer": 0.35,
}

CONTRACT_SPECS = {
    "BTCUSD": {"lot_size": 0.001, "maker_fee": 0.0002, "taker_fee": 0.0005, "min_sl_pct": 0.0028},
    "ETHUSD": {"lot_size": 0.01,  "maker_fee": 0.0002, "taker_fee": 0.0005, "min_sl_pct": 0.0030},
}

HIGH_IMPACT_NEWS_UTC = [
    ("2027-01-08 13:30", "US Non-Farm Payrolls (NFP)"),
    ("2027-01-13 13:30", "US CPI Inflation"),
    ("2027-01-14 13:30", "US PPI"),
    ("2027-01-27 19:00", "FOMC Rate Decision"),
    ("2027-01-27 19:30", "FOMC Press Conference"),
    ("2027-01-28 13:30", "US GDP & Core PCE"),
    ("2027-02-05 13:30", "US Non-Farm Payrolls (NFP)"),
    ("2027-02-11 13:30", "US CPI Inflation"),
    ("2027-02-25 13:30", "US GDP & Core PCE"),
    ("2027-03-05 13:30", "US Non-Farm Payrolls (NFP)"),
    ("2027-03-10 13:30", "US CPI Inflation"),
    ("2027-03-17 18:00", "FOMC Rate Decision"),
    ("2027-03-17 18:30", "FOMC Press Conference"),
]

NEWS_EVENTS = [
    (datetime.strptime(ts, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc), label)
    for ts, label in HIGH_IMPACT_NEWS_UTC
]

DELTA_BASE_URL = "https://api.india.delta.exchange/v2"
IST_OFFSET = timedelta(hours=5, minutes=30)
STATE_FILE = "bot_state.json"


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                data.setdefault("pending_order", None)
                data.setdefault("active_trade", None)
                data.setdefault("cooldown_until", None)
                data.setdefault("last_candle", {})
                data.setdefault("daily_date", "")
                data.setdefault("daily_count", 0)
                data.setdefault("in_news", False)
                return data
        except Exception:
            pass
    return {
        "pending_order": None,
        "active_trade": None,
        "cooldown_until": None,
        "last_candle": {},
        "daily_date": "",
        "daily_count": 0,
        "in_news": False,
    }


def save_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_telegram(text: str):
    if not BOT_TOKEN or not CHAT_ID:
        print("[PREVIEW]\n" + text)
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"}, timeout=10)


def fetch_recent_candles(symbol: str, hours: int = 72) -> pd.DataFrame:
    end_ts = int(time.time())
    start_ts = end_ts - hours * 3600
    params = {"resolution": "5m", "symbol": symbol, "start": start_ts, "end": end_ts}
    resp = requests.get(f"{DELTA_BASE_URL}/history/candles", params=params, timeout=15)
    rows = resp.json().get("result", [])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df.iloc[:-1].reset_index(drop=True) if len(df) > 1 else df


def check_news_blackout(now_utc: datetime):
    buf = timedelta(minutes=CONFIG["news_blackout_minutes"])
    for news_dt, label in NEWS_EVENTS:
        if (news_dt - buf) <= now_utc <= (news_dt + buf):
            return True, f"{label} ({(news_dt + IST_OFFSET).strftime('%d %b, %H:%M IST')})"
    return False, None


def evaluate_latest_signal(symbol: str, df_5m: pd.DataFrame):
    if df_5m is None or len(df_5m) < 120:
        return None
    df = df_5m.copy().set_index("timestamp")
    df_15m = df.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df_15m["ema20"] = df_15m["close"].ewm(span=20, adjust=False).mean()
    df_15m["ema50"] = df_15m["close"].ewm(span=50, adjust=False).mean()
    df_15m["htf_bias"] = np.where(
        (df_15m["ema20"] > df_15m["ema50"]) & (df_15m["close"] > df_15m["ema20"]), 1,
        np.where((df_15m["ema20"] < df_15m["ema50"]) & (df_15m["close"] < df_15m["ema20"]), -1, 0),
    )
    df["htf_bias"] = df_15m["htf_bias"].shift(1).fillna(0).reindex(df.index, method="ffill").fillna(0)
    df = df.reset_index()

    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean().bfill()

    lb = CONFIG["swing_lookback"]
    df["swing_low"] = df["low"].rolling(lb).min().shift(1)
    df["swing_high"] = df["high"].rolling(lb).max().shift(1)
    body = (df["close"] - df["open"]).abs()
    df["bull_sweep"] = (df["low"] < df["swing_low"]) & (df["close"] > df["swing_low"]) & (df["close"] > df["open"])
    df["bear_sweep"] = (df["high"] > df["swing_high"]) & (df["close"] < df["swing_high"]) & (df["close"] < df["open"])
    df["bull_bos"] = (df["close"] > df["swing_high"]) & (df["close"] > df["open"]) & (body >= 0.6 * df["atr"])
    df["bear_bos"] = (df["close"] < df["swing_low"]) & (df["close"] < df["open"]) & (body >= 0.6 * df["atr"])
    df["bull_fvg"] = df["low"] > df["high"].shift(2)
    df["bull_fvg_mid"] = (df["low"] + df["high"].shift(2)) / 2.0
    df["bear_fvg"] = df["high"] < df["low"].shift(2)
    df["bear_fvg_mid"] = (df["high"] + df["low"].shift(2)) / 2.0
    df["recent_bull_bos"] = df["bull_bos"].rolling(3).max().fillna(0).astype(bool)
    df["recent_bear_bos"] = df["bear_bos"].rolling(3).max().fillna(0).astype(bool)

    bar = df.iloc[-1]
    spec = CONTRACT_SPECS[symbol]
    atr_buf = float(bar["atr"]) * CONFIG["sl_atr_buffer"]
    side = setup_name = entry_px = sl_px = None

    if bar["htf_bias"] == 1:
        if bar["bull_fvg"] and bar["recent_bull_bos"]:
            side, setup_name, entry_px, sl_px = "LONG", "BOS + FVG", float(bar["bull_fvg_mid"]), float(bar["swing_low"]) - atr_buf
        elif bar["bull_sweep"]:
            side, setup_name, entry_px, sl_px = "LONG", "SWEEP + OB", float((bar["high"] + bar["low"]) / 2.0), float(bar["low"]) - atr_buf
    elif bar["htf_bias"] == -1:
        if bar["bear_fvg"] and bar["recent_bear_bos"]:
            side, setup_name, entry_px, sl_px = "SHORT", "BOS + FVG", float(bar["bear_fvg_mid"]), float(bar["swing_high"]) + atr_buf
        elif bar["bear_sweep"]:
            side, setup_name, entry_px, sl_px = "SHORT", "SWEEP + OB", float((bar["high"] + bar["low"]) / 2.0), float(bar["high"]) + atr_buf

    if side is None:
        return None
    sl_dist = abs(entry_px - sl_px)
    if sl_dist <= 0 or (sl_dist / entry_px) < spec["min_sl_pct"]:
        return None

    usd_inr = CONFIG["usd_to_inr"]
    gst_mult = 1.0 + CONFIG["gst_rate"]
    notional_lot = entry_px * spec["lot_size"] * usd_inr
    fee_lot = notional_lot * (spec["maker_fee"] + spec["taker_fee"]) * gst_mult
    risk_lot = (sl_dist * spec["lot_size"] * usd_inr) + fee_lot
    if risk_lot > CONFIG["max_sl_inr"]:
        return None

    contracts = min(
        int(math.floor(CONFIG["max_sl_inr"] / risk_lot)),
        int(math.floor((CONFIG["capital_inr"] * CONFIG["max_leverage"]) / notional_lot)),
    )
    if contracts < 1 or (fee_lot * contracts) > (CONFIG["max_sl_inr"] * CONFIG["max_fee_pct_of_sl"]):
        return None

    rr = CONFIG["target_inr"] / CONFIG["max_sl_inr"]
    tp_px = entry_px + sl_dist * rr if side == "LONG" else entry_px - sl_dist * rr
    be_px = entry_px + sl_dist * CONFIG["move_sl_to_be_at_r"] if side == "LONG" else entry_px - sl_dist * CONFIG["move_sl_to_be_at_r"]

    return {
        "symbol": symbol,
        "candle_ts": str(bar["timestamp"]),
        "side": side,
        "setup": setup_name,
        "entry": round(entry_px, 2),
        "sl": round(sl_px, 2),
        "tp": round(tp_px, 2),
        "be_trigger": round(be_px, 2),
        "be_moved": False,
        "contracts": contracts,
        "lot_qty": round(contracts * spec["lot_size"], 4),
        "risk_inr": round(risk_lot * contracts, 2),
        "fee_inr": round(fee_lot * contracts, 2),
        "margin_inr": round((notional_lot * contracts) / CONFIG["max_leverage"], 2),
    }


def manage_open_position(state: dict, df_by_sym: dict, now_utc: datetime) -> bool:
    """Returns True if scanner is LOCKED (pending order, active trade, or cooldown)."""
    pending = state.get("pending_order")
    if pending is not None:
        sym = pending["symbol"]
        expires_at = datetime.fromisoformat(pending["expires_at"])
        if now_utc >= expires_at:
            send_telegram(
                f"⏳ <b>LIMIT ORDER EXPIRED</b> — {sym} ({pending['side']}) @ ${pending['entry']}\n"
                "Cancel order in Delta app. Scanner unlocked."
            )
            state["pending_order"] = None
            return False

        if sym in df_by_sym and not df_by_sym[sym].empty:
            bar = df_by_sym[sym].iloc[-1]
            filled = (
                (pending["side"] == "LONG" and bar["low"] <= pending["entry"])
                or (pending["side"] == "SHORT" and bar["high"] >= pending["entry"])
            )
            if filled:
                state["active_trade"] = pending
                state["pending_order"] = None
                send_telegram(
                    f"✅ <b>LIMIT ORDER FILLED — TRADE ACTIVE!</b>\n"
                    f"Pair: {sym} ({pending['side']}) @ ${pending['entry']}\n"
                    f"SL: ${pending['sl']} | TP: ${pending['tp']}\n"
                    "<i>All new signals paused until this trade closes.</i>"
                )
        return True

    active = state.get("active_trade")
    if active is not None:
        sym = active["symbol"]
        if sym in df_by_sym and not df_by_sym[sym].empty:
            bar = df_by_sym[sym].iloc[-1]
            closed_msg = None

            if active["side"] == "LONG":
                if bar["low"] <= active["sl"]:
                    tag = "🛡 BE HIT" if active["be_moved"] else "🛑 SL HIT"
                    closed_msg = f"{tag} — {sym} LONG @ ${active['sl']}"
                elif bar["high"] >= active["tp"]:
                    closed_msg = f"🎯 <b>TARGET (1:3) HIT!</b> — {sym} LONG @ ${active['tp']}"
                elif (not active["be_moved"]) and bar["high"] >= active["be_trigger"]:
                    active["sl"] = round(active["entry"] * 1.001, 2)
                    active["be_moved"] = True
                    send_telegram(
                        f"🛡 <b>MOVE SL TO BREAKEVEN (+2.0R)</b>\n"
                        f"{sym} LONG hit ${active['be_trigger']} — shift SL to <b>${active['sl']}</b>"
                    )
            else:
                if bar["high"] >= active["sl"]:
                    tag = "🛡 BE HIT" if active["be_moved"] else "🛑 SL HIT"
                    closed_msg = f"{tag} — {sym} SHORT @ ${active['sl']}"
                elif bar["low"] <= active["tp"]:
                    closed_msg = f"🎯 <b>TARGET (1:3) HIT!</b> — {sym} SHORT @ ${active['tp']}"
                elif (not active["be_moved"]) and bar["low"] <= active["be_trigger"]:
                    active["sl"] = round(active["entry"] * 0.999, 2)
                    active["be_moved"] = True
                    send_telegram(
                        f"🛡 <b>MOVE SL TO BREAKEVEN (+2.0R)</b>\n"
                        f"{sym} SHORT hit ${active['be_trigger']} — shift SL to <b>${active['sl']}</b>"
                    )

            if closed_msg is not None:
                send_telegram(f"{closed_msg}\nCooldown: {CONFIG['post_trade_cooldown_minutes']} min, then scanner unlocks.")
                state["active_trade"] = None
                state["cooldown_until"] = (now_utc + timedelta(minutes=CONFIG["post_trade_cooldown_minutes"])).isoformat()
                return True
        return True

    if state.get("cooldown_until"):
        cd_until = datetime.fromisoformat(state["cooldown_until"])
        if now_utc < cd_until:
            return True
        state["cooldown_until"] = None

    return False


def main():
    now_utc = datetime.now(timezone.utc)
    today_ist = str((now_utc + IST_OFFSET).date())
    ist_hour = (now_utc + IST_OFFSET).hour
    state = load_state()

    if state.get("daily_date") != today_ist:
        state["daily_date"] = today_ist
        state["daily_count"] = 0

    blocked, news_label = check_news_blackout(now_utc)
    if blocked:
        if not state.get("in_news"):
            had_open = state.get("active_trade") or state.get("pending_order")
            state["active_trade"] = None
            state["pending_order"] = None
            extra = " Active trade/limit cleared!" if had_open else ""
            send_telegram(f"⚠️ <b>NEWS BLACKOUT ON (±10 min)</b>\nEvent: {news_label}.{extra}\nClose trades & cancel pending orders.")
            state["in_news"] = True
        save_state(state)
        return
    elif state.get("in_news"):
        send_telegram("✅ <b>News Blackout Over</b> — Cloud SMC Scanner resumed.")
        state["in_news"] = False

    df_by_sym = {}
    new_syms = []
    for sym in CONFIG["symbols"]:
        df = fetch_recent_candles(sym)
        if df.empty:
            continue
        df_by_sym[sym] = df
        ts_str = str(df["timestamp"].iloc[-1])
        if state["last_candle"].get(sym) != ts_str:
            state["last_candle"][sym] = ts_str
            new_syms.append(sym)

    locked = manage_open_position(state, df_by_sym, now_utc)
    if locked:
        print("Scanner LOCKED (active/pending trade or cooldown).")
        save_state(state)
        return

    if not (CONFIG["session_start_ist"] <= ist_hour < CONFIG["session_end_ist"]):
        print(f"Outside IST session ({ist_hour}:xx IST).")
        save_state(state)
        return

    if state["daily_count"] >= CONFIG["max_signals_per_day"]:
        print("Daily signal limit reached.")
        save_state(state)
        return

    for sym in new_syms:
        sig = evaluate_latest_signal(sym, df_by_sym[sym])
        if sig is not None:
            state["daily_count"] += 1
            sig["expires_at"] = (now_utc + timedelta(minutes=CONFIG["limit_expiry_minutes"])).isoformat()
            state["pending_order"] = sig
            icon = "🟢" if sig["side"] == "LONG" else "🔴"
            ist_time = (pd.Timestamp(sig["candle_ts"]) + IST_OFFSET).strftime("%d %b %H:%M IST")
            send_telegram(
                f"{icon} <b>DELTA SMC v3 SIGNAL ({state['daily_count']}/{CONFIG['max_signals_per_day']})</b>\n"
                f"━━━━━━━━━━━━━━\n"
                f"<b>Pair:</b> {sig['symbol']} ({sig['side']})\n"
                f"<b>Setup:</b> {sig['setup']}\n"
                f"<b>Order:</b> LIMIT ORDER (Valid 60 min)\n"
                f"<b>Entry:</b> ${sig['entry']}\n"
                f"<b>SL:</b> ${sig['sl']}\n"
                f"<b>TP (1:3):</b> ${sig['tp']}\n"
                f"<b>Move SL to BE at:</b> ${sig['be_trigger']} (+2.0R)\n"
                f"━━━━━━━━━━━━━━\n"
                f"<b>Qty:</b> {sig['contracts']} contract(s) ({sig['lot_qty']})\n"
                f"<b>Max Risk:</b> ₹{sig['risk_inr']} / ₹{CONFIG['max_sl_inr']:.0f}\n"
                f"<b>Est. Fee+GST:</b> ₹{sig['fee_inr']} | Margin: ₹{sig['margin_inr']}\n"
                f"<i>Candle: {ist_time} | Scanner LOCKED until this trade closes</i>"
            )
            break

    save_state(state)
    print(f"Cloud check complete at {now_utc.strftime('%H:%M UTC')} (daily signals: {state['daily_count']})")


if __name__ == "__main__":
    main()
```
