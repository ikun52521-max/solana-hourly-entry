"""Hourly Solana bars bot: breadth-scaled momentum rotation.

Idea, in one paragraph: over a short forward window the cheapest edge is
staying invested in whatever is already trending, sized by how broad the
trend is across the universe, and stepping aside when breadth collapses.
Each rebalance (every 6 hourly bars, plus the first tradable bar) scores
every symbol by multi-horizon momentum divided by realized volatility,
keeps the best few with a positive score, weights them by inverse
volatility under the per-symbol cap, and scales total exposure by market
breadth. A per-position stop and a portfolio drawdown brake limit damage
when the trend read is wrong. Everything is deterministic: no clock, no
randomness, no environment reads.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

REBALANCE_EVERY = 6          # bars between target-weight refreshes
TOP_N = 4                    # symbols held at once
MIN_TRADE_FRAC = 0.015       # ignore rebalances smaller than 1.5% of equity
STOP_LOSS = 0.09             # sell a position down this much from its cost
DD_BRAKE = 0.12              # halve exposure past this portfolio drawdown
SLIPPAGE_BPS = 300           # generous bound; impact on these pools is small

closes = {}                  # symbol -> list of float closes (scaled prices)
peak_equity = 0
last_rebalance_seq = -10**9


def log_returns(series):
    out = []
    for i in range(1, len(series)):
        if series[i - 1] > 0 and series[i] > 0:
            out.append(math.log(series[i] / series[i - 1]))
    return out


def realized_vol(series, window=24):
    rets = log_returns(series[-(window + 1):])
    if len(rets) < 3:
        return 0.02
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.002)


def momentum(series, horizon):
    if len(series) <= horizon or series[-1 - horizon] <= 0:
        return None
    return math.log(series[-1] / series[-1 - horizon])


def ema(series, span):
    if not series:
        return None
    k = 2.0 / (span + 1.0)
    value = series[0]
    for price in series[1:]:
        value = price * k + value * (1.0 - k)
    return value


def score_symbol(series):
    """Risk-adjusted momentum; None when there is not enough history."""
    parts = []
    for horizon, weight in ((3, 0.25), (6, 0.35), (12, 0.25), (24, 0.15)):
        m = momentum(series, horizon)
        if m is not None:
            parts.append((m / math.sqrt(horizon), weight))
    if not parts:
        return None
    total_weight = sum(w for _, w in parts)
    drift = sum(m * w for m, w in parts) / total_weight
    vol = realized_vol(series)
    trend = ema(series, 12)
    trend_bonus = 0.0
    if trend and series[-1] > 0:
        trend_bonus = 0.15 * math.log(series[-1] / trend)
    return (drift + trend_bonus) / vol, vol


def target_weights(state):
    scored = []
    breadth_hits = 0
    breadth_total = 0
    for symbol in sorted(state.symbols):
        series = closes.get(symbol, [])
        if len(series) < 4:
            continue
        result = score_symbol(series)
        if result is None:
            continue
        score, vol = result
        scored.append((symbol, score, vol))
        breadth_total += 1
        trend = ema(series, 12)
        if trend and series[-1] > trend:
            breadth_hits += 1
    if not scored or breadth_total == 0:
        return {}
    breadth = breadth_hits / breadth_total
    # Exposure follows breadth: mostly invested in a broad uptrend,
    # mostly cash when almost nothing is above its trend line.
    exposure = 0.20 + 0.75 * breadth
    if peak_equity > 0 and state.equity < peak_equity * (1.0 - DD_BRAKE):
        exposure *= 0.5
    scored.sort(key=lambda item: (-item[1], item[0]))
    chosen = [item for item in scored[:TOP_N] if item[1] > 0]
    if not chosen:
        # Nothing trends up: park a small slice in the least-bad name so
        # the book still participates if the tape turns, else stay cash.
        best = scored[0]
        return {best[0]: 0.15} if best[1] > -0.5 else {}
    inv_vol = {symbol: 1.0 / vol for symbol, _, vol in chosen}
    total = sum(inv_vol.values())
    cap = state.hello["caps"]["max_weight_bps"] / 10000.0
    weights = {}
    for symbol, _, _ in chosen:
        weights[symbol] = min(cap, exposure * inv_vol[symbol] / total)
    return weights


def on_batch(state, batch):
    global peak_equity, last_rebalance_seq
    for bar in batch["bars"]:
        closes.setdefault(bar["symbol"], []).append(float(bar["c"]))
    if state.equity > peak_equity:
        peak_equity = state.equity
    if state.warming_up:
        return []

    orders = []
    # Stop-loss first: it runs every bar, not just on rebalance bars.
    stopped = set()
    for symbol in sorted(state.positions):
        holding = state.positions[symbol]
        value = state.value(symbol, holding.qty)
        if holding.cost > 0 and value < holding.cost * (1.0 - STOP_LOSS):
            orders.append({
                "side": "sell",
                "symbol": symbol,
                "qty": holding.qty,
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            stopped.add(symbol)

    due = state.seq - last_rebalance_seq >= REBALANCE_EVERY
    if not due and state.positions:
        return orders
    if max((len(s) for s in closes.values()), default=0) < 4:
        return orders
    last_rebalance_seq = state.seq

    weights = target_weights(state)
    equity = state.equity
    if equity <= 0:
        return orders
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    sells = []
    buys = []
    for symbol in sorted(state.symbols):
        if symbol in stopped:
            continue
        holding = state.positions.get(symbol)
        held_value = state.value(symbol, holding.qty) if holding else 0
        target_value = int(equity * weights.get(symbol, 0.0))
        delta = target_value - held_value
        if abs(delta) < max(min_notional, int(equity * MIN_TRADE_FRAC)):
            continue
        if delta < 0 and holding and held_value > 0:
            qty = holding.qty if target_value == 0 else int(holding.qty * (-delta) / held_value)
            if qty > 0:
                sells.append({
                    "side": "sell",
                    "symbol": symbol,
                    "qty": qty,
                    "max_slippage_bps": SLIPPAGE_BPS,
                })
        elif delta > 0:
            buys.append((symbol, delta))
    orders.extend(sells)
    # Buys are limited to cash on hand; sell proceeds land next bar, so a
    # rotation completes over two bars rather than overdrawing.
    cash = state.cash
    for symbol, amount in buys:
        spend = min(amount, cash, state.weight_room(symbol))
        # Thin pools tax size through price impact; skip a buy whose
        # modelled impact would eat more than 1.5% before it starts.
        impact = state.impact_bps(symbol, spend)
        if impact is not None and impact > 150:
            continue
        if spend >= min_notional:
            orders.append({
                "side": "buy",
                "symbol": symbol,
                "notional_quote_units": spend,
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            cash -= spend
    return orders[: state.hello["caps"]["max_orders_per_bar"]]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
