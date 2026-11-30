"""每日信号生成。

回测验证过的策略，在最新一根 K 线上跑一遍，得到：
  买入候选 —— 按策略 score 排序，附带买入理由和参考仓位
  卖出提醒 —— 只针对你在 positions 表里登记的实际持仓

注意信号是**收盘后**产生、**次日**执行的，和回测口径一致。盘中跑出来的信号
用的是未走完的 K 线，会失真——所以默认只用已收盘的最后一个交易日。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import LOT_SIZE
from .data import source, store, universe
from .strategies import base as base_mod
from .strategies.base import Strategy, blend_score_fields, candidate_sort_key


@dataclass
class SignalConfig:
    max_candidates: int = 10
    portfolio_value: float = 200_000.0
    max_positions: int = 5
    allow_partial_bar: bool = False   # 是否允许用尚未走完的当日 K 线


def _latest_usable_date(allow_partial: bool = False) -> tuple[str | None, bool]:
    """返回 (可用的最后交易日, 是否跳过了当日未完成的 K 线)。

    盘中同步会把没走完的当日 K 线写进库里：成交量只有半天的量，量比会被系统性压低，
    所有带量能条件的策略都会给不出信号。所以默认只用**已收盘**的交易日。
    """
    days = store.trading_days()
    if not days:
        return None, False
    last = days[-1]
    if allow_partial:
        return last, False
    if last == datetime.now().strftime("%Y-%m-%d") and not source.market_closed_today():
        return (days[-2] if len(days) >= 2 else None), True
    # 中断的同步会在库尾留下只有几只股票的残日。上面那条只防"今天未收盘"，
    # 防不住几天前留下的残日——那种情况下几千只会被当成当日停牌，
    # 候选静默缩成几只。这里回退到最后一个数据完整的交易日。
    complete = store.last_complete_day()
    if complete and complete != last:
        return complete, True
    return last, False


# 界面上展示的四列指标，不参与选股
_DISPLAY = (("ma20", 2), ("rsi14", 1), ("vol_ratio", 2), ("atr_pct", 4))


def _fill_display_indicators(buys: list[dict], raw: pd.DataFrame) -> None:
    """给最终入选的候选补上展示用指标。

    策略可以声明只算自己用得到的指标（Strategy.indicators），growth_value 就
    一个技术指标都不算。但界面那张表要显示 MA20/RSI/量比/ATR%——缺了会变成
    一排空白，看起来像数据有问题。这里只对最终的十来只重算一遍，代价可忽略，
    而且**不会**因此影响选股：这四列从来不参与排序。
    """
    todo = [b for b in buys if any(k not in b["_row"].index for k, _ in _DISPLAY)]
    full = {}
    if todo:
        want = [k for k, _ in _DISPLAY]
        sub = raw[raw["code"].isin([b["code"] for b in todo])]
        for code, g in store.iter_stocks(sub):
            if len(g):
                full[code] = ind.add_common(g, want).iloc[-1]
    for b in buys:
        r = full.get(b["code"], b["_row"])
        for key, nd in _DISPLAY:
            v = r.get(key, float("nan"))
            b[key] = round(float(v), nd)


def generate(strategy: Strategy, flt: universe.UniverseFilter | None = None,
             cfg: SignalConfig | None = None, as_of: str | None = None) -> dict:
    """跑一遍策略，返回买入候选与持仓卖出提醒。"""
    cfg = cfg or SignalConfig()
    skipped_partial = False
    if as_of is None:
        as_of, skipped_partial = _latest_usable_date(cfg.allow_partial_bar)
    if as_of is None:
        return {"error": "本地还没有行情数据，请先运行数据同步"}

    uni = universe.build(flt, as_of=as_of)
    name_map = dict(zip(uni["code"], uni["name"]))
    held = store.list_positions()
    held_codes = set(held["code"].astype(str)) if not held.empty else set()
    for code, name in zip(held["code"], held["name"]):
        name_map.setdefault(code, name or code)

    # 持仓可能已经掉出股票池（比如被 ST 了），但仍需要给出卖出提醒
    eligible_codes = set(uni["code"])
    if not eligible_codes and not held_codes:
        return {"error": "股票池为空，请放宽过滤条件或先同步行情"}
    codes = sorted(eligible_codes | held_codes)
    # 只加载够算指标的窗口，不要拉全部历史（全市场几百万行，白等好几分钟）。
    # 窗口长度问策略要：参数可调的策略把慢线设到 250 时，需要的历史远超默认值。
    need_days = max(600, int(strategy.warmup_bars() * 1.5) + 60)
    load_start = (pd.Timestamp(as_of) - pd.Timedelta(days=need_days)).strftime("%Y-%m-%d")
    raw = store.load_daily(codes=codes, start=load_start, end=as_of)
    min_bars = max(130, int(strategy.warmup_bars() * 0.9))
    if raw.empty:
        return {"error": "没有可用于计算的行情数据"}

    # 大盘择时：关闭时只报卖出提醒，不给买入候选——与回测口径一致
    days = store.trading_days(end=as_of)
    reg = strategy.market_regime(days)
    regime_on = True if reg is None else bool(reg.iloc[-1])

    # 择时依据的指数数据必须跟得上，否则会拿几天前的旧行情决定今天开不开仓
    regime_stale = None
    if reg is not None:
        idx_last = base_mod.index_last_date("IDX000300")
        if idx_last is None or idx_last < as_of:
            regime_stale = idx_last

    # 用基本面打分的策略：库里财报落后于应有的报告期时必须说出来。
    # 过期财报不会让任何东西报错，只会让候选名单悄悄变成另一份。
    fund_stale = None
    if getattr(strategy, "uses_fundamentals", False):
        from .data import fundamental
        fund_stale = fundamental.staleness(as_of)

    # 打分型策略的分数要等拿齐全部股票后再横截面合成，见 blend_score_fields。
    # 用股票池中算得出信号的股票排名，不把仅为卖出提醒加载的持仓混进去。
    score_fields = list(getattr(strategy, "score_fields", None) or [])
    field_vals: dict[str, dict[str, float]] = {}

    buys, sells, errors = [], [], 0
    for code, g in store.iter_stocks(raw):
        if len(g) < min_bars or g["date"].iloc[-1].strftime("%Y-%m-%d") != as_of:
            continue                      # 数据不足或当日停牌
        try:
            d = strategy.prepare(g)
            row = d.iloc[-1]
            eligible = code in eligible_codes
            entry = eligible and bool(strategy.entry(d).iloc[-1])
            score = float(strategy.score(d).iloc[-1]) if eligible else 0.0
            exit_ = bool(strategy.exit(d).iloc[-1])
            if score_fields and eligible:
                field_vals[code] = {col: float(row[col]) for col, _w in score_fields
                                    if col in row.index}
            if regime_on and entry and code not in held_codes:
                buys.append({
                    "code": code,
                    "name": name_map.get(code, code),
                    "price": round(float(row["close"]), 2),
                    "score": score,
                    "reason": strategy.reason(row, "BUY"),
                    "_row": row,
                })
            if code in held_codes and exit_:
                sells.append({
                    "code": code,
                    "name": name_map.get(code, code),
                    "price": round(float(row["close"]), 2),
                    "reason": strategy.reason(row, "SELL"),
                })
        except Exception:
            errors += 1
            continue

    if score_fields:
        scores = blend_score_fields(field_vals, score_fields)
        for b in buys:
            b["score"] = scores.get(b["code"], 0.0)
    buys.sort(key=lambda x: candidate_sort_key(x["score"], x["code"]))
    buys = buys[: cfg.max_candidates]
    _fill_display_indicators(buys, raw)
    for b in buys:
        b.pop("_row", None)

    # 给出参考手数，省得自己按计算器
    budget = cfg.portfolio_value / max(cfg.max_positions, 1)
    for b in buys:
        shares = int(budget / b["price"] // LOT_SIZE) * LOT_SIZE
        b["suggest_shares"] = shares
        b["suggest_amount"] = round(shares * b["price"], 2)
        b["score"] = round(b["score"], 4) if np.isfinite(b["score"]) else 0.0
        # 一手都买不起时必须说清楚。高价股（如 400 元/股需 4 万一手）在每仓预算
        # 之下会向下取整成 0 手——直接显示"建议 0 股"等于给了个无法执行的建议。
        b["affordable"] = shares > 0
        b["min_amount"] = round(LOT_SIZE * b["price"], 2)
        if shares == 0:
            b["note"] = (f"每仓预算 {budget:,.0f} 元买不起一手"
                         f"（1 手 = {LOT_SIZE} 股 × {b['price']:.2f} "
                         f"= {b['min_amount']:,.0f} 元）")

    return {
        "as_of": as_of,
        "strategy": strategy.name,
        "strategy_label": strategy.label,
        "params": strategy.params,
        "universe_size": int(len(uni)),
        "buys": buys,
        "sells": sells,
        "errors": errors,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "skipped_partial_bar": skipped_partial,
        "regime_on": regime_on,
        "regime_note": (
            (f"⚠ {fund_stale}　" if fund_stale else "")
            + (f"⚠ 大盘择时依据的沪深300 数据只到 {regime_stale or '（缺失）'}，"
             f"晚于当前的 {as_of}，择时判断用的是旧行情。请先跑一次"
             f"「数据管理 → 增量同步」再看信号。" if regime_stale else "")
            + ("" if regime_on else
               "大盘择时判定为空头，本策略今日不开新仓——"
               "买入候选为空是策略的设计行为，不是没扫到。")),
        "note": ("信号基于收盘价产生，参考次日开盘执行——与回测口径一致。"
                 + ("　今日尚未收盘，当日 K 线不完整（成交量只有半天的量，"
                    "会把量比压低到几乎所有量能条件都不成立），"
                    f"因此本次用的是上一个已收盘交易日 {as_of} 的数据。"
                    if skipped_partial else "")),
    }


def persist(result: dict) -> int:
    """把信号写进 signal_log，方便日后回看"当时为什么给了这个信号"。"""
    if "error" in result:
        return 0
    rows = []
    for action, key in (("BUY", "buys"), ("SELL", "sells")):
        for item in result.get(key, []):
            rows.append({
                "date": result["as_of"], "strategy": result["strategy"],
                "code": item["code"], "name": item["name"], "action": action,
                "price": item["price"], "reason": item["reason"],
            })
    return store.log_signals(rows)

