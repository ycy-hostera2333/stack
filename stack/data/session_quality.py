"""Independent market sessions and an explicit per-session quote coverage gate."""
from __future__ import annotations

from collections import deque
from datetime import date
from math import ceil
from statistics import median

from . import store

LOOKBACK = 30
MIN_REFERENCE = 5


class DataGap(RuntimeError):
    """The paper ledger must not advance across this date."""


def _schema(c):
    c.execute("CREATE TABLE IF NOT EXISTS market_session (date TEXT PRIMARY KEY)")


def replace_sessions(dates) -> tuple[int, str, str]:
    days = sorted({date.fromisoformat(str(d)).isoformat() for d in dates})
    if not days:
        raise ValueError("独立交易日历为空，保留原日历")
    with store.connect() as c:
        _schema(c)
        c.execute("BEGIN IMMEDIATE")
        lo, hi = c.execute("SELECT MIN(date),MAX(date) FROM market_session").fetchone()
        if lo and (days[0] > lo or days[-1] < hi):
            raise ValueError("新交易日历覆盖范围缩短，保留原日历")
        old = {d for (d,) in c.execute("SELECT date FROM market_session WHERE date<?",
                                       (date.today().isoformat(),))}
        if old.difference(days):
            raise ValueError("新交易日历丢失已知历史交易日，保留原日历")
        c.execute("DELETE FROM market_session")
        c.executemany("INSERT INTO market_session(date) VALUES (?)", [(d,) for d in days])
    return len(days), days[0], days[-1]


def sync_sessions() -> tuple[int, str, str]:
    import akshare as ak

    # AKShare renamed this endpoint; the project supports both dependency generations.
    fetch = getattr(ak, "calendar_trade_date_hist_sina", None) or ak.tool_trade_date_hist_sina
    days = fetch()["trade_date"].dropna().map(lambda x: str(x)[:10]).tolist()
    if len(set(days)) < 100:
        raise ValueError("交易日历返回的交易日太少，保留原日历")
    return replace_sessions(days)


def bounds() -> tuple[str | None, str | None]:
    with store.connect() as c:
        _schema(c)
        return c.execute("SELECT MIN(date),MAX(date) FROM market_session").fetchone()


def sessions(start: str | None, end: str, *, previous: int = 0) -> list[str]:
    with store.connect() as c:
        _schema(c)
        lo, hi = c.execute("SELECT MIN(date),MAX(date) FROM market_session").fetchone()
        if lo is None:
            raise DataGap("缺少独立交易日历，请运行 python -m stack.cli sync --calendar")
        if end > hi or (start and start < lo) or end < lo:
            raise DataGap(f"独立交易日历覆盖 {lo} ~ {hi}，不能校验 {start or end} ~ {end}；"
                          "请运行 python -m stack.cli sync --calendar")
        begin = start or lo
        head = c.execute("SELECT date FROM market_session WHERE date<? "
                         "ORDER BY date DESC LIMIT ?", (begin, previous)).fetchall()
        rows = c.execute("SELECT date FROM market_session WHERE date BETWEEN ? AND ? "
                         "ORDER BY date", (begin, end)).fetchall()
    return [d for (d,) in reversed(head)] + [d for (d,) in rows]


def first_gap(start: str, end: str) -> str | None:
    """Check each expected session using only earlier sessions for the baseline."""
    days = sessions(start, end, previous=LOOKBACK)
    if not days:
        return None
    with store.connect() as c:
        counts = dict(c.execute(
            "SELECT date, COUNT(*) FROM daily WHERE date BETWEEN ? AND ? "
            "AND code NOT LIKE 'IDX%' AND open IS NOT NULL AND high IS NOT NULL "
            "AND low IS NOT NULL AND close IS NOT NULL GROUP BY date", (days[0], end)))
    recent = deque(maxlen=LOOKBACK)
    for day in days:
        count = counts.get(day, 0)
        if day >= start:
            if not count:
                return f"{day} 没有股票日线（交易日历确认开市）"
            prior = [n for n in recent if n > 0]
            if len(prior) < MIN_REFERENCE:
                return f"{day} 前的参考行情不足 {MIN_REFERENCE} 个交易日，无法判断覆盖率"
            expected = ceil(median(prior) * store.COMPLETE_RATIO)
            if count < expected:
                return f"{day} 行情不完整：有效股票日线 {count} 条，最低需 {expected} 条"
        recent.append(count)
    return None
