"""Offline provenance regression tests for the paper ledger."""
import asyncio
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from stack import cli, paper, signals
from stack.backtest import engine
from stack.data import session_quality, store, universe
from stack.strategies import base as strategy_base
from stack.strategies.base import Strategy, blend_score_fields, cross_rank
from stack.strategies.user import compile_code


class RankingFixture(Strategy):
    defaults = {}
    score_fields = [("factor_x", 3), ("factor_y", 1)]
    sell_outsider = False

    def warmup_bars(self):
        return 130

    def prepare(self, df):
        code = df["code"].iloc[0]
        x, y = {"600000": (10, 1), "600001": (np.nan, 2),
                "600002": (20, 1.5)}[code]
        return df.assign(factor_x=x, factor_y=y)

    def entry(self, df):
        return df["close"] > 0

    def exit(self, df):
        return (df["code"] == "600002") & self.sell_outsider


class PaperForwardTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(store.clear_cache)
        db_path_patch = patch.object(store, "DB_PATH", Path(temp.name) / "paper.db")
        db_path_patch.start()
        self.addCleanup(db_path_patch.stop)
        store.init_db()
        self.dates = pd.bdate_range(end="2025-04-30", periods=150).strftime("%Y-%m-%d").tolist()
        session_quality.replace_sessions(self.dates)
        with store.connect() as c:
            c.execute("INSERT INTO instruments(code,name,board,listed_date) VALUES (?,?,?,?)",
                      ("600000", "示例", "沪主板", "2000-01-01"))
            c.executemany("INSERT INTO daily(code,date,open,high,low,close,volume,amount) "
                          "VALUES (?,?,?,?,?,?,?,?)",
                          [("600000", d, 10, 10.1, 9.9, 10, 100000, 100000000) for d in self.dates])

    def run_at(self, clock, fn, *args, **kwargs):
        now = datetime.fromisoformat(clock).replace(tzinfo=paper._MARKET_TZ)
        with patch.object(paper, "_market_now", return_value=now):
            return fn(*args, **kwargs)

    def new_account(self):
        return self.run_at("2025-04-28 08:00", paper.reset, "ma_cross")

    def test_twenty_backfill_days_never_unlock_decay(self):
        self.new_account()
        for day in self.dates[-20:]:
            event = self.run_at("2025-04-30 16:00", paper.advance, day, backfill=True)
            self.assertEqual(event["origin"], "backfill")
        state = paper.status()
        self.assertEqual(state["days"], 20)
        self.assertEqual(state["forward"]["days"], 0)
        self.assertEqual(state["forward"]["counts"]["backfill"], 20)
        self.assertIsNone(state["forward"]["total_return"])
        self.assertEqual(paper.decay_report()["days"], 0)

    def test_replay_breaks_segment_and_does_not_add_return(self):
        self.new_account()
        for date, clock, expected in [
            ("2025-04-28", "2025-04-28 16:00", "forward"),
            ("2025-04-29", "2025-04-30 16:00", "replay"),
            ("2025-04-30", "2025-04-30 16:00", "forward"),
        ]:
            self.assertEqual(self.run_at(clock, paper.advance, date)["origin"], expected)
        with store.connect() as c:
            c.execute("UPDATE paper_equity SET equity=300000 WHERE date='2025-04-29'")
            c.execute("UPDATE paper_equity SET equity=315000 WHERE date='2025-04-30'")
        fwd = paper.status()["forward"]
        self.assertEqual((fwd["days"], fwd["segment_days"], fwd["start"]), (2, 1, "2025-04-30"))
        self.assertAlmostEqual(fwd["total_return"], .05)

    def test_intraday_and_post_open_lock_are_not_forward(self):
        self.run_at("2025-04-30 09:30", paper.reset, "ma_cross")
        self.assertIn("尚未收盘", self.run_at("2025-04-30 15:04",
                                           paper.advance, "2025-04-30")["skipped"])
        self.assertEqual(self.run_at("2025-04-30 15:05", paper.advance, "2025-04-30")
                         ["origin"], "replay")

    def test_changed_effective_params_do_not_mutate_account(self):
        self.new_account()
        before = paper.status()
        paper._set("params", '{"fast": 6}')
        with self.assertRaisesRegex(RuntimeError, "源码或有效参数已变更"):
            self.run_at("2025-04-30 16:00", paper.advance, "2025-04-30")
        self.assertEqual(paper.status()["days"], 0)
        self.assertEqual(paper.status()["strategy_revision"], before["strategy_revision"])

    def test_custom_strategy_hash_tracks_executed_source(self):
        src = ("from stack.strategies.base import Strategy\n"
               "class Demo(Strategy):\n"
               "    def entry(self, df): return df.close > 1\n"
               "    def exit(self, df): return df.close < 1\n")
        self.assertNotEqual(paper._strategy_revision(compile_code(src, "demo")()),
                            paper._strategy_revision(compile_code(src.replace("> 1", "> 2"), "demo")()))

    def test_multi_account_schema_upgrade_keeps_rows_as_legacy(self):
        with sqlite3.connect(":memory:") as c:
            c.execute("CREATE TABLE paper_equity (account TEXT, date TEXT, equity REAL)")
            c.execute("INSERT INTO paper_equity VALUES ('a','2025-04-28',100)")
            for _ in range(2):
                paper._migrate(c)
            self.assertEqual(c.execute("SELECT * FROM paper_equity").fetchall(),
                             [("a", "2025-04-28", 100, "legacy", None)])

    def test_partial_interior_session_stops_and_resumes_in_order(self):
        # 扩成 100 个正常行情样本；缺口那天只剩 15 只，但后一天已经完整。
        def extra_quotes(dates, codes):
            with store.connect() as c:
                c.executemany("INSERT INTO daily(code,date,open,high,low,close,volume,amount) "
                              "VALUES (?,?,?,?,?,?,?,?)",
                              [(f"60{i:04d}", day, 10, 10.1, 9.9, 10, 1000, 100000000)
                               for day in dates for i in codes])

        extra_quotes(self.dates[-32:], range(1, 100))
        with store.connect() as c:
            c.execute("DELETE FROM daily WHERE date='2025-04-29' AND code >= '600015'")
        self.new_account()
        with self.assertRaisesRegex(session_quality.DataGap, "2025-04-29.*15.*90"):
            self.run_at("2025-04-30 16:00", paper.catch_up)
        self.assertEqual(paper.status()["curve"]["dates"], ["2025-04-28"])
        with self.assertRaisesRegex(session_quality.DataGap, "必须先处理 2025-04-29"):
            self.run_at("2025-04-30 16:00", paper.advance, "2025-04-30")
        extra_quotes(["2025-04-29"], range(15, 100))
        self.assertEqual(self.run_at("2025-04-30 16:00", paper.catch_up), 2)
        self.assertEqual(paper.status()["curve"]["dates"],
                         ["2025-04-28", "2025-04-29", "2025-04-30"])

    def test_no_equity_quotes_with_index_only_is_a_gap(self):
        self.new_account()
        with store.connect() as c:
            c.execute("UPDATE daily SET code='IDX000300' WHERE date='2025-04-29'")
        with self.assertRaisesRegex(session_quality.DataGap, "2025-04-29.*没有股票日线"):
            self.run_at("2025-04-30 16:00", paper.catch_up)

    def test_declared_holiday_does_not_block(self):
        with store.connect() as c:
            c.execute("DELETE FROM market_session WHERE date='2025-04-29'")
            c.execute("DELETE FROM daily WHERE date='2025-04-29'")
        self.new_account()
        self.assertEqual(self.run_at("2025-04-30 16:00", paper.catch_up), 2)
        self.assertEqual(paper.status()["curve"]["dates"], ["2025-04-28", "2025-04-30"])

    def test_requested_backfill_anchor_survives_first_day_missing(self):
        with store.connect() as c:
            c.execute("DELETE FROM daily WHERE date='2025-04-28'")
        self.run_at("2025-04-30 16:00", paper.reset, "ma_cross", backfill_start="2025-04-28")
        with self.assertRaisesRegex(session_quality.DataGap, "停在 2025-04-28"):
            self.run_at("2025-04-30 16:00", paper.resume_backfill)
        self.assertEqual(paper.status()["days"], 0)
        with store.connect() as c:
            c.execute("INSERT INTO daily(code,date,open,high,low,close,volume,amount) "
                      "VALUES ('600000','2025-04-28',10,10,10,10,1000,100000000)")
        self.assertEqual(self.run_at("2025-04-30 16:00", paper.catch_up), 3)
        self.assertEqual(paper.status()["curve"]["origin"], ["backfill"] * 3)

    def test_missing_or_truncated_calendar_does_not_silently_fall_back(self):
        self.new_account()
        with self.assertRaisesRegex(ValueError, "覆盖范围缩短"):
            session_quality.replace_sessions(self.dates[3:])
        with self.assertRaisesRegex(ValueError, "丢失已知历史交易日"):
            session_quality.replace_sessions(self.dates[:50] + self.dates[51:])
        with self.assertRaisesRegex(session_quality.DataGap, "不能校验"):
            self.run_at("2025-05-01 16:00", paper.catch_up)
        with store.connect() as c:
            c.execute("DELETE FROM market_session")
        with self.assertRaisesRegex(session_quality.DataGap, "独立交易日历"):
            self.run_at("2025-04-30 16:00", paper.catch_up)

    def test_cli_paper_list_distinguishes_blocked_from_current(self):
        self.new_account()

        def listing(at):
            out = StringIO()
            with redirect_stdout(out):
                self.run_at(at, cli.main, ["paper", "list"])
            return out.getvalue()

        self.run_at("2025-04-28 16:00", paper.catch_up)
        self.assertIn("已最新", listing("2025-04-28 16:00"))
        self.assertIn("2 个交易日", listing("2025-04-30 16:00"))
        truncated = listing("2025-05-01 16:00")
        self.assertIn("推进暂停", truncated)
        self.assertNotIn("已最新", truncated)
        with store.connect() as c:
            c.execute("DELETE FROM market_session")
        missing = listing("2025-04-30 16:00")
        self.assertIn("推进暂停", missing)
        self.assertIn("独立交易日历", missing)
        self.assertNotIn("已最新", missing)

    def test_web_create_allows_another_account_while_backfill_paused(self):
        from stack import api
        from fastapi import HTTPException

        with store.connect() as c:
            c.execute("DELETE FROM daily WHERE date='2025-04-29'")

        async def scenario():
            loop = asyncio.get_running_loop()
            finished = asyncio.Event()
            worker = api._do_create_account

            def create(req):
                try:
                    worker(req)
                finally:
                    loop.call_soon_threadsafe(finished.set)

            def req(name, **kw):
                return api.PaperAccountReq(account=name, strategy="ma_cross", **kw)

            with patch.object(api, "_paper_daemon", {}), patch.object(api, "_do_create_account", create):
                await api.paper_create(req("first", since="2025-04-28"))
                await asyncio.wait_for(finished.wait(), timeout=5)
                self.assertEqual(api._paper_daemon["creating"]["phase"], "回补暂停")
                with self.assertRaises(HTTPException) as duplicate:
                    await api.paper_create(req("first"))
                self.assertEqual(duplicate.exception.status_code, 409)
                self.assertEqual(api._paper_daemon["creating"]["phase"], "回补暂停")

                finished.clear()
                results = await asyncio.gather(
                    api.paper_create(req("second")), api.paper_create(req("second")),
                    return_exceptions=True,
                )
                await asyncio.wait_for(finished.wait(), timeout=5)
                self.assertEqual(sum(isinstance(r, dict) and r.get("started")
                                     for r in results), 1)
                refused = [r for r in results if isinstance(r, HTTPException)]
                self.assertEqual([r.status_code for r in refused], [409])
                self.assertEqual(api._paper_daemon["creating"]["phase"], "完成")
                first = paper.status("first")
                self.assertEqual(first["curve"]["dates"], ["2025-04-28"])
                self.assertIn("2025-04-29", first["data_gate"])
                self.assertEqual(paper._meta("backfill_start", account="first"), "2025-04-28")
                self.assertEqual(paper._meta("backfill_through", account="first"), "2025-04-30")
                self.assertEqual(paper.status("second")["days"], 0)

        self.run_at("2025-04-30 16:00", asyncio.run, scenario())

    def test_common_factor_rank_ties_singletons_missing_and_mask(self):
        mat = np.array([[7, 8, np.nan], [7, np.nan, -np.inf], [2, 99, np.inf]])
        valid = np.ones(mat.shape, dtype=bool)
        valid[2, 1] = False
        expected = [[.75, .5, 0], [.75, 0, 0], [0, 0, 0]]
        np.testing.assert_array_equal(cross_rank(mat, valid), expected)
        np.testing.assert_array_equal(cross_rank(mat[::-1], valid[::-1]), expected[::-1])
        self.assertEqual(blend_score_fields({
            "600001": {"factor_y": 2},
            "600000": {"factor_x": 10, "factor_y": 1},
        }, RankingFixture.score_fields), {"600000": .375, "600001": .25})

    def test_selection_rule_change_does_not_mix_ledger(self):
        self.new_account()
        before = paper.status()
        with patch.object(strategy_base, "SELECTION_POLICY_REVISION", 99):
            with self.assertRaisesRegex(RuntimeError, "选股规则版本已更新"):
                self.run_at("2025-04-30 16:00", paper.advance, "2025-04-30")
        self.assertEqual(paper.status()["days"], before["days"])
        self.assertEqual(paper.status()["strategy_revision"], before["strategy_revision"])

    def test_backtest_paper_and_signals_rank_the_same_eligible_symbols(self):
        with store.connect() as c:
            for code, amount in (("600001", 100_000_000), ("600002", 10_000_000)):
                c.execute("INSERT INTO instruments(code,name,board,listed_date) VALUES (?,?,?,?)",
                          (code, "测试", "沪主板", "2000-01-01"))
                c.executemany(
                    "INSERT INTO daily(code,date,open,high,low,close,volume,amount) "
                    "VALUES (?,?,10,10.1,9.9,10,100000,?)",
                    [(code, d, amount) for d in self.dates],
                )
        strat = RankingFixture()
        self.assertEqual(set(universe.build(as_of="2025-04-29")["code"]), {"600000", "600001"})
        result = engine.run(strat, ["600001", "600000"], "2025-04-28", "2025-04-30",
                            engine.BacktestConfig(max_positions=1, max_hold_days=1))
        self.assertEqual([trade.code for trade in result.trades], ["600000"])
        self.assertIn("0.375", result.trades[0].open_reason)

        with patch.object(paper, "get_strategy", return_value=strat):
            for renewal in (False, True):
                with self.subTest(renewal=renewal):
                    account = f"selection-{int(renewal)}"
                    self.run_at("2025-04-30 08:00", paper.reset, "fixture",
                                account=account, max_positions=1, max_hold_days=1,
                                renew_ranked=renewal)
                    with store.connect() as c:
                        c.execute(
                            "INSERT INTO paper_holding VALUES "
                            "(?, '600002', '池外持仓', 100, 10, '2025-04-28', '', 10, 0)",
                            (account,),
                        )
                    ev = self.run_at("2025-04-30 16:00", paper.advance, "2025-04-30",
                                     account=account)
                    self.assertEqual([r["code"] for r in ev["sells"]], ["600002"])
                    self.assertEqual([r["code"] for r in ev["buys"]], ["600000"])

        store.add_position("600002", "池外持仓", 100, 10, "2025-04-28")
        strat.sell_outsider = True
        day = signals.generate(strat, as_of="2025-04-29")
        self.assertEqual([(r["code"], r["score"]) for r in day["buys"]],
                         [("600000", .375), ("600001", .25)])
        self.assertEqual([r["code"] for r in day["sells"]], ["600002"])
        held_only = signals.generate(strat, universe.UniverseFilter(min_amount=200_000_000),
                                     as_of="2025-04-29")
        self.assertEqual(held_only["buys"], [])
        self.assertEqual([r["code"] for r in held_only["sells"]], ["600002"])

    def test_sync_accepts_current_and_legacy_akshare_names(self):
        rows = pd.DataFrame({"trade_date": pd.to_datetime(self.dates).date})
        for name in ("calendar_trade_date_hist_sina", "tool_trade_date_hist_sina"):
            with self.subTest(name=name), patch.dict(sys.modules, {"akshare": SimpleNamespace(
                    **{name: lambda: rows})}):
                self.assertEqual(session_quality.sync_sessions(),
                                 (len(self.dates), self.dates[0], self.dates[-1]))


if __name__ == "__main__":
    unittest.main()
