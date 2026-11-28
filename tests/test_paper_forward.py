"""Offline provenance regression tests for the paper ledger."""
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stack import paper
from stack.data import store
from stack.strategies.user import compile_code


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


if __name__ == "__main__":
    unittest.main()
