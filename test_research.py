import io
import json
import os
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

import api
from inference import memory_view, validate
from market import BASE, load_clean, panel
from research import claim_final, inputs, requested_periods, run


class MarketTest(unittest.TestCase):
    def make_input(self, root):
        dates = pd.bdate_range("2020-01-01", periods=100).date
        master, prices = [], []
        for t, day in enumerate(dates):
            for code in ("10000", "10010", "10020", "ETF00"):
                if code == "10010" and t == 75:
                    continue
                master.append([day, code, "0111", "999" if code == "ETF00" else "011"])
                price = (100 + t) * (0.5 if t >= 65 else 1)
                prices.append(
                    [
                        day,
                        code,
                        price,
                        price,
                        100 * (2 if t >= 65 else 1),
                        0.5 if t == 65 else 1,
                        "3" if code == "10020" and t == 70 else "",
                    ]
                )
        con = duckdb.connect()
        for name, frame in [
            ("calendar", pd.DataFrame({"Date": dates, "HolDiv": "1"})),
            (
                "master",
                pd.DataFrame(master, columns=["Date", "Code", "Mkt", "ProdCat"]),
            ),
            (
                "prices",
                pd.DataFrame(
                    prices,
                    columns=["Date", "Code", "O", "C", "Vo", "AdjFactor", "ExRT"],
                ),
            ),
        ]:
            folder = root / "clean" / name
            folder.mkdir(parents=True)
            con.from_df(frame).write_parquet(str(folder / "2020.parquet"))
        con.close()

    def test_clean_pit_panel(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as con:
            self.make_input(Path(tmp))
            version = load_clean(con, tmp)
            self.assertEqual(len(version), 64)
            panel(con)
            r = con.execute(
                "SELECT return5,volume_ratio,y5 FROM events WHERE code='10000' AND s=62"
            ).fetchone()
            self.assertAlmostEqual(r[0], 162 / 157 - 1)
            self.assertAlmostEqual(r[1], 1)
            self.assertAlmostEqual(r[2], 168 / 163 - 1)
            self.assertEqual(
                con.execute(
                    "SELECT count(*) FROM events WHERE code='ETF00'"
                ).fetchone()[0],
                0,
            )
            for code, day in [("10010", 72), ("10020", 67)]:
                self.assertIsNone(
                    con.execute(
                        "SELECT y5 FROM events WHERE code=? AND s=?", [code, day]
                    ).fetchone()[0]
                )
            self.assertIsNone(
                con.execute(
                    "SELECT return5 FROM events WHERE code='10010' AND s=76"
                ).fetchone()[0]
            )
            self.assertAlmostEqual(
                con.execute(
                    "SELECT return5 FROM events WHERE code='10000' AND s=67"
                ).fetchone()[0],
                167 / 162 - 1,
            )
            self.assertAlmostEqual(
                con.execute(
                    "SELECT volume_ratio FROM events WHERE code='10000' AND s=67"
                ).fetchone()[0],
                1,
            )

    def test_partition_purge_and_concentration(self):
        from inference import study

        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as con:
            self.make_input(Path(tmp))
            load_clean(con, tmp)
            panel(con)
            spec = dict(
                horizon=5, conditions=[dict(feature="return5", op="gt", value=0)]
            )
            v = study(con, spec, (0, 50))["5"]
            self.assertEqual(
                v["signals"], 40 * 3
            )  # signals on sessions 5..44, exits no later than 50
            self.assertEqual(v["active_days"], 40)
            self.assertAlmostEqual(v["excess"], 0)
            self.assertAlmostEqual(v["daily_excess_before_costs"], 0)
            self.assertEqual(v["top5_share"], 1)
            too_short = study(con, spec, (6, 6))["5"]
            self.assertEqual(too_short["signals"], 0)
            self.assertIsNone(too_short["daily_excess_before_costs"])

    def test_truncation_invariance(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as con:
            self.make_input(Path(tmp))
            features = "return5,return20,return60,deviation25,volume_ratio,body_ratio,breadth,relative20"
            load_clean(con, tmp)
            con.execute("CREATE TABLE prefix AS SELECT * FROM bars WHERE s<=62")
            panel(con)
            first = con.execute(
                f"SELECT {features} FROM events WHERE s=62 ORDER BY code"
            ).fetchall()
            con.execute("DROP TABLE events")
            con.execute("DROP TABLE bench")
            con.execute("ALTER TABLE prefix RENAME TO bars")
            panel(con)
            second = con.execute(
                f"SELECT {features} FROM events WHERE s=62 ORDER BY code"
            ).fetchall()
            np.testing.assert_allclose(first, second, atol=1e-12)

    def test_specs_and_memory(self):
        s = dict(
            title="x",
            reason="y",
            horizon=5,
            conditions=[dict(feature="return5", op="lt", value=0.1)],
        )
        valid, rejected = validate(
            [s, s, {**s, "conditions": [dict(feature="y5", op="gt", value=0)]}], BASE
        )
        self.assertEqual((len(valid), len(rejected)), (1, 2))
        with self.assertRaises(ValueError):
            validate([s] * 11, BASE)
        row = {
            k: 0
            for k in (
                "signals",
                "codes",
                "daily_excess_before_costs",
                "win_rate",
                "top5_share",
                "years",
                "regimes",
            )
        }
        m = memory_view(
            [
                {
                    "spec": valid[0],
                    "validation": {"5": row},
                    "final": {"secret_final": 40},
                    "decision": {},
                }
            ]
        )
        self.assertNotIn("secret_final", json.dumps(m))

    def test_replay_uses_explicit_periods_through_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = pd.bdate_range("2020-01-01", periods=100).date
            self.make_input(root / "data")
            spec = root / "hypotheses.json"
            spec.write_text(
                json.dumps(
                    [
                        dict(
                            title="Replay",
                            reason="Synthetic",
                            horizon=5,
                            conditions=[dict(feature="return5", op="gt", value=0)],
                        )
                    ]
                ),
                encoding="utf8",
            )
            argv = [
                "research.py",
                "--clean",
                str(root / "data"),
                "--spec",
                str(spec),
                "--output",
                str(root / "reports"),
                "--train",
                str(dates[10]),
                str(dates[35]),
                "--validation",
                str(dates[40]),
                str(dates[65]),
                "--final-period",
                str(dates[70]),
                str(dates[99]),
            ]
            with (
                patch("sys.argv", argv),
                patch("research.Path.home", return_value=root),
                patch("research.api.generate") as generate,
            ):
                args = inputs()
                out = run(args)
                generate.assert_not_called()
            report = json.loads((out / "result.json").read_text(encoding="utf8"))
            self.assertEqual(
                report["periods"]["validation"], list(map(str, dates[[40, 65]]))
            )
            for split in ("train", "validation"):
                self.assertEqual(
                    [v["signals"] for v in report["results"][0][split].values()],
                    [20 * 3, 15 * 3, 5 * 3],
                )
            self.assertNotIn("final", report["results"][0])
            self.assertEqual(
                report["execution_cost"], {"status": "未計測", "value": None}
            )
            self.assertEqual(
                report["after_costs"],
                {"status": "未評価", "return": None, "excess": None, "decision": None},
            )
            args.validation = [dates[35], dates[65]]
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                requested_periods(args)
            args.validation = [dates[65], dates[40]]
            with self.assertRaisesRegex(ValueError, "on or before"):
                requested_periods(args)


class ApiTest(unittest.TestCase):
    def test_atomic_caps_and_lost_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = api.database(Path(tmp) / "state.db")
            api.reserve(db, "a", 1.6, "month")
            with self.assertRaises(ValueError):
                api.reserve(db, "a", 0.41, "month")
            for i in range(4):
                api.reserve(db, str(i), 2, "month")
            with self.assertRaises(ValueError):
                api.reserve(db, "other", 0.41, "month")
            self.assertEqual(api.usage(db, "a")["unconfirmed_reserved_usd"], 1.6)
            db.close()

    def test_api_generation_and_interpretation(self):
        def reply(request, timeout):
            body = json.loads(request.data)
            self.assertFalse(body["store"])
            self.assertNotIn("tools", body)
            x = (
                {"hypotheses": []}
                if "hypotheses" in body["input"]
                else {"analysis": "検証", "next": "次"}
            )
            return io.BytesIO(
                json.dumps(
                    dict(
                        status="completed",
                        usage=dict(input_tokens=100, output_tokens=25),
                        output=[
                            dict(content=[dict(type="output_text", text=json.dumps(x))])
                        ],
                    )
                ).encode()
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test"}),
        ):
            db = api.database(Path(tmp) / "state.db")
            original = api.call
            with patch.object(
                api, "call", side_effect=lambda *a: original(*a, transport=reply)
            ):
                self.assertEqual(
                    api.generate(db, "r", next(iter(api.RATES)), {}, {}, []), []
                )
                self.assertEqual(
                    api.interpret(db, "r", next(iter(api.RATES)), [])["next"], "次"
                )
            u = api.usage(db, "r")
            self.assertEqual(u["input_tokens"], 200)
            self.assertAlmostEqual(u["estimated_usd"], 0.00016)
            self.assertEqual(u["unconfirmed_reserved_usd"], 0)
            db.close()

    def test_holdout_once(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"SWING_FINAL_PC": "1"}),
        ):
            db = api.database(Path(tmp) / "state.db")
            period = (date(2024, 1, 1), date(2024, 12, 31))
            with patch.dict(os.environ, {"SWING_FINAL_PC": "0"}):
                with self.assertRaisesRegex(ValueError, "SWING_FINAL_PC"):
                    claim_final(db, "blocked", period)
            claim_final(db, "a", period)
            with self.assertRaises(ValueError):
                claim_final(db, "b", period)
            with self.assertRaises(ValueError):
                claim_final(db, "c", (date(2024, 12, 31), date(2025, 12, 31)))
            claim_final(db, "d", (date(2025, 1, 1), date(2025, 12, 31)))
            with db:
                db.execute("INSERT INTO holdout VALUES('2025-12-31','legacy')")
            with self.assertRaises(ValueError):
                claim_final(db, "e", (date(2026, 1, 1), date(2026, 12, 31)))
            db.close()


class AutomaticRunTest(unittest.TestCase):
    def test_generation_scoring_review_and_history(self):
        from argparse import Namespace

        def fixture(con, args):
            dates = pd.bdate_range("2021-01-04", "2024-04-30")
            from market import calendar

            calendar(con, dates)
            con.execute("""CREATE TABLE events AS SELECT s, i::varchar code, .01::double return5,
                           (.002 + .0001*(s%2))::double y5, .03::double y10, .04::double y20
                           FROM days CROSS JOIN range(25) AS codes(i)""")
            con.execute(
                """CREATE TABLE bench AS SELECT s,0.0 b5,0.0 b10,0.0 b20,'上昇' regime FROM days"""
            )
            return {"return5": "5日騰落"}, "synthetic", "synthetic", "synthetic"

        idea = {
            "title": "合成検査",
            "reason": "既知値",
            "horizon": 5,
            "conditions": [{"feature": "return5", "op": "gt", "value": 0}],
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test"}),
        ):
            root = Path(tmp)
            args = Namespace(
                clean=root / "data",
                cache=None,
                spec=None,
                output=root / "reports",
                previous=None,
                final=False,
                train=(date(2021, 1, 4), date(2021, 10, 31)),
                validation=(date(2021, 12, 1), date(2022, 11, 30)),
                final_period=(date(2023, 1, 1), date(2024, 4, 30)),
                model=next(iter(api.RATES)),
            )
            with (
                patch("research.Path.home", return_value=root),
                patch("research.prepare", side_effect=fixture),
                patch("research.panel") as make_panel,
                patch("research.api.generate", return_value=[idea]) as generate,
                patch(
                    "research.api.interpret",
                    return_value={"analysis": "検証のみ", "next": "次の案"},
                ),
            ):
                out = run(args)
                first = json.loads((out / "result.json").read_text(encoding="utf8"))
                self.assertEqual(first["results"][0]["decision"]["status"], "候補")
                self.assertAlmostEqual(
                    first["results"][0]["validation"]["5"]["daily_excess_before_costs"],
                    0.00205,
                    places=6,
                )
                self.assertIn("最終期間は未評価", first["final_status"])
                html = (out / "report.html").read_text(encoding="utf8")
                for label in (
                    "費用控除前",
                    "執行コスト 未計測",
                    "費用控除後の成績・判定 未評価",
                ):
                    self.assertIn(label, html)
                self.assertEqual(make_panel.call_count, 1)
                self.assertFalse(make_panel.call_args.kwargs["keep_bars"])
                argv_state = root / ".japan-swing-ai-research" / "state.sqlite3"
                with closing(api.database(argv_state)) as db, db:
                    self.assertEqual(
                        db.execute("SELECT count(*) FROM holdout").fetchone()[0], 0
                    )
                    db.execute(
                        "INSERT INTO lessons VALUES('legacy',?)",
                        (json.dumps({"validation": [{"title": "旧形式"}]}),),
                    )
                run(args)
                history = generate.call_args.args[-1]
                self.assertEqual(history[0]["validation"][0]["title"], "合成検査")
                self.assertEqual(len(history), 1)
                self.assertNotIn('"final"', json.dumps(history))
                args.final = True
                for approval, opened in [("0", False), ("1", True), ("1", False)]:
                    with patch.dict(os.environ, {"SWING_FINAL_PC": approval}):
                        final_out = run(args)
                    payload = json.loads(
                        (final_out / "result.json").read_text(encoding="utf8")
                    )
                    self.assertEqual("final" in payload["results"][0], opened)
