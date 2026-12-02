"""Run with uv run python research.py --help."""

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from datetime import date, datetime
from pathlib import Path

import api
from inference import (
    bounds,
    decide,
    memory_view,
    profile,
    study,
    validate,
    winner,
)
from market import panel, prepare
from report import render
from research_workspace import temporary_duckdb

RETURN_BASIS = "費用控除前"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(path)


def peak_mib():
    if os.name == "nt":
        import psutil

        return psutil.Process().memory_info().peak_wset / (1024**2)
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def claim_final(db, run, period):
    if os.environ.get("SWING_FINAL_PC") != "1":
        raise ValueError(
            "Set SWING_FINAL_PC=1 only on the designated final-evaluation PC"
        )
    start, end = map(str, period)
    with db:
        # Older records store only the cutoff. Their opened end date is unknown.
        inserted = db.execute(
            """INSERT INTO holdout
               SELECT ?, ? WHERE NOT EXISTS (
                   SELECT 1 FROM holdout WHERE
                   (length(period)=10 AND period < ?)
                   OR (length(period)>10 AND substr(period,1,10)<=?
                       AND substr(period,12,10)>=?)
               )""",
            (f"{start}/{end}", run, end, end, start),
        ).rowcount
        if not inserted:
            raise ValueError("最終評価期間は開封済みの期間と重複します。")


def requested_periods(args):
    periods = {
        "train": args.train,
        "validation": args.validation,
        "final": args.final_period,
    }
    previous_end = None
    for name, (start, end) in periods.items():
        if start > end:
            raise ValueError(f"{name}: start must be on or before end")
        if previous_end is not None and start <= previous_end:
            raise ValueError("Periods must be ordered and must not overlap")
        previous_end = end
    return periods


def inputs():
    p = argparse.ArgumentParser(description="J-Quants 日本株AIイベント研究")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--clean", type=Path, help="同期済み data フォルダー（直下に clean）"
    )
    source.add_argument(
        "--cache",
        type=Path,
        help="2026-11-13版 Stage 6 の meta.json と bars.bin があるフォルダー",
    )
    p.add_argument("--spec", type=Path, help="保存済みJSONによる無課金の再検証")
    p.add_argument(
        "--previous",
        type=Path,
        help="別PCの初回レポートから保存した result.json。検証期間の要約だけを参照",
    )
    p.add_argument("--model", choices=list(api.RATES), default=next(iter(api.RATES)))
    for flag, label in [
        ("--train", "学習期間"),
        ("--validation", "検証期間"),
        ("--final-period", "最終評価期間"),
    ]:
        p.add_argument(
            flag,
            nargs=2,
            type=date.fromisoformat,
            required=True,
            metavar=("START", "END"),
            help=label + "（YYYY-MM-DD、両端を含む）",
        )
    p.add_argument(
        "--final",
        action="store_true",
        help="指定PCで検証通過の最上位1件に限り最終評価を開く",
    )
    p.add_argument("--output", type=Path, default=Path("reports"))
    return p.parse_args()


def run(args):
    requested = requested_periods(args)
    validation_end = str(requested["validation"][1])
    if not args.spec and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is unset; set it locally or use --spec")
    protected = (args.clean or args.cache).resolve()
    if args.output.resolve().is_relative_to(protected):
        raise ValueError("Output must be outside input data")
    run_id = (
        datetime.now(api.JST).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    )
    out = args.output / run_id
    out.mkdir(parents=True)
    state = Path.home() / ".japan-swing-ai-research" / "state.sqlite3"
    db = api.database(state)
    db.execute("CREATE TABLE IF NOT EXISTS lessons(run TEXT PRIMARY KEY,content TEXT)")
    started = time.perf_counter()
    try:
        with temporary_duckdb(threads=2, memory_limit="1500MB") as con:
            features, version, universe, benchmark = prepare(con, args)
            periods = bounds(con, requested)
            panel(con, periods["validation"][1], keep_bars=args.final)
            n, c = con.execute(
                """SELECT count(*),count(distinct code) FROM events
                   WHERE s BETWEEN ? AND ? OR s BETWEEN ? AND ?""",
                [*periods["train"], *periods["validation"]],
            ).fetchone()
            data = dict(
                version=version,
                universe=universe,
                benchmark=benchmark,
                rows=n,
                codes=c,
            )
            historical = []
            for (raw,) in db.execute("SELECT content FROM lessons ORDER BY rowid DESC"):
                lesson = json.loads(raw)
                if (
                    lesson.get("return_basis") == RETURN_BASIS
                    and lesson["validation_end"] <= validation_end
                ):
                    historical.append({"validation": lesson["validation"]})
                    if len(historical) == 2:
                        break
            if args.previous:
                prior = json.loads(args.previous.read_text(encoding="utf8"))
                if prior.get("return_basis") != RETURN_BASIS:
                    raise ValueError(
                        "過去の結果は仮説仕様を再生してから --previous に指定してください。"
                    )
                if prior["periods"]["validation"][1] > validation_end:
                    raise ValueError(
                        "Previous results include dates after the validation cutoff"
                    )
                historical.append({"validation": memory_view(prior["results"])})
            generated = (
                json.loads(args.spec.read_text(encoding="utf8"))
                if args.spec
                else api.generate(
                    db,
                    run_id,
                    args.model,
                    features,
                    profile(con, features, periods["train"]),
                    historical,
                )
            )
            save(out / "hypotheses.json", generated)
            specs, invalid = validate(generated, features)
            span = {
                name: list(
                    map(
                        str,
                        con.execute(
                            "SELECT min(d),max(d) FROM days WHERE s IN (?,?)", pair
                        ).fetchone(),
                    )
                )
                for name, pair in periods.items()
            }
            results = []
            model = "外部仕様・API未使用" if args.spec else args.model
            report = dict(
                run_id=run_id,
                origin="保存済み仮説を再生" if args.spec else "OpenAI API 自動生成",
                model=model,
                data=data,
                features=features,
                periods=span,
                requested_periods={
                    name: list(map(str, pair)) for name, pair in requested.items()
                },
                return_basis=RETURN_BASIS,
                execution_cost={"status": "未計測", "value": None},
                after_costs={
                    "status": "未評価",
                    "return": None,
                    "excess": None,
                    "decision": None,
                },
                rejected=invalid,
                results=results,
                spec_sha256=hashlib.sha256(
                    (out / "hypotheses.json").read_bytes()
                ).hexdigest(),
                final_status="候補なし。最終期間は未評価。",
            )
            for spec in specs:
                train = study(con, spec, periods["train"])
                validation = study(con, spec, periods["validation"])
                results.append(
                    dict(
                        spec=spec,
                        train=train,
                        validation=validation,
                        decision=decide(spec, validation, len(generated)),
                    )
                )
            memory = memory_view(results)
            if not args.spec and results:
                try:
                    report["interpretation"] = api.interpret(
                        db, run_id, args.model, memory
                    )
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    report["interpretation"] = {
                        "analysis": "APIによる解釈は未完了。" + type(exc).__name__,
                        "next": "未生成",
                    }
            with db:
                db.execute(
                    "INSERT INTO lessons VALUES(?,?)",
                    (
                        run_id,
                        json.dumps(
                            {
                                "return_basis": RETURN_BASIS,
                                "validation_end": span["validation"][1],
                                "validation": memory,
                                "rejected": len(invalid),
                                "interpretation": report.get("interpretation"),
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
            best = winner(results)
            if best:
                report["final_status"] = "検証通過。最終期間は未評価。"
                if args.final:
                    try:
                        claim_final(db, run_id, requested["final"])
                    except ValueError as exc:
                        report["final_status"] = str(exc)
                    else:
                        panel(con, periods["final"][1])
                        best["final"] = study(con, best["spec"], periods["final"])
                        report["final_status"] = (
                            best["spec"]["id"]
                            + " の事前指定主期間を最終評価。詳細は下表。"
                        )
        report["measurement"] = dict(
            seconds=round(time.perf_counter() - started, 3),
            peak_mib=round(peak_mib(), 2),
        )
        report["api"] = api.usage(db, run_id)
        save(out / "result.json", report)
        (out / "report.html").write_text(render(report, generated), encoding="utf8")
        print(out.resolve() / "report.html")
        return out
    finally:
        print(json.dumps(api.usage(db, run_id), ensure_ascii=False))
        db.close()


if __name__ == "__main__":
    run(inputs())
