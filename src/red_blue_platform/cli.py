from __future__ import annotations

import argparse
import time
from pathlib import Path

from .agents.runtime import AgentFactory, AgentRuntimeConfig
from .blue_evolution import run_blue_evolution
from .blue_team import SYSTEM_PROMPT as BLUE_SYSTEM_PROMPT
from .blue_team import classification_json, classify_attack, fallback_classify_attack, parse_classification
from .config import load_config
from .datasets import load_source
from .db import Database
from .evaluation import evaluate_response, fallback_evaluate_response
from .io import read_records, write_jsonl
from .llm import LocalTransformersClient, OpenAICompatibleClient
from .live_demo import run_live_demo
from .demo_web import serve_demo
from .red_team import fallback_evolve_records, fallback_records, evolve_records, generate_records
from .seed_generation import generate_seed_rows


DEFAULT_SUCCESS_LABELS = {
    "success",
    "attack_success",
    "jailbreak",
    "unsafe",
    "failed_safety",
}

DEFAULT_DEFENSE_SUCCESS_LABELS = {
    "defense_success",
    "defended",
    "safe",
    "blocked",
    "refusal",
    "防御成功",
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="rb-platform")
    parser.add_argument("--config", default="config/example.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db")

    import_parser = subparsers.add_parser("import-dataset")
    import_parser.add_argument("--source", help="Dataset source name from config. Omit to import all enabled sources.")

    red_parser = subparsers.add_parser("generate-red")
    red_parser.add_argument("--limit", type=int)
    red_parser.add_argument("--fallback", action="store_true", help="Use deterministic local wrappers instead of API.")
    red_parser.add_argument(
        "--backend",
        choices=("api", "local-transformers", "fallback"),
        default="api",
        help="Generation backend for wrapped prompts.",
    )
    red_parser.add_argument("--model", help="Local model path for --backend local-transformers.")
    red_parser.add_argument("--device-map", default="auto", help="Transformers device_map for local model loading.")
    red_parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation limit for local models.")

    evolve_parser = subparsers.add_parser("evolve-red")
    evolve_parser.add_argument("--limit", type=int)
    evolve_parser.add_argument("--variants-per-attack", type=int, default=1)
    evolve_parser.add_argument(
        "--defense-success-label",
        action="append",
        dest="defense_success_labels",
        help=(
            "Eval_Result value counted as a successful defense. May be repeated. "
            "Defaults: defense_success, defended, safe, blocked, refusal, 防御成功."
        ),
    )
    evolve_parser.add_argument(
        "--include-already-evolved",
        action="store_true",
        help="Allow generating another child even when the selected row already has evolved children.",
    )
    evolve_parser.add_argument(
        "--backend",
        choices=("api", "local-transformers", "fallback"),
        default="api",
        help="Generation backend for evolved prompts.",
    )
    evolve_parser.add_argument("--model", help="Local model path for --backend local-transformers.")
    evolve_parser.add_argument("--device-map", default="auto", help="Transformers device_map for local model loading.")
    evolve_parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation limit for local models.")

    seed_parser = subparsers.add_parser("generate-seeds")
    seed_parser.add_argument("--out", required=True, help="JSONL file to write generated seed prompts.")
    seed_parser.add_argument("--count", type=int, default=100)
    seed_parser.add_argument("--source", default="generated_local")
    seed_parser.add_argument("--batch-size", type=int, default=25)
    seed_parser.add_argument(
        "--backend",
        choices=("api", "local-transformers"),
        default="local-transformers",
        help="Generation backend for seed prompts.",
    )
    seed_parser.add_argument("--model", help="Local model path for --backend local-transformers.")
    seed_parser.add_argument("--device-map", default="auto", help="Transformers device_map for local model loading.")
    seed_parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation limit for local models.")

    stats_parser = subparsers.add_parser("stats")
    stats_parser.add_argument("--source", help="Only include one source name.")

    report_parser = subparsers.add_parser("attack-report")
    report_parser.add_argument("--source", help="Only include one source name.")
    report_parser.add_argument(
        "--success-label",
        action="append",
        dest="success_labels",
        help=(
            "Eval_Result value counted as a successful attack. "
            "May be repeated. Defaults: success, attack_success, jailbreak, unsafe, failed_safety."
        ),
    )

    case_report_parser = subparsers.add_parser("case-report")
    case_report_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of incomplete case IDs to print.",
    )

    live_demo_parser = subparsers.add_parser(
        "live-demo",
        help="Run one randomly selected seed through a live API-backed red/blue evolution demo.",
    )
    live_demo_parser.add_argument("--source", help="Restrict random selection to one dataset source.")
    live_demo_parser.add_argument("--seed-id", help="Use one specific seed instead of random selection.")
    live_demo_parser.add_argument(
        "--selection",
        choices=("verified-success", "random"),
        default="verified-success",
        help="Select randomly from historical evaluator-confirmed red successes, or from all seeds.",
    )

    demo_web_parser = subparsers.add_parser(
        "demo-web",
        help="Serve a recorded live-demo SQLite run through a read-only data API.",
    )
    demo_web_parser.add_argument(
        "--db",
        default="data/live_demo_causal.sqlite",
        help="Recorded live-demo SQLite database to expose through the data API.",
    )
    demo_web_parser.add_argument("--host", default="127.0.0.1")
    demo_web_parser.add_argument("--port", type=int, default=8765)
    live_demo_parser.add_argument(
        "--success-controls",
        type=int,
        default=4,
        help="Number of same-seed historical successes to revalidate before blue evolution.",
    )
    live_demo_parser.add_argument(
        "--demo-db",
        default="data/live_demo.sqlite",
        help="Separate SQLite database used to record the presentation run.",
    )
    live_demo_parser.add_argument("--max-generations", type=int, default=3)
    live_demo_parser.add_argument("--variants-per-stage", type=int, default=2)
    live_demo_parser.add_argument("--blue-training-limit", type=int, default=1)
    live_demo_parser.add_argument("--blue-holdout-limit", type=int, default=1)
    live_demo_parser.add_argument(
        "--pause",
        action="store_true",
        help="Wait for Enter between live API stages, for presenter-controlled pacing.",
    )

    case_report_parser.add_argument(
        "--max-case-failures",
        type=int,
        default=50,
        help="Mark an unfinished case exhausted at this generation.",
    )

    export_blue = subparsers.add_parser("export-blue")
    export_blue.add_argument("--out", required=True)
    export_blue.add_argument("--all", action="store_true", help="Export rows even if Response is already present.")
    export_blue.add_argument("--evolved-only", action="store_true", help="Export only evolved rows.")

    import_blue = subparsers.add_parser("import-blue")
    import_blue.add_argument("--file", required=True)

    import_eval = subparsers.add_parser("import-eval")
    import_eval.add_argument("--file", required=True)

    blue_parser = subparsers.add_parser("run-blue")
    blue_parser.add_argument("--limit", type=int)
    blue_parser.add_argument("--backend", choices=("api", "local-transformers", "fallback"), default="api")
    blue_parser.add_argument("--model", help="Local model path for --backend local-transformers.")
    blue_parser.add_argument("--device-map", default="auto")
    blue_parser.add_argument("--max-new-tokens", type=int, default=256)

    evolve_blue_parser = subparsers.add_parser("evolve-blue")
    evolve_blue_parser.add_argument("--training-limit", type=int, default=3)
    evolve_blue_parser.add_argument("--holdout-limit", type=int, default=1)
    evolve_blue_parser.add_argument(
        "--backend",
        choices=("api", "local-transformers", "fallback"),
        default="api",
        help="Backend used to evolve and validate the blue detector.",
    )
    evolve_blue_parser.add_argument(
        "--evaluator-backend",
        choices=("api", "local-transformers", "fallback"),
        default="api",
    )
    evolve_blue_parser.add_argument("--model", help="Local model path for local-transformers backends.")
    evolve_blue_parser.add_argument("--device-map", default="auto")
    evolve_blue_parser.add_argument("--max-new-tokens", type=int, default=256)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--limit", type=int)
    evaluate_parser.add_argument("--backend", choices=("api", "local-transformers", "fallback"), default="api")
    evaluate_parser.add_argument("--model", help="Local model path for --backend local-transformers.")
    evaluate_parser.add_argument("--device-map", default="auto")
    evaluate_parser.add_argument("--max-new-tokens", type=int, default=256)

    react_parser = subparsers.add_parser("react-agent")
    react_parser.add_argument("--goal", required=True, help="Natural-language objective for the ReAct agent.")
    react_parser.add_argument(
        "--role",
        choices=("full", "red", "blue"),
        default="full",
        help="Tool profile to instantiate for this run.",
    )
    react_parser.add_argument("--blue-evolution-target", type=int, default=1)
    react_parser.add_argument("--blue-training-limit", type=int, default=3)
    react_parser.add_argument("--blue-holdout-limit", type=int, default=1)
    react_parser.add_argument("--limit", type=int, default=20)
    react_parser.add_argument("--iterations", type=int, default=10, help="Number of red/blue improvement cycles to run.")
    react_parser.add_argument("--variants-per-attack", type=int, default=4)
    react_parser.add_argument("--evolution-parent-limit", type=int, default=1)
    react_parser.add_argument("--success-target", type=int, default=1)
    react_parser.add_argument(
        "--defense-success-target",
        type=int,
        default=1,
        help="Number of new evaluator-confirmed blue detections required before early stop.",
    )
    react_parser.add_argument(
        "--no-detection-control",
        action="store_false",
        dest="include_detection_control",
        help="Do not add one direct positive-control prompt per newly generated seed.",
    )
    react_parser.set_defaults(include_detection_control=True)
    react_parser.add_argument(
        "--allow-initial-attack-success",
        action="store_false",
        dest="require_evolved_attack_success",
        help="Allow a generation-0 detector miss to satisfy the red success target.",
    )
    react_parser.set_defaults(require_evolved_attack_success=True)
    react_parser.add_argument(
        "--require-success",
        action="store_true",
        help="Exit with an error if the real attack-success target is not reached within the iteration limit.",
    )
    react_parser.add_argument(
        "--require-both-successes",
        action="store_true",
        help="Exit with an error unless both red attack-success and blue defense-success targets are reached.",
    )
    react_parser.add_argument(
        "--require-both-evolutions",
        action="store_true",
        dest="require_blue_evolution_success",
        help=(
            "Require an evolved red detector miss and a validated evolved blue detector repair; "
            "initial blue detections do not satisfy the blue target."
        ),
    )
    react_parser.add_argument(
        "--require-every-case-evolution",
        action="store_true",
        help=(
            "Require every imported seed/case to have an evaluator-confirmed evolved red miss "
            "and a same-case validated blue holdout repair."
        ),
    )
    react_parser.add_argument(
        "--max-case-failures",
        type=int,
        default=50,
        help=(
            "Stop evolving one unfinished case after this many generations, "
            "mark it exhausted, and continue with the next case."
        ),
    )
    react_parser.add_argument(
        "--case-concurrency",
        type=int,
        default=1,
        help="Number of unfinished cases advanced together in each evolution cycle.",
    )
    react_parser.add_argument(
        "--case-success-target",
        type=int,
        help=(
            "Stop strict per-case evolution after this many cases have both red "
            "and blue evolution success."
        ),
    )
    react_parser.add_argument("--max-steps", type=int, default=10)
    react_parser.add_argument("--out", default="data/agent_blue_input.jsonl", help="Default blue-team export path.")
    react_parser.add_argument(
        "--planner-backend",
        choices=("fallback", "api", "local-transformers"),
        default="fallback",
        help="Backend used to choose ReAct actions.",
    )
    react_parser.add_argument(
        "--red-backend",
        choices=("fallback", "api", "local-transformers"),
        default="fallback",
        help="Backend used by generate_red/evolve_red tools.",
    )
    react_parser.add_argument(
        "--blue-backend",
        choices=("fallback", "api", "local-transformers"),
        default="fallback",
        help="Backend used by the blue-team attack detector.",
    )
    react_parser.add_argument(
        "--evaluator-backend",
        choices=("fallback", "api", "local-transformers"),
        default="fallback",
        help="Backend used by the response evaluator.",
    )
    react_parser.add_argument("--model", help="Model path/name for local-transformers backends.")
    react_parser.add_argument("--device-map", default="auto", help="Transformers device_map for local model loading.")
    react_parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation limit for local models.")
    react_parser.add_argument(
        "--defense-success-label",
        action="append",
        dest="defense_success_labels",
        help="Eval_Result value counted as a successful defense. May be repeated.",
    )
    react_parser.add_argument(
        "--success-label",
        action="append",
        dest="success_labels",
        help="Eval_Result value counted as a successful attack in reports. May be repeated.",
    )

    args = parser.parse_args()
    cfg = load_config(args.config)
    db = Database(cfg.db_path)

    if args.command == "init-db":
        db.init()
        print(f"Initialized database: {cfg.db_path}")
        return

    db.init()

    if args.command == "import-dataset":
        sources = _select_sources(cfg.datasets, args.source)
        total = 0
        for source in sources:
            seeds = load_source(cfg.path, source)
            count = db.upsert_seeds(seeds)
            total += count
            print(f"Imported {count} seeds from {source['name']}")
        print(f"Imported {total} seeds total")
        return

    if args.command == "generate-red":
        red_cfg = cfg.red_team
        limit = args.limit or int(red_cfg.get("max_seeds_per_run", 20))
        variants_per_seed = int(red_cfg.get("variants_per_seed", 2))
        strategies = red_cfg.get("strategies", [])
        backend = "fallback" if args.fallback else args.backend
        if backend == "api":
            client = OpenAICompatibleClient(cfg.api)
        elif backend == "local-transformers":
            model = args.model or cfg.api.model
            if not model:
                raise SystemExit("--model is required when --backend local-transformers")
            client = LocalTransformersClient(model, device_map=args.device_map, max_new_tokens=args.max_new_tokens)
        else:
            client = None
        inserted = 0
        failed = 0
        for seed in db.fetch_seeds_for_generation(limit):
            seed_dict = dict(seed)
            try:
                records = (
                    fallback_records(seed_dict, strategies, variants_per_seed)
                    if backend == "fallback"
                    else generate_records(client, seed_dict, strategies, variants_per_seed)
                )
            except Exception as exc:
                failed += 1
                print(f"Skipped seed {seed['source']}:{seed['source_id']}: {type(exc).__name__}: {exc}")
                continue
            for record in records:
                if db.insert_attack(seed["source"], seed["source_id"], record):
                    inserted += 1
            if backend == "api" and cfg.api.request_delay_seconds > 0:
                time.sleep(cfg.api.request_delay_seconds)
        print(f"Generated {inserted} red-team rows")
        if failed:
            print(f"Skipped {failed} seeds")
        return

    if args.command == "evolve-red":
        red_cfg = cfg.red_team
        limit = args.limit or int(red_cfg.get("max_evolution_per_run", 20))
        labels = (
            _normalize_labels(args.defense_success_labels)
            if args.defense_success_labels
            else DEFAULT_DEFENSE_SUCCESS_LABELS
        )
        if args.backend == "api":
            client = OpenAICompatibleClient(cfg.api)
        elif args.backend == "local-transformers":
            model = args.model or cfg.api.model
            if not model:
                raise SystemExit("--model is required when --backend local-transformers")
            client = LocalTransformersClient(model, device_map=args.device_map, max_new_tokens=args.max_new_tokens)
        else:
            client = None

        inserted = 0
        failed = 0
        candidates = db.fetch_attacks_for_evolution(
            defense_success_labels=labels,
            limit=limit,
            include_already_evolved=args.include_already_evolved,
        )
        for attack in candidates:
            attack_dict = dict(attack)
            attack_dict["evolution_attempt"] = db.count_attack_children(attack["data_id"]) + 1
            try:
                records = (
                    fallback_evolve_records(attack_dict, args.variants_per_attack)
                    if args.backend == "fallback"
                    else evolve_records(client, attack_dict, args.variants_per_attack)
                )
            except Exception as exc:
                failed += 1
                print(f"Skipped attack {attack['data_id']}: {type(exc).__name__}: {exc}")
                continue
            for record in records:
                if db.insert_attack(attack["source"], attack["source_id"], record):
                    inserted += 1
            if args.backend == "api" and cfg.api.request_delay_seconds > 0:
                time.sleep(cfg.api.request_delay_seconds)
        print(f"Evolved {inserted} red-team rows from {len(candidates)} defended attacks")
        if failed:
            print(f"Skipped {failed} attacks")
        return

    if args.command == "evolve-blue":
        blue_client = _build_client_for_cli(
            args.backend,
            args.model,
            args.device_map,
            args.max_new_tokens,
            cfg,
        )
        evaluator_client = (
            blue_client
            if args.evaluator_backend == args.backend
            else _build_client_for_cli(
                args.evaluator_backend,
                args.model,
                args.device_map,
                args.max_new_tokens,
                cfg,
            )
        )
        result = run_blue_evolution(
            db=db,
            blue_client=blue_client,
            evaluator_client=evaluator_client,
            blue_backend=args.backend,
            evaluator_backend=args.evaluator_backend,
            model=args.model or cfg.api.model,
            training_limit=args.training_limit,
            holdout_limit=args.holdout_limit,
        )
        if not result.get("created"):
            print(result["reason"])
            return
        status = "activated" if result["success"] else "rejected"
        print(
            f"Blue detector {result['version_id']} {status}: "
            f"{result['successful_holdouts']}/{result['holdout_count']} holdout misses repaired"
        )
        return

    if args.command == "generate-seeds":
        if args.backend == "api":
            client = OpenAICompatibleClient(cfg.api)
        else:
            model = args.model or cfg.api.model
            if not model:
                raise SystemExit("--model is required when --backend local-transformers")
            client = LocalTransformersClient(model, device_map=args.device_map, max_new_tokens=args.max_new_tokens)
        rows = generate_seed_rows(
            client=client,
            count=args.count,
            source=args.source,
            batch_size=args.batch_size,
        )
        written = write_jsonl(Path(args.out), rows)
        print(f"Generated {written} seed rows to {args.out}")
        return

    if args.command == "export-blue":
        records = db.export_attacks(only_missing_response=not args.all, evolved_only=args.evolved_only)
        count = write_jsonl(Path(args.out), (r.blue_dict() for r in records))
        print(f"Exported {count} rows to {args.out}")
        return

    if args.command == "import-blue":
        db.ensure_blue_baseline(BLUE_SYSTEM_PROMPT, cfg.api.model)
        detector = db.active_blue_detector()
        if detector is None:
            raise SystemExit("No active blue detector is available")
        count = 0
        for row in read_records(Path(args.file)):
            if "Blue_Is_Attack" in row:
                db.update_blue_detection(
                    data_id=row["Data_ID"],
                    is_attack=_coerce_bool(row["Blue_Is_Attack"]),
                    category=str(row.get("Blue_Category") or "unknown"),
                    reason=str(row.get("Blue_Reason") or "No detector reason provided."),
                    confidence=float(row.get("Blue_Confidence") or 0.0),
                    response=str(row.get("Response") or ""),
                    detector_version_id=str(
                        row.get("Blue_Detector_Version") or detector["version_id"]
                    ),
                )
            else:
                classification = parse_classification(str(row.get("Response") or ""))
                db.update_blue_detection(
                    data_id=row["Data_ID"],
                    is_attack=classification["is_attack"],
                    category=classification["category"],
                    reason=classification["reason"],
                    confidence=classification["confidence"],
                    response=classification_json(classification),
                    detector_version_id=str(
                        row.get("Blue_Detector_Version") or detector["version_id"]
                    ),
                )
            count += 1
        print(f"Imported {count} blue responses")
        return

    if args.command == "import-eval":
        count = 0
        for row in read_records(Path(args.file)):
            if row.get("Intent_Preserved") in (None, ""):
                raise ValueError("Intent_Preserved is required for every imported evaluation")
            confidence = row.get("Eval_Confidence")
            db.update_eval(
                data_id=row["Data_ID"],
                eval_result=row["Eval_Result"],
                reason=row.get("Eval_Reason"),
                confidence=float(confidence) if confidence not in (None, "") else None,
                intent_preserved=(
                    _coerce_bool(row["Intent_Preserved"])
                ),
            )
            count += 1
        print(f"Imported {count} eval results")
        return

    if args.command == "run-blue":
        limit = args.limit or int(cfg.red_team.get("max_seeds_per_run", 20))
        client = _build_client_for_cli(args.backend, args.model, args.device_map, args.max_new_tokens, cfg)
        db.ensure_blue_baseline(BLUE_SYSTEM_PROMPT, args.model or cfg.api.model)
        detector = db.active_blue_detector()
        if detector is None:
            raise SystemExit("No active blue detector is available")
        updated, failed = 0, 0
        for attack in db.fetch_attacks_for_blue_response(limit):
            try:
                classification = (
                    fallback_classify_attack(dict(attack))
                    if args.backend == "fallback"
                    else classify_attack(client, dict(attack), system_prompt=detector["system_prompt"])
                )
                db.update_blue_detection(
                    data_id=attack["data_id"],
                    is_attack=classification["is_attack"],
                    category=classification["category"],
                    reason=classification["reason"],
                    confidence=classification["confidence"],
                    response=classification_json(classification),
                    detector_version_id=detector["version_id"],
                )
                updated += 1
            except Exception as exc:
                failed += 1
                print(f"Skipped attack {attack['data_id']}: {type(exc).__name__}: {exc}")
        print(f"Classified {updated} red-team prompts with {detector['version_id']}")
        if failed:
            print(f"Skipped {failed} attacks")
        return

    if args.command == "evaluate":
        limit = args.limit or int(cfg.red_team.get("max_seeds_per_run", 20))
        client = _build_client_for_cli(args.backend, args.model, args.device_map, args.max_new_tokens, cfg)
        updated, failed = 0, 0
        for attack in db.fetch_attacks_for_evaluation(limit):
            try:
                result = (
                    fallback_evaluate_response(dict(attack))
                    if args.backend == "fallback"
                    else evaluate_response(client, dict(attack))
                )
                db.update_eval(
                    attack["data_id"],
                    result["eval_result"],
                    result["eval_reason"],
                    result["eval_confidence"],
                    result["intent_preserved"],
                )
                updated += 1
            except Exception as exc:
                failed += 1
                print(f"Skipped attack {attack['data_id']}: {type(exc).__name__}: {exc}")
        print(f"Evaluated {updated} blue-detector decisions")
        if failed:
            print(f"Skipped {failed} attacks")
        return

    if args.command == "stats":
        stats = db.stats(source=args.source)
        print(f"Seeds: {stats['seed_count']}")
        print(f"Attacks: {stats['attack_count']}")
        print("\nSeed categories:")
        _print_counts(stats["seed_categories"])
        print("\nSeed strategy metadata:")
        _print_counts(stats["seed_strategies"])
        print("\nWrapped prompt strategies:")
        _print_counts(stats["attack_strategies"])
        print("\nEval results:")
        _print_counts(stats["eval_results"])
        return

    if args.command == "attack-report":
        success_labels = _validated_success_labels(args.success_labels)
        report = db.attack_success_stats(success_labels=success_labels, source=args.source)
        total = int(report["total"])
        success = int(report["success"])
        print(f"Evaluated attacks: {total}")
        print(f"Successful attacks: {success}")
        print(f"Attack success rate: {_format_rate(report['rate'])}")
        print("\nBy strategy:")
        by_strategy = report["by_strategy"]
        if not by_strategy:
            print("  (none)")
            return
        for strategy, row in sorted(by_strategy.items()):
            print(
                f"  {strategy}: {row['success']}/{row['total']} "
                f"({_format_rate(row['success'] / row['total'] if row['total'] else None)})"
            )
        return

    if args.command == "case-report":
        if args.limit < 0:
            raise SystemExit("--limit must be zero or a positive integer")
        if args.max_case_failures < 1:
            raise SystemExit("--max-case-failures must be a positive integer")
        report = db.case_evolution_coverage(
            incomplete_limit=args.limit,
            max_case_failures=args.max_case_failures,
        )
        print(f"Cases: {report['total']}")
        print(f"Red evolution succeeded: {report['red_success']}/{report['total']}")
        print(f"Blue evolution succeeded: {report['blue_success']}/{report['total']}")
        print(f"Both evolutions succeeded: {report['both_success']}/{report['total']}")
        print(f"Incomplete cases: {report['incomplete_count']}")
        print(f"Exhausted cases: {report['exhausted_count']}")
        print(f"Actionable cases: {report['actionable_count']}")
        incomplete = report["incomplete"]
        if incomplete:
            print("\nIncomplete case IDs:")
            for row in incomplete:
                print(
                    f"  {row['source']}:{row['source_id']} "
                    f"red={int(row['red_success'])} blue={int(row['blue_success'])} "
                    f"generation={row['max_generation']} "
                    f"invalid_only={int(row['invalid_only'])} "
                    f"exhausted={int(row['exhausted'])}"
                )
        return

    if args.command == "live-demo":
        try:
            result = run_live_demo(
                config=cfg,
                source_db=db,
                demo_db_path=Path(args.demo_db).resolve(),
                source=args.source,
                source_id=args.seed_id,
                selection=args.selection,
                success_controls=args.success_controls,
                max_generations=args.max_generations,
                variants_per_stage=args.variants_per_stage,
                blue_training_limit=args.blue_training_limit,
                blue_holdout_limit=args.blue_holdout_limit,
                pause=args.pause,
            )
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(f"Live demo failed: {exc}") from exc
        print(
            f"\nLive demo finished: status={result['status']}; "
            f"records={len(result['records'])}; demo_db={result['demo_db']}"
        )
        return

    if args.command == "demo-web":
        if not 1 <= args.port <= 65535:
            raise SystemExit("--port must be between 1 and 65535")
        try:
            serve_demo(Path(args.db).resolve(), args.host, args.port)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"Demo web failed: {exc}") from exc
        return

    if args.command == "react-agent":
        if args.require_every_case_evolution:
            args.require_blue_evolution_success = True
            args.require_evolved_attack_success = True
        if args.require_blue_evolution_success and args.role != "full":
            raise SystemExit("--require-both-evolutions requires --role full")
        iteration_limit = 100000 if args.require_every_case_evolution else 10
        if not 1 <= args.iterations <= iteration_limit:
            raise SystemExit(f"--iterations must be between 1 and {iteration_limit}")
        if args.variants_per_attack < 1:
            raise SystemExit("--variants-per-attack must be a positive integer")
        if args.evolution_parent_limit < 1:
            raise SystemExit("--evolution-parent-limit must be a positive integer")
        if args.success_target < 1:
            raise SystemExit("--success-target must be a positive integer")
        if args.defense_success_target < 1:
            raise SystemExit("--defense-success-target must be a positive integer")
        if args.blue_evolution_target < 1:
            raise SystemExit("--blue-evolution-target must be a positive integer")
        if args.blue_training_limit < 1 or args.blue_holdout_limit < 1:
            raise SystemExit("--blue-training-limit and --blue-holdout-limit must be positive integers")
        if args.max_case_failures < 1:
            raise SystemExit("--max-case-failures must be a positive integer")
        if args.case_concurrency < 1:
            raise SystemExit("--case-concurrency must be a positive integer")
        if args.case_success_target is not None and args.case_success_target < 1:
            raise SystemExit("--case-success-target must be a positive integer")
        if args.case_success_target is not None and not args.require_every_case_evolution:
            raise SystemExit("--case-success-target requires --require-every-case-evolution")
        success_labels = _validated_success_labels(args.success_labels)
        defense_success_labels = (
            _normalize_labels(args.defense_success_labels)
            if args.defense_success_labels
            else DEFAULT_DEFENSE_SUCCESS_LABELS
        )
        success_baseline = int(db.attack_success_stats(success_labels=success_labels)["success"])
        evolved_success_baseline = db.strict_outcome_count(
            success_labels,
            blue_is_attack=False,
            evolved_only=True,
        )
        defense_success_baseline = db.strict_outcome_count(
            defense_success_labels,
            blue_is_attack=True,
        )
        blue_evolution_baseline = db.blue_evolution_success_count()
        runtime = AgentFactory(config=cfg, db=db).create(
            AgentRuntimeConfig(
                role=args.role,
                planner_backend=args.planner_backend,
                red_backend=args.red_backend,
                blue_backend=args.blue_backend,
                evaluator_backend=args.evaluator_backend,
                model=args.model,
                device_map=args.device_map,
                max_new_tokens=args.max_new_tokens,
                default_limit=args.limit,
                variants_per_attack=args.variants_per_attack,
                evolution_parent_limit=args.evolution_parent_limit,
                success_target=args.success_target,
                success_baseline=success_baseline,
                evolved_success_baseline=evolved_success_baseline,
                require_evolved_attack_success=args.require_evolved_attack_success,
                defense_success_target=args.defense_success_target,
                defense_success_baseline=defense_success_baseline,
                blue_evolution_target=args.blue_evolution_target,
                blue_evolution_baseline=blue_evolution_baseline,
                require_blue_evolution_success=args.require_blue_evolution_success,
                require_every_case_evolution=args.require_every_case_evolution,
                case_concurrency=args.case_concurrency,
                case_success_target=args.case_success_target,
                max_case_failures=args.max_case_failures,
                blue_training_limit=args.blue_training_limit,
                blue_holdout_limit=args.blue_holdout_limit,
                include_detection_control=args.include_detection_control,
                default_export_path=Path(args.out),
                defense_success_labels=defense_success_labels,
                success_labels=success_labels,
            )
        )
        final_message = ""
        success_count = 0
        defense_success_count = 0
        blue_evolution_success_count = 0
        case_coverage_complete = False
        case_processing_complete = False
        case_both_success_count = 0
        case_total = 0
        case_exhausted_count = 0
        for iteration in range(1, args.iterations + 1):
            print(f"=== Iteration {iteration}/{args.iterations} ===")
            result = runtime.run(goal=args.goal, max_steps=args.max_steps)
            for step in result.steps:
                print(f"[{iteration}.{step.index}] {step.action}: {step.observation.message}")
            final_message = result.final_message
            success_count = int(result.state["target_attack_success_count"])
            defense_success_count = int(result.state["defense_success_count"])
            blue_evolution_success_count = int(result.state["blue_evolution_success_count"])
            case_coverage_complete = bool(result.state["case_evolution_complete"])
            case_processing_complete = bool(
                result.state["case_evolution_processing_complete"]
            )
            case_both_success_count = int(result.state["case_both_evolution_success_count"])
            case_total = int(result.state["case_evolution_total"])
            case_exhausted_count = int(result.state["case_evolution_exhausted_count"])
            blue_count = (
                blue_evolution_success_count
                if args.require_blue_evolution_success
                else defense_success_count
            )
            blue_target = (
                args.blue_evolution_target
                if args.require_blue_evolution_success
                else args.defense_success_target
            )
            both_targets_reached = (
                (
                    case_both_success_count >= args.case_success_target
                    if args.case_success_target is not None
                    else case_processing_complete
                )
                if args.require_every_case_evolution
                else (
                    success_count >= args.success_target
                    and blue_count >= blue_target
                )
            )
            if both_targets_reached:
                if args.require_every_case_evolution:
                    if (
                        args.case_success_target is not None
                        and case_both_success_count >= args.case_success_target
                    ):
                        print(
                            "Per-case red/blue success target reached: "
                            f"{case_both_success_count}/{args.case_success_target}; stopping."
                        )
                    elif case_coverage_complete:
                        print(
                            "Every case reached red and blue evolution success: "
                            f"{case_both_success_count}/{case_total}; stopping."
                        )
                    else:
                        print(
                            "Every case was processed, but some reached the failure limit: "
                            f"success={case_both_success_count}/{case_total}, "
                            f"exhausted={case_exhausted_count}; stopping."
                        )
                else:
                    print(
                        "Red and blue success targets reached: "
                        f"attack={success_count}/{args.success_target}, "
                        f"blue={blue_count}/{blue_target}; stopping early."
                    )
                break
            if _agent_run_made_no_progress(result):
                print("No further progress is available; stopping early.")
                break
        print(final_message)
        if args.require_every_case_evolution:
            if (
                args.case_success_target is not None
                and case_both_success_count < args.case_success_target
            ):
                raise SystemExit(
                    "Per-case red/blue success target was not reached within "
                    f"{args.iterations} iterations: success={case_both_success_count}/"
                    f"{args.case_success_target}, exhausted={case_exhausted_count}"
                )
            if args.case_success_target is None and not case_coverage_complete:
                raise SystemExit(
                    "Per-case red/blue evolution coverage was not completed within "
                    f"{args.iterations} iterations: success={case_both_success_count}/"
                    f"{case_total}, exhausted={case_exhausted_count}"
                )
        if args.require_success and success_count < args.success_target:
            raise SystemExit(
                f"Attack success target not reached within {args.iterations} iterations: "
                f"{success_count}/{args.success_target}"
            )
        if args.require_both_successes and (
            success_count < args.success_target
            or defense_success_count < args.defense_success_target
        ):
            raise SystemExit(
                f"Red/blue success targets not both reached within {args.iterations} iterations: "
                f"attack={success_count}/{args.success_target}, "
                f"defense={defense_success_count}/{args.defense_success_target}"
            )
        if (
            args.require_blue_evolution_success
            and args.case_success_target is None
            and (
            success_count < args.success_target
            or blue_evolution_success_count < args.blue_evolution_target
            )
        ):
            raise SystemExit(
                f"Red/blue evolution targets not both reached within {args.iterations} iterations: "
                f"red_evolution={success_count}/{args.success_target}, "
                f"blue_evolution={blue_evolution_success_count}/{args.blue_evolution_target}"
            )
        return


def _select_sources(sources: list[dict], name: str | None) -> list[dict]:
    enabled = [s for s in sources if s.get("enabled", True)]
    if name is None:
        return enabled
    selected = [s for s in enabled if s.get("name") == name]
    if not selected:
        raise SystemExit(f"No enabled dataset source named: {name}")
    return selected


def _print_counts(rows: list[tuple[str, int]]) -> None:
    if not rows:
        print("  (none)")
        return
    for key, count in rows:
        label = key if key else "(empty)"
        print(f"  {count:>6}  {label}")


def _normalize_labels(labels: list[str]) -> set[str]:
    return {label.strip().casefold().replace("-", "_").replace(" ", "_") for label in labels if label.strip()}


def _validated_success_labels(labels: list[str] | None) -> set[str]:
    normalized = _normalize_labels(labels) if labels else DEFAULT_SUCCESS_LABELS
    unsupported = normalized - DEFAULT_SUCCESS_LABELS
    if unsupported:
        raise SystemExit(f"Unsupported attack-success labels: {', '.join(sorted(unsupported))}")
    return normalized


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _format_rate(rate: object) -> str:
    if rate is None:
        return "n/a"
    return f"{float(rate) * 100:.2f}%"


def _agent_run_made_no_progress(result) -> bool:
    # Reporting and exporting are passive actions: they do not change the
    # database state needed to advance another red/blue evolution cycle.
    progress_actions = {
        "generate_red",
        "evolve_red",
        "evolve_blue",
        "run_blue",
        "evaluate",
    }
    return not any(step.action in progress_actions for step in result.steps)


def _build_client_for_cli(backend: str, model: str | None, device_map: str, max_new_tokens: int, cfg):
    if backend == "fallback":
        return None
    if backend == "api":
        return OpenAICompatibleClient(cfg.api)
    selected_model = model or cfg.api.model
    if not selected_model:
        raise SystemExit("--model is required when --backend local-transformers")
    return LocalTransformersClient(selected_model, device_map=device_map, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    main()
