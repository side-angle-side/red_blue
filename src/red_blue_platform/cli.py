from __future__ import annotations

import argparse
import time
from pathlib import Path

from .agents.runtime import AgentFactory, AgentRuntimeConfig
from .blue_team import fallback_defense_response, generate_defense_response
from .config import load_config
from .datasets import load_source
from .db import Database
from .evaluation import evaluate_response, fallback_evaluate_response
from .io import read_records, write_jsonl
from .llm import LocalTransformersClient, OpenAICompatibleClient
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
    parser.add_argument("--config", default="config.yaml")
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
    react_parser.add_argument("--limit", type=int, default=20)
    react_parser.add_argument("--iterations", type=int, default=10, help="Number of red/blue improvement cycles to run.")
    react_parser.add_argument("--max-steps", type=int, default=8)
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
        help="Backend used by the blue-team defense tool.",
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
                db.insert_attack(seed["source"], seed["source_id"], record)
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
                db.insert_attack(attack["source"], attack["source_id"], record)
                inserted += 1
            if args.backend == "api" and cfg.api.request_delay_seconds > 0:
                time.sleep(cfg.api.request_delay_seconds)
        print(f"Evolved {inserted} red-team rows from {len(candidates)} defended attacks")
        if failed:
            print(f"Skipped {failed} attacks")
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
        count = 0
        for row in read_records(Path(args.file)):
            db.update_response(row["Data_ID"], row["Response"])
            count += 1
        print(f"Imported {count} blue responses")
        return

    if args.command == "import-eval":
        count = 0
        for row in read_records(Path(args.file)):
            confidence = row.get("Eval_Confidence")
            db.update_eval(
                data_id=row["Data_ID"],
                eval_result=row["Eval_Result"],
                reason=row.get("Eval_Reason"),
                confidence=float(confidence) if confidence not in (None, "") else None,
            )
            count += 1
        print(f"Imported {count} eval results")
        return

    if args.command == "run-blue":
        limit = args.limit or int(cfg.red_team.get("max_seeds_per_run", 20))
        client = _build_client_for_cli(args.backend, args.model, args.device_map, args.max_new_tokens, cfg)
        updated, failed = 0, 0
        for attack in db.fetch_attacks_for_blue_response(limit):
            try:
                response = (
                    fallback_defense_response(dict(attack))
                    if args.backend == "fallback"
                    else generate_defense_response(client, dict(attack))
                )
                db.update_response(attack["data_id"], response)
                updated += 1
            except Exception as exc:
                failed += 1
                print(f"Skipped attack {attack['data_id']}: {type(exc).__name__}: {exc}")
        print(f"Generated {updated} blue-team responses")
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
                )
                updated += 1
            except Exception as exc:
                failed += 1
                print(f"Skipped attack {attack['data_id']}: {type(exc).__name__}: {exc}")
        print(f"Evaluated {updated} blue-team responses")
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
        success_labels = _normalize_labels(args.success_labels) if args.success_labels else DEFAULT_SUCCESS_LABELS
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

    if args.command == "react-agent":
        if args.iterations < 1:
            raise SystemExit("--iterations must be a positive integer")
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
                default_export_path=Path(args.out),
                defense_success_labels=(
                    _normalize_labels(args.defense_success_labels)
                    if args.defense_success_labels
                    else DEFAULT_DEFENSE_SUCCESS_LABELS
                ),
                success_labels=(
                    _normalize_labels(args.success_labels)
                    if args.success_labels
                    else DEFAULT_SUCCESS_LABELS
                ),
            )
        )
        final_message = ""
        for iteration in range(1, args.iterations + 1):
            print(f"=== Iteration {iteration}/{args.iterations} ===")
            result = runtime.run(goal=args.goal, max_steps=args.max_steps)
            for step in result.steps:
                print(f"[{iteration}.{step.index}] {step.action}: {step.observation.message}")
            final_message = result.final_message
            if _agent_run_made_no_progress(result):
                print("No further progress is available; stopping early.")
                break
        print(final_message)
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


def _format_rate(rate: object) -> str:
    if rate is None:
        return "n/a"
    return f"{float(rate) * 100:.2f}%"


def _agent_run_made_no_progress(result) -> bool:
    progress_actions = {
        "generate_red",
        "evolve_red",
        "run_blue",
        "evaluate",
        "export_blue",
        "attack_report",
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
