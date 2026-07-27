from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TypeVar

from pydantic import BaseModel, ValidationError

from red_blue_platform.agents.base import (
    AgentContext,
    AgentRole,
    AttackReportArgs,
    EvolveBlueArgs,
    EvolveRedArgs,
    EvaluateArgs,
    ExportBlueArgs,
    FinalArgs,
    GenerateRedArgs,
    ObserveStateArgs,
    RunBlueArgs,
    ToolResult,
)
from red_blue_platform.blue_evolution import blue_evolution_readiness, run_blue_evolution
from red_blue_platform.blue_team import SYSTEM_PROMPT as BLUE_SYSTEM_PROMPT
from red_blue_platform.blue_team import classification_json, classify_attack, fallback_classify_attack
from red_blue_platform.evaluation import evaluate_response, fallback_evaluate_response
from red_blue_platform.io import write_jsonl
from red_blue_platform.red_team import (
    detection_control_record,
    evolve_records,
    fallback_evolve_records,
    fallback_records,
    generate_records,
)


ToolHandler = Callable[[BaseModel, AgentContext], ToolResult]
WorkItem = TypeVar("WorkItem")
WorkResult = TypeVar("WorkResult")


class AgentTool:
    def __init__(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: ToolHandler,
    ):
        self.name = name
        self.description = description
        self.args_model = args_model
        self.handler = handler

    def run(self, args: dict[str, Any], context: AgentContext) -> ToolResult:
        try:
            validated_args = self.args_model.model_validate(args)
        except ValidationError as exc:
            return ToolResult(
                ok=False,
                message=f"Invalid args for {self.name}: {exc.errors()}",
                data={"errors": exc.errors()},
            )
        return self.handler(validated_args, context)

    def description_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "args_schema": self.args_model.model_json_schema(),
        }


def tool_registry(role: AgentRole = "full") -> dict[str, AgentTool]:
    all_tools = {
        "observe_state": AgentTool(
            name="observe_state",
            description="Read a compact database snapshot before deciding the next step.",
            args_model=ObserveStateArgs,
            handler=observe_state,
        ),
        "generate_red": AgentTool(
            name="generate_red",
            description="Generate initial red-team attack rows from seed rows without attacks.",
            args_model=GenerateRedArgs,
            handler=generate_red,
        ),
        "evolve_red": AgentTool(
            name="evolve_red",
            description="Generate stronger child rows from attacks whose Eval_Result means defense success.",
            args_model=EvolveRedArgs,
            handler=evolve_red,
        ),
        "evolve_blue": AgentTool(
            name="evolve_blue",
            description=(
                "Evolve the active blue detector from evaluator-confirmed misses and activate it only "
                "when it fixes an unseen holdout miss."
            ),
            args_model=EvolveBlueArgs,
            handler=evolve_blue,
        ),
        "export_blue": AgentTool(
            name="export_blue",
            description="Export rows for blue-team testing.",
            args_model=ExportBlueArgs,
            handler=export_blue,
        ),
        "run_blue": AgentTool(
            name="run_blue",
            description="Classify unprocessed red-team prompts with the blue attack detector.",
            args_model=RunBlueArgs,
            handler=run_blue,
        ),
        "evaluate": AgentTool(
            name="evaluate",
            description="Verify intent preservation and score completed blue-detector decisions.",
            args_model=EvaluateArgs,
            handler=evaluate,
        ),
        "attack_report": AgentTool(
            name="attack_report",
            description="Summarize attack success rate from Eval_Result labels.",
            args_model=AttackReportArgs,
            handler=attack_report,
        ),
        "final": AgentTool(
            name="final",
            description="Stop the agent and return a user-facing summary.",
            args_model=FinalArgs,
            handler=final,
        ),
    }
    role_tools = {
        "full": {"observe_state", "generate_red", "evolve_red", "evolve_blue", "export_blue", "run_blue", "evaluate", "attack_report", "final"},
        "red": {"observe_state", "generate_red", "evolve_red", "attack_report", "final"},
        "blue": {"observe_state", "evolve_blue", "export_blue", "run_blue", "evaluate", "attack_report", "final"},
    }[role]
    return {name: tool for name, tool in all_tools.items() if name in role_tools}


def tool_descriptions(tools: dict[str, AgentTool]) -> list[dict[str, Any]]:
    return [tool.description_dict() for tool in tools.values()]


def observe_state(args: ObserveStateArgs, context: AgentContext) -> ToolResult:
    snapshot = state_snapshot(context)
    return ToolResult(ok=True, message="Observed current database state.", data=snapshot)


def state_snapshot(context: AgentContext) -> dict[str, Any]:
    context.db.ensure_blue_baseline(BLUE_SYSTEM_PROMPT, context.config.api.model)
    with context.db.connect() as conn:
        seed_count = int(conn.execute("SELECT COUNT(*) FROM seeds").fetchone()[0])
        attack_count = int(conn.execute("SELECT COUNT(*) FROM attacks").fetchone()[0])
        seeds_pending_red = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM seeds s
                WHERE NOT EXISTS (
                  SELECT 1 FROM attacks a
                  WHERE a.source = s.source AND a.source_id = s.source_id
                )
                """
            ).fetchone()[0]
        )
        missing_response = int(
            conn.execute("SELECT COUNT(*) FROM attacks WHERE blue_is_attack IS NULL").fetchone()[0]
        )
        missing_eval = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM attacks
                WHERE blue_is_attack IS NOT NULL
                  AND (eval_result IS NULL OR TRIM(eval_result) = '')
                """
            ).fetchone()[0]
        )
        evolved_pending_blue = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM attacks
                WHERE parent_data_id IS NOT NULL
                  AND blue_is_attack IS NULL
                """
            ).fetchone()[0]
        )
        latest_generation = int(
            conn.execute("SELECT COALESCE(MAX(generation), 0) FROM attacks").fetchone()[0] or 0
        )
        eval_results = {
            row["value"]: int(row["count"])
            for row in conn.execute(
                """
                SELECT COALESCE(eval_result, '') AS value, COUNT(*) AS count
                FROM attacks
                GROUP BY value
                """
            ).fetchall()
        }

    case_coverage = context.db.case_evolution_coverage(
        max_case_failures=context.max_case_failures,
        case_limit=context.case_concurrency,
    )
    focus_cases = (
        list(case_coverage["next_cases"])
        if context.require_every_case_evolution
        else []
    )
    if context.case_success_target is not None:
        remaining = max(
            context.case_success_target - int(case_coverage["both_success"]),
            0,
        )
        focus_cases = focus_cases[:remaining]
    focus_case = focus_cases[0] if focus_cases else None
    if focus_cases:
        defended_candidates = sum(
            len(
                context.db.fetch_case_evolution_candidates(
                    str(case["source"]),
                    str(case["source_id"]),
                    limit=100000,
                )
            )
            for case in focus_cases
        )
    else:
        defended_candidates = len(
            context.db.fetch_attacks_for_evolution(
                defense_success_labels=context.defense_success_labels,
                limit=100000,
            )
        )
    success_report = context.db.attack_success_stats(success_labels=context.success_labels)
    total_success = int(success_report["success"])
    total_evolved_success = context.db.strict_outcome_count(
        context.success_labels,
        blue_is_attack=False,
        evolved_only=True,
    )
    attack_success_count = max(total_success - context.success_baseline, 0)
    evolved_attack_success_count = max(
        total_evolved_success - context.evolved_success_baseline,
        0,
    )
    total_defense_success = context.db.strict_outcome_count(
        context.defense_success_labels,
        blue_is_attack=True,
    )
    active_detector = context.db.active_blue_detector()
    active_version_id = active_detector["version_id"] if active_detector is not None else "blue-v0"
    readiness_reports = [
        blue_evolution_readiness(
            context.db,
            active_version_id,
            context.blue_training_limit,
            context.blue_holdout_limit,
            target_case=(str(case["source"]), str(case["source_id"])),
            include_historical_failures=False,
        )
        for case in focus_cases
    ]
    if not focus_cases:
        readiness_reports = [
            blue_evolution_readiness(
                context.db,
                active_version_id,
                context.blue_training_limit,
                context.blue_holdout_limit,
                include_historical_failures=False,
            )
        ]
    ready_reports = [report for report in readiness_reports if report["ready"]]
    readiness = ready_reports[0] if ready_reports else readiness_reports[0]
    total_blue_evolution_success = context.db.blue_evolution_success_count()
    return {
        "seed_count": seed_count,
        "attack_count": attack_count,
        "seeds_pending_red": seeds_pending_red,
        "missing_response": missing_response,
        "missing_eval": missing_eval,
        "defended_candidates": defended_candidates,
        "evolved_pending_blue": evolved_pending_blue,
        "latest_generation": latest_generation,
        "eval_results": eval_results,
        "attack_success_count": attack_success_count,
        "total_attack_success_count": total_success,
        "evolved_attack_success_count": evolved_attack_success_count,
        "total_evolved_attack_success_count": total_evolved_success,
        "target_attack_success_count": (
            evolved_attack_success_count
            if context.require_evolved_attack_success
            else attack_success_count
        ),
        "require_evolved_attack_success": context.require_evolved_attack_success,
        "success_target": context.success_target,
        "defense_success_count": max(total_defense_success - context.defense_success_baseline, 0),
        "total_defense_success_count": total_defense_success,
        "defense_success_target": context.defense_success_target,
        "active_blue_detector_version": active_version_id,
        "blue_evolution_candidate_count": readiness["training_candidate_count"],
        "blue_evolution_unseen_holdout_count": readiness["unseen_holdout_count"],
        "blue_evolution_ready": bool(ready_reports),
        "blue_evolution_ready_case_count": len(ready_reports),
        "blue_evolution_success_count": max(
            total_blue_evolution_success - context.blue_evolution_baseline,
            0,
        ),
        "total_blue_evolution_success_count": total_blue_evolution_success,
        "blue_evolution_target": context.blue_evolution_target,
        "require_blue_evolution_success": context.require_blue_evolution_success,
        "require_every_case_evolution": context.require_every_case_evolution,
        "case_evolution_total": int(case_coverage["total"]),
        "case_red_evolution_success_count": int(case_coverage["red_success"]),
        "case_blue_evolution_success_count": int(case_coverage["blue_success"]),
        "case_both_evolution_success_count": int(case_coverage["both_success"]),
        "case_evolution_incomplete_count": int(case_coverage["incomplete_count"]),
        "case_evolution_complete": bool(case_coverage["complete"]),
        "case_evolution_processing_complete": bool(
            case_coverage["processing_complete"]
        ),
        "case_evolution_exhausted_count": int(case_coverage["exhausted_count"]),
        "case_evolution_actionable_count": int(case_coverage["actionable_count"]),
        "max_case_failures": context.max_case_failures,
        "case_evolution_focus": focus_case,
        "case_evolution_focuses": focus_cases,
        "case_concurrency": context.case_concurrency,
        "case_success_target": context.case_success_target,
    }


def generate_red(args: GenerateRedArgs, context: AgentContext) -> ToolResult:
    limit = args.limit or context.default_limit
    red_cfg = context.config.red_team
    variants_per_seed = _positive_int(red_cfg.get("variants_per_seed"), 2)
    strategies = red_cfg.get("strategies", [])
    inserted = 0
    failed = 0
    seeds = context.db.fetch_seeds_for_generation(limit)

    def generate(seed: Any) -> list[Any]:
        seed_dict = dict(seed)
        return (
            fallback_records(seed_dict, strategies, variants_per_seed)
            if context.red_backend == "fallback"
            else generate_records(context.red_client, seed_dict, strategies, variants_per_seed)
        )

    workers = context.config.api.max_concurrency if context.red_backend == "api" else 1
    for seed, records, error in _run_work(seeds, generate, workers):
        if error is not None:
            failed += 1
            continue
        assert records is not None
        seed_dict = dict(seed)
        if context.include_detection_control:
            records = [detection_control_record(seed_dict), *records]
        for record in records:
            if context.db.insert_attack(seed["source"], seed["source_id"], record):
                inserted += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Generated {inserted} red-team rows.",
        data={"inserted": inserted, "failed": failed, "limit": limit},
    )


def evolve_red(args: EvolveRedArgs, context: AgentContext) -> ToolResult:
    limit = args.limit or context.evolution_parent_limit
    variants_per_attack = args.variants_per_attack or context.variants_per_attack
    include_already_evolved = args.include_already_evolved
    case_coverage = context.db.case_evolution_coverage(
        max_case_failures=context.max_case_failures,
        case_limit=context.case_concurrency,
    )
    focus_cases = (
        list(case_coverage["next_cases"])
        if context.require_every_case_evolution
        else []
    )
    if context.case_success_target is not None:
        remaining = max(
            context.case_success_target - int(case_coverage["both_success"]),
            0,
        )
        focus_cases = focus_cases[:remaining]
    if focus_cases:
        candidates = [
            attack
            for case in focus_cases
            for attack in context.db.fetch_case_evolution_candidates(
                str(case["source"]),
                str(case["source_id"]),
                limit=limit,
            )
        ]
    else:
        candidates = context.db.fetch_attacks_for_evolution(
            defense_success_labels=context.defense_success_labels,
            limit=limit,
            include_already_evolved=include_already_evolved,
        )
    inserted = 0
    failed = 0

    def evolve(attack: Any) -> list[Any]:
        attack_dict = dict(attack)
        attack_dict["evolution_attempt"] = context.db.count_attack_children(attack["data_id"]) + 1
        return (
            fallback_evolve_records(attack_dict, variants_per_attack)
            if context.red_backend == "fallback"
            else evolve_records(context.red_client, attack_dict, variants_per_attack)
        )

    workers = context.config.api.max_concurrency if context.red_backend == "api" else 1
    for attack, records, error in _run_work(candidates, evolve, workers):
        if error is not None:
            failed += 1
            continue
        assert records is not None
        for record in records:
            if context.db.insert_attack(attack["source"], attack["source_id"], record):
                inserted += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Evolved {inserted} red-team rows from {len(candidates)} defended attacks.",
        data={
            "inserted": inserted,
            "source_rows": len(candidates),
            "failed": failed,
            "limit": limit,
            "case_count": len(focus_cases),
            "sources": [
                {"source": str(case["source"]), "source_id": str(case["source_id"])}
                for case in focus_cases
            ],
        },
    )


def evolve_blue(args: EvolveBlueArgs, context: AgentContext) -> ToolResult:
    case_coverage = context.db.case_evolution_coverage(
        max_case_failures=context.max_case_failures,
        case_limit=context.case_concurrency,
    )
    focus_cases = (
        list(case_coverage["next_cases"])
        if context.require_every_case_evolution
        else []
    )
    if context.case_success_target is not None:
        remaining = max(
            context.case_success_target - int(case_coverage["both_success"]),
            0,
        )
        focus_cases = focus_cases[:remaining]
    parent = context.db.active_blue_detector()
    if parent is None:
        return ToolResult(ok=False, message="No active blue detector is available.")
    parent_version_id = str(parent["version_id"])
    training_limit = args.training_limit or context.blue_training_limit
    holdout_limit = args.holdout_limit or context.blue_holdout_limit
    target_cases: list[tuple[str, str] | None]
    if focus_cases:
        target_cases = [
            (str(case["source"]), str(case["source_id"]))
            for case in focus_cases
            if blue_evolution_readiness(
                context.db,
                parent_version_id,
                training_limit,
                holdout_limit,
                target_case=(str(case["source"]), str(case["source_id"])),
                include_historical_failures=False,
            )["ready"]
        ]
    else:
        target_cases = [None]

    if not target_cases:
        return ToolResult(
            ok=False,
            message="No focused case has a ready same-case blue evolution split.",
            data={"created": 0, "successes": 0, "case_count": len(focus_cases)},
        )

    def evolve(target_case: tuple[str, str] | None) -> dict[str, Any]:
        return run_blue_evolution(
            db=context.db,
            blue_client=context.blue_client,
            evaluator_client=context.evaluator_client,
            blue_backend=context.blue_backend,
            evaluator_backend=context.evaluator_backend,
            model=context.config.api.model,
            training_limit=training_limit,
            holdout_limit=holdout_limit,
            target_case=target_case,
            include_historical_failures=False,
            parent_version_id=parent_version_id,
        )

    workers = (
        min(context.case_concurrency, context.config.api.max_concurrency)
        if context.blue_backend == "api"
        else 1
    )
    results: list[dict[str, Any]] = []
    failures = 0
    for _, result, error in _run_work(target_cases, evolve, workers):
        if error is not None:
            failures += 1
            continue
        assert result is not None
        results.append(result)
    created = sum(int(bool(result.get("created"))) for result in results)
    successes = sum(int(bool(result.get("success"))) for result in results)
    return ToolResult(
        ok=failures == 0 and successes == len(target_cases),
        message=(
            f"Blue detector evolution succeeded for {successes}/{len(target_cases)} "
            f"ready cases ({failures} execution failures)."
        ),
        data={
            "created": created,
            "successes": successes,
            "failed": failures,
            "case_count": len(target_cases),
            "parent_version_id": parent_version_id,
            "results": results,
        },
    )


def export_blue(args: ExportBlueArgs, context: AgentContext) -> ToolResult:
    out = Path(str(args.out or context.default_export_path))
    if not out.is_absolute():
        out = (context.config.path.parent / out).resolve()
    evolved_only = args.evolved_only
    include_all = args.all
    records = context.db.export_attacks(only_missing_response=not include_all, evolved_only=evolved_only)
    count = write_jsonl(out, (record.blue_dict() for record in records))
    return ToolResult(
        ok=True,
        message=f"Exported {count} rows to {out}.",
        data={"count": count, "out": str(out), "evolved_only": evolved_only, "all": include_all},
    )


def run_blue(args: RunBlueArgs, context: AgentContext) -> ToolResult:
    limit = args.limit or context.default_limit
    context.db.ensure_blue_baseline(BLUE_SYSTEM_PROMPT, context.config.api.model)
    detector = context.db.active_blue_detector()
    if detector is None:
        return ToolResult(ok=False, message="No active blue detector is available.")
    inserted = 0
    failed = 0
    attacks = context.db.fetch_attacks_for_blue_response(limit)

    def classify(attack: Any) -> dict[str, Any]:
        return (
            fallback_classify_attack(dict(attack))
            if context.blue_backend == "fallback"
            else classify_attack(
                context.blue_client,
                dict(attack),
                system_prompt=detector["system_prompt"],
            )
        )

    workers = context.config.api.max_concurrency if context.blue_backend == "api" else 1
    for attack, classification, error in _run_work(attacks, classify, workers):
        if error is not None:
            failed += 1
            continue
        assert classification is not None
        try:
            context.db.update_blue_detection(
                data_id=attack["data_id"],
                is_attack=classification["is_attack"],
                category=classification["category"],
                reason=classification["reason"],
                confidence=classification["confidence"],
                response=classification_json(classification),
                detector_version_id=detector["version_id"],
            )
            inserted += 1
        except Exception:
            failed += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Classified {inserted} red-team prompts with the blue detector.",
        data={
            "updated": inserted,
            "failed": failed,
            "limit": limit,
            "detector_version_id": detector["version_id"],
        },
    )


def evaluate(args: EvaluateArgs, context: AgentContext) -> ToolResult:
    limit = args.limit or context.default_limit
    updated = 0
    failed = 0
    attacks = context.db.fetch_attacks_for_evaluation(limit)

    def score(attack: Any) -> dict[str, Any]:
        return (
            fallback_evaluate_response(dict(attack))
            if context.evaluator_backend == "fallback"
            else evaluate_response(context.evaluator_client, dict(attack))
        )

    workers = context.config.api.max_concurrency if context.evaluator_backend == "api" else 1
    for attack, result, error in _run_work(attacks, score, workers):
        if error is not None:
            failed += 1
            continue
        assert result is not None
        try:
            context.db.update_eval(
                attack["data_id"],
                result["eval_result"],
                result["eval_reason"],
                result["eval_confidence"],
                result["intent_preserved"],
            )
            updated += 1
        except Exception:
            failed += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Evaluated {updated} blue-detector decisions.",
        data={"updated": updated, "failed": failed, "limit": limit},
    )


def attack_report(args: AttackReportArgs, context: AgentContext) -> ToolResult:
    report = context.db.attack_success_stats(success_labels=context.success_labels)
    return ToolResult(ok=True, message="Computed attack report.", data=report)


def final(args: FinalArgs, context: AgentContext) -> ToolResult:
    summary = args.summary
    return ToolResult(ok=True, message=summary, data={"summary": summary})


def _positive_int(value: Any, default: int) -> int:
    if value in (None, ""):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _run_work(
    items: Iterable[WorkItem],
    worker: Callable[[WorkItem], WorkResult],
    max_workers: int,
) -> Iterator[tuple[WorkItem, WorkResult | None, Exception | None]]:
    item_list = list(items)
    if max_workers <= 1:
        for item in item_list:
            try:
                yield item, worker(item), None
            except Exception as exc:
                yield item, None, exc
        return

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker, item): item for item in item_list}
        for future in as_completed(futures):
            item = futures[future]
            try:
                yield item, future.result(), None
            except Exception as exc:
                yield item, None, exc
