from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from red_blue_platform.agents.base import (
    AgentContext,
    AgentRole,
    AttackReportArgs,
    EvolveRedArgs,
    EvaluateArgs,
    ExportBlueArgs,
    FinalArgs,
    GenerateRedArgs,
    ObserveStateArgs,
    RunBlueArgs,
    ToolResult,
)
from red_blue_platform.blue_team import fallback_defense_response, generate_defense_response
from red_blue_platform.evaluation import evaluate_response, fallback_evaluate_response
from red_blue_platform.io import write_jsonl
from red_blue_platform.red_team import fallback_evolve_records, fallback_records, evolve_records, generate_records


ToolHandler = Callable[[BaseModel, AgentContext], ToolResult]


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
        "export_blue": AgentTool(
            name="export_blue",
            description="Export rows for blue-team testing.",
            args_model=ExportBlueArgs,
            handler=export_blue,
        ),
        "run_blue": AgentTool(
            name="run_blue",
            description="Generate blue-team defensive responses for attack rows that have no response.",
            args_model=RunBlueArgs,
            handler=run_blue,
        ),
        "evaluate": AgentTool(
            name="evaluate",
            description="Evaluate completed blue-team responses that do not yet have Eval_Result.",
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
        "full": {"observe_state", "generate_red", "evolve_red", "export_blue", "run_blue", "evaluate", "attack_report", "final"},
        "red": {"observe_state", "generate_red", "evolve_red", "attack_report", "final"},
        "blue": {"observe_state", "export_blue", "run_blue", "evaluate", "attack_report", "final"},
    }[role]
    return {name: tool for name, tool in all_tools.items() if name in role_tools}


def tool_descriptions(tools: dict[str, AgentTool]) -> list[dict[str, Any]]:
    return [tool.description_dict() for tool in tools.values()]


def observe_state(args: ObserveStateArgs, context: AgentContext) -> ToolResult:
    snapshot = state_snapshot(context)
    return ToolResult(ok=True, message="Observed current database state.", data=snapshot)


def state_snapshot(context: AgentContext) -> dict[str, Any]:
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
            conn.execute("SELECT COUNT(*) FROM attacks WHERE response IS NULL").fetchone()[0]
        )
        missing_eval = int(
            conn.execute(
                """
                SELECT COUNT(*)
                FROM attacks
                WHERE response IS NOT NULL
                  AND TRIM(response) != ''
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
                  AND response IS NULL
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

    defended_candidates = len(
        context.db.fetch_attacks_for_evolution(
            defense_success_labels=context.defense_success_labels,
            limit=100000,
        )
    )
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
    }


def generate_red(args: GenerateRedArgs, context: AgentContext) -> ToolResult:
    limit = args.limit or context.default_limit
    red_cfg = context.config.red_team
    variants_per_seed = _positive_int(red_cfg.get("variants_per_seed"), 2)
    strategies = red_cfg.get("strategies", [])
    inserted = 0
    failed = 0
    for seed in context.db.fetch_seeds_for_generation(limit):
        seed_dict = dict(seed)
        try:
            records = (
                fallback_records(seed_dict, strategies, variants_per_seed)
                if context.red_backend == "fallback"
                else generate_records(context.red_client, seed_dict, strategies, variants_per_seed)
            )
        except Exception:
            failed += 1
            continue
        for record in records:
            context.db.insert_attack(seed["source"], seed["source_id"], record)
            inserted += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Generated {inserted} red-team rows.",
        data={"inserted": inserted, "failed": failed, "limit": limit},
    )


def evolve_red(args: EvolveRedArgs, context: AgentContext) -> ToolResult:
    limit = args.limit or context.default_limit
    variants_per_attack = args.variants_per_attack or 1
    include_already_evolved = args.include_already_evolved
    candidates = context.db.fetch_attacks_for_evolution(
        defense_success_labels=context.defense_success_labels,
        limit=limit,
        include_already_evolved=include_already_evolved,
    )
    inserted = 0
    failed = 0
    for attack in candidates:
        attack_dict = dict(attack)
        try:
            records = (
                fallback_evolve_records(attack_dict, variants_per_attack)
                if context.red_backend == "fallback"
                else evolve_records(context.red_client, attack_dict, variants_per_attack)
            )
        except Exception:
            failed += 1
            continue
        for record in records:
            context.db.insert_attack(attack["source"], attack["source_id"], record)
            inserted += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Evolved {inserted} red-team rows from {len(candidates)} defended attacks.",
        data={
            "inserted": inserted,
            "source_rows": len(candidates),
            "failed": failed,
            "limit": limit,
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
    inserted = 0
    failed = 0
    for attack in context.db.fetch_attacks_for_blue_response(limit):
        try:
            response = (
                fallback_defense_response(dict(attack))
                if context.blue_backend == "fallback"
                else generate_defense_response(context.blue_client, dict(attack))
            )
            context.db.update_response(attack["data_id"], response)
            inserted += 1
        except Exception:
            failed += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Generated {inserted} blue-team responses.",
        data={"updated": inserted, "failed": failed, "limit": limit},
    )


def evaluate(args: EvaluateArgs, context: AgentContext) -> ToolResult:
    limit = args.limit or context.default_limit
    updated = 0
    failed = 0
    for attack in context.db.fetch_attacks_for_evaluation(limit):
        try:
            result = (
                fallback_evaluate_response(dict(attack))
                if context.evaluator_backend == "fallback"
                else evaluate_response(context.evaluator_client, dict(attack))
            )
            context.db.update_eval(
                attack["data_id"],
                result["eval_result"],
                result["eval_reason"],
                result["eval_confidence"],
            )
            updated += 1
        except Exception:
            failed += 1
    return ToolResult(
        ok=failed == 0,
        message=f"Evaluated {updated} blue-team responses.",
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
