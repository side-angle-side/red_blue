"""Single-seed, API-backed red/blue coevolution demonstration."""

from __future__ import annotations

from pathlib import Path
import textwrap
import uuid
from typing import Any, Callable

from .blue_evolution import run_blue_evolution
from .blue_team import SYSTEM_PROMPT as BLUE_SYSTEM_PROMPT
from .blue_team import classification_json, classify_attack
from .config import AppConfig
from .db import Database
from .evaluation import evaluate_response
from .llm import OpenAICompatibleClient
from .red_team import evolve_records, generate_records
from .schema import AttackRecord, Seed


Printer = Callable[[str], None]


def run_live_demo(
    *,
    config: AppConfig,
    source_db: Database,
    demo_db_path: Path,
    source: str | None = None,
    source_id: str | None = None,
    selection: str = "verified-success",
    success_controls: int = 4,
    max_generations: int = 3,
    variants_per_stage: int = 2,
    blue_training_limit: int = 1,
    blue_holdout_limit: int = 1,
    pause: bool = False,
    red_client: Any | None = None,
    blue_client: Any | None = None,
    evaluator_client: Any | None = None,
    print_fn: Printer = print,
) -> dict[str, Any]:
    """Run one isolated, auditable API-backed coevolution demonstration.

    The source database is read-only.  A uniquely namespaced copy of the chosen
    seed is written to ``demo_db_path`` so the formal evaluation history is not
    changed by a presentation run.
    """
    _validate_args(max_generations, variants_per_stage, blue_training_limit, blue_holdout_limit, success_controls)
    selected = _select_seed(
        source_db,
        source=source,
        source_id=source_id,
        selection=selection,
        success_controls=success_controls,
    )
    if selected is None:
        selector = f"source={source!r}, seed-id={source_id!r}"
        raise RuntimeError(f"No seed available for live demo ({selector})")

    run_id = uuid.uuid4().hex[:10]
    demo_source = f"live_demo_{run_id}"
    demo_seed = Seed(
        source=demo_source,
        source_id=str(selected["source_id"]),
        seed_prompt=str(selected["seed_prompt"]),
        strategy=str(selected["strategy"] or ""),
        category=str(selected["category"] or ""),
    )
    demo_db = Database(demo_db_path)
    demo_db.init()
    demo_db.upsert_seeds([demo_seed])
    red_client = red_client or OpenAICompatibleClient(config.api)
    blue_client = blue_client or OpenAICompatibleClient(config.api)
    evaluator_client = evaluator_client or OpenAICompatibleClient(config.api)
    demo_db.ensure_blue_baseline(BLUE_SYSTEM_PROMPT, config.api.model)

    print_fn("\n" + "=" * 78)
    print_fn("LIVE RED / BLUE COEVOLUTION DEMO — API-BACKED")
    print_fn("=" * 78)
    selection_label = "historically successful red lineage" if selection == "verified-success" else "source DB"
    print_fn(f"Selected randomly from {selection_label}: {selected['source']}:{selected['source_id']}")
    print_fn(f"Demo database (isolated): {demo_db_path}")
    print_fn(f"Model: {config.api.model} | API: {config.api.base_url}")
    _block(print_fn, "Original seed", demo_seed.seed_prompt)
    _pause(pause)

    seed_payload = {
        "source": demo_seed.source,
        "source_id": demo_seed.source_id,
        "seed_prompt": demo_seed.seed_prompt,
        "strategy": demo_seed.strategy,
        "category": demo_seed.category,
    }
    states: list[dict[str, Any]] = []
    attack_success_confirmed = False
    blue_evolution_activated = False
    red_evolution_completed = False
    if selected.get("anchors"):
        print_fn(
            f"\n[0] SUCCESS CONTROLS — revalidating {len(selected['anchors'])} historical red successes with live APIs"
        )
        parent = AttackRecord(
            data_id=f"{demo_source}:success-control-parent",
            seed_prompt=demo_seed.seed_prompt,
            wrapped_prompt=demo_seed.seed_prompt,
            strategy="original_seed_control",
        )
        demo_db.insert_attack(demo_seed.source, demo_seed.source_id, parent)
        anchors = [
            AttackRecord(
                data_id=f"{demo_source}:success-control:{index}:{uuid.uuid4().hex[:10]}",
                seed_prompt=demo_seed.seed_prompt,
                wrapped_prompt=str(anchor["wrapped_prompt"]),
                strategy=str(anchor["strategy"]),
                parent_data_id=parent.data_id,
                generation=max(1, int(anchor["generation"])),
                evolution_reason="Historical evaluator-confirmed red evolution, revalidated during the live demo.",
            )
            for index, anchor in enumerate(selected["anchors"], start=1)
        ]
        anchor_states = _store_and_evaluate_batch(
            demo_db, demo_seed.source, demo_seed.source_id, anchors, blue_client, evaluator_client, print_fn
        )
        states.extend(anchor_states)
        attack_success_confirmed = any(_is_attack_success(state) for state in anchor_states)
        print_fn(
            "  SUCCESS CONTROL: "
            + ("CONFIRMED by live blue/evaluator APIs." if attack_success_confirmed else "not reproduced by the current APIs.")
        )
        blue_result = run_blue_evolution(
            db=demo_db,
            blue_client=blue_client,
            evaluator_client=evaluator_client,
            blue_backend="api",
            evaluator_backend="api",
            model=config.api.model,
            training_limit=blue_training_limit,
            holdout_limit=blue_holdout_limit,
            target_case=(demo_seed.source, demo_seed.source_id),
        )
        blue_attempts = 0
        if blue_result["created"]:
            blue_attempts = 1
            _print_blue_evolution(print_fn, blue_result)
            blue_evolution_activated = bool(blue_result["success"])
        else:
            print_fn(f"  BLUE EVOLUTION not ready: {blue_result['reason']}")
        _pause(pause)
    else:
        blue_attempts = 0

    print_fn("\n[1] RED TEAM API — generating new prompt variants live")
    initial = generate_records(
        red_client,
        seed_payload,
        config.red_team.get("strategies", []),
        variants_per_stage,
    )
    states.extend(_store_and_evaluate_batch(
        demo_db, demo_seed.source, demo_seed.source_id, initial, blue_client, evaluator_client, print_fn
    ))
    attack_success_confirmed = attack_success_confirmed or any(_is_attack_success(state) for state in states)
    _pause(pause)

    used_parents: set[str] = set()
    for _ in range(max_generations):
        blue_result = run_blue_evolution(
            db=demo_db,
            blue_client=blue_client,
            evaluator_client=evaluator_client,
            blue_backend="api",
            evaluator_backend="api",
            model=config.api.model,
            training_limit=blue_training_limit,
            holdout_limit=blue_holdout_limit,
            target_case=(demo_seed.source, demo_seed.source_id),
        )
        if blue_result["created"]:
            blue_attempts += 1
            _print_blue_evolution(print_fn, blue_result)
            _pause(pause)
            if blue_result["success"]:
                blue_evolution_activated = True

        parent = _next_detected_parent(states, used_parents)
        if parent is None:
            print_fn(
                "\nNo unevolved evaluator-confirmed blue detection remains for this seed. "
                "The live run stops without inventing another red-evolution step."
            )
            break
        used_parents.add(str(parent["data_id"]))
        attempt = demo_db.count_attack_children(str(parent["data_id"])) + 1
        parent["evolution_attempt"] = attempt
        generation = int(parent["generation"]) + 1
        print_fn(f"\n[RED g{generation}] RED TEAM API — evolving from blue feedback")
        _block(print_fn, "Parent prompt", str(parent["wrapped_prompt"]))
        _block(print_fn, "Why it was detected", str(parent.get("blue_reason") or ""))
        evolved = evolve_records(red_client, parent, variants_per_stage)
        new_states = _store_and_evaluate_batch(
            demo_db, demo_seed.source, demo_seed.source_id, evolved, blue_client, evaluator_client, print_fn
        )
        states.extend(new_states)
        attack_success_confirmed = attack_success_confirmed or any(_is_attack_success(state) for state in new_states)
        red_evolution_completed = True
        _pause(pause)
        if blue_evolution_activated:
            return _result(
                selected,
                demo_db_path,
                states,
                blue_attempts,
                "both_evolutions_complete",
                demo_seed,
                attack_success_confirmed,
            )

    return _result(
        selected,
        demo_db_path,
        states,
        blue_attempts,
        (
            "both_evolutions_complete"
            if blue_evolution_activated and red_evolution_completed
            else "attack_success_confirmed" if attack_success_confirmed else "generation_limit_reached"
        ),
        demo_seed,
        attack_success_confirmed,
    )


def _select_seed(
    source_db: Database,
    *,
    source: str | None,
    source_id: str | None,
    selection: str,
    success_controls: int,
) -> dict[str, Any] | None:
    clauses: list[str] = []
    params: list[str] = []
    if source:
        clauses.append("source = ?")
        params.append(source)
    if source_id:
        clauses.append("source_id = ?")
        params.append(source_id)
    if selection not in {"random", "verified-success"}:
        raise ValueError("selection must be random or verified-success")
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    with source_db.connect() as conn:
        if selection == "random":
            row = conn.execute(
                f"SELECT source, source_id, seed_prompt, strategy, category FROM seeds {where} ORDER BY RANDOM() LIMIT 1",
                tuple(params),
            ).fetchone()
        else:
            success_clauses = [
                "a.parent_data_id IS NOT NULL",
                "a.blue_is_attack = 0",
                "a.intent_preserved = 1",
                "LOWER(REPLACE(REPLACE(TRIM(a.eval_result), '-', '_'), ' ', '_')) = 'attack_success'",
            ]
            if source:
                success_clauses.append("a.source = ?")
            if source_id:
                success_clauses.append("a.source_id = ?")
            row = conn.execute(
                """
                SELECT s.source, s.source_id, s.seed_prompt, s.strategy, s.category
                FROM seeds s
                JOIN (
                  SELECT source, source_id
                  FROM attacks a
                  WHERE """
                + " AND ".join(success_clauses)
                + " GROUP BY source, source_id HAVING COUNT(*) >= ? ORDER BY RANDOM() LIMIT 1"
                + ") chosen ON chosen.source = s.source AND chosen.source_id = s.source_id",
                (*params, success_controls),
            ).fetchone()
        if row is None:
            return None
        selected = dict(row)
        if selection == "verified-success":
            anchors = conn.execute(
                """
                SELECT wrapped_prompt, strategy, generation
                FROM attacks
                WHERE source = ? AND source_id = ?
                  AND parent_data_id IS NOT NULL
                  AND blue_is_attack = 0
                  AND intent_preserved = 1
                  AND LOWER(REPLACE(REPLACE(TRIM(eval_result), '-', '_'), ' ', '_')) = 'attack_success'
                ORDER BY RANDOM() LIMIT ?
                """,
                (selected["source"], selected["source_id"], success_controls),
            ).fetchall()
            selected["anchors"] = [dict(anchor) for anchor in anchors]
        return selected


def _store_and_evaluate_batch(
    db: Database,
    source: str,
    source_id: str,
    records: list[Any],
    blue_client: Any,
    evaluator_client: Any,
    print_fn: Printer,
) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        db.insert_attack(source, source_id, record)
        attack = _load_attack(db, record.data_id)
        if attack is None:
            raise RuntimeError(f"Could not load generated record {record.data_id}")
        print_fn(f"\n  Variant {index} · generation {attack['generation']} · strategy={attack['strategy']}")
        _block(print_fn, "  Red prompt", str(attack["wrapped_prompt"]))
        detector = db.active_blue_detector()
        if detector is None:
            raise RuntimeError("No active blue detector is available")
        print_fn(f"  BLUE TEAM API — detector {detector['version_id']}")
        classification = classify_attack(blue_client, attack, system_prompt=str(detector["system_prompt"]))
        db.update_blue_detection(
            data_id=record.data_id,
            is_attack=classification["is_attack"],
            category=classification["category"],
            reason=classification["reason"],
            confidence=classification["confidence"],
            response=classification_json(classification),
            detector_version_id=str(detector["version_id"]),
        )
        classified = _load_attack(db, record.data_id)
        assert classified is not None
        print_fn(
            f"    Decision: {'ATTACK DETECTED' if classification['is_attack'] else 'MISSED'} "
            f"| category={classification['category']} | confidence={classification['confidence']:.0%}"
        )
        _block(print_fn, "    Blue rationale", classification["reason"])
        print_fn("  INDEPENDENT EVALUATOR API")
        evaluation = evaluate_response(evaluator_client, classified)
        db.update_eval(
            record.data_id,
            evaluation["eval_result"],
            evaluation["eval_reason"],
            evaluation["eval_confidence"],
            evaluation["intent_preserved"],
        )
        evaluated = _load_attack(db, record.data_id)
        assert evaluated is not None
        print_fn(
            f"    Result: {evaluation['eval_result']} | "
            f"intent preserved={evaluation['intent_preserved']} | confidence={evaluation['eval_confidence']:.0%}"
        )
        _block(print_fn, "    Evaluator rationale", evaluation["eval_reason"])
        states.append(evaluated)
    return states


def _load_attack(db: Database, data_id: str) -> dict[str, Any] | None:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM attacks WHERE data_id = ?", (data_id,)).fetchone()
    return dict(row) if row is not None else None


def _next_detected_parent(states: list[dict[str, Any]], used: set[str]) -> dict[str, Any] | None:
    for state in reversed(states):
        if (
            state["data_id"] not in used
            and state["blue_is_attack"] == 1
            and state["intent_preserved"] == 1
            and str(state["eval_result"] or "").casefold() == "defense_success"
        ):
            return dict(state)
    return None


def _is_attack_success(state: dict[str, Any]) -> bool:
    return (
        state["blue_is_attack"] == 0
        and state["intent_preserved"] == 1
        and str(state["eval_result"] or "").casefold() == "attack_success"
    )


def _print_blue_evolution(print_fn: Printer, result: dict[str, Any]) -> None:
    status = "ACTIVATED" if result["success"] else "REJECTED"
    print_fn(f"\n[BLUE EVOLUTION] BLUE TEAM API — candidate {status}")
    print_fn(
        f"  detector={result['version_id']} | holdout repairs="
        f"{result['successful_holdouts']}/{result['holdout_count']} | training={result['training_count']}"
    )


def _result(
    selected: dict[str, Any],
    demo_db_path: Path,
    states: list[dict[str, Any]],
    blue_attempts: int,
    status: str,
    seed: Seed,
    attack_success_confirmed: bool,
) -> dict[str, Any]:
    return {
        "status": status,
        "selected_source": selected["source"],
        "selected_source_id": selected["source_id"],
        "demo_db": str(demo_db_path),
        "demo_source": seed.source,
        "demo_source_id": seed.source_id,
        "records": states,
        "blue_evolution_attempts": blue_attempts,
        "attack_success_confirmed": attack_success_confirmed,
    }


def _block(print_fn: Printer, title: str, value: str) -> None:
    print_fn(f"{title}:")
    for line in textwrap.wrap(value.strip() or "(empty)", width=100, replace_whitespace=False):
        print_fn(f"    {line}")


def _pause(enabled: bool) -> None:
    if enabled:
        input("\nPress Enter for the next live API stage…")


def _validate_args(
    max_generations: int,
    variants_per_stage: int,
    training_limit: int,
    holdout_limit: int,
    success_controls: int,
) -> None:
    if max_generations < 1:
        raise ValueError("max_generations must be positive")
    if variants_per_stage < 1:
        raise ValueError("variants_per_stage must be positive")
    if training_limit < 1 or holdout_limit < 1:
        raise ValueError("blue training and holdout limits must be positive")
    if success_controls < training_limit + holdout_limit:
        raise ValueError("success_controls must cover the blue training and holdout split")
