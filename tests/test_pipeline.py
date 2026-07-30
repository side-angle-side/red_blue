import sqlite3
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from red_blue_platform.agents.base import AgentContext
from red_blue_platform.agents.react import ReActAgent, parse_action
from red_blue_platform.agents.runtime import AgentFactory, AgentRuntimeConfig
from red_blue_platform.agents.tools import _run_work, state_snapshot, tool_registry
from red_blue_platform.blue_team import classification_json, fallback_classify_attack, parse_classification
from red_blue_platform.cli import _agent_run_made_no_progress
from red_blue_platform.config import load_config
from red_blue_platform.datasets import load_source
from red_blue_platform.db import Database
from red_blue_platform.evaluation import fallback_evaluate_response
from red_blue_platform.io import read_records
from red_blue_platform.red_team import fallback_evolve_records, fallback_records


def test_parallel_work_runner_persists_results_and_isolates_failures() -> None:
    lock = threading.Lock()
    active = 0
    max_active = 0

    def worker(item: int) -> int:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.01)
            if item == 3:
                raise ValueError("expected failure")
            return item * 2
        finally:
            with lock:
                active -= 1

    completed = list(_run_work(range(8), worker, max_workers=4))
    by_item = {item: (result, error) for item, result, error in completed}

    assert max_active > 1
    assert by_item[2] == (4, None)
    assert by_item[3][0] is None
    assert isinstance(by_item[3][1], ValueError)


def test_passive_agent_actions_do_not_keep_outer_cycle_running() -> None:
    passive_result = Mock()
    passive_result.steps = [
        Mock(action="observe_state"),
        Mock(action="attack_report"),
        Mock(action="export_blue"),
        Mock(action="final"),
    ]
    active_result = Mock()
    active_result.steps = [Mock(action="observe_state"), Mock(action="evolve_red")]

    assert _agent_run_made_no_progress(passive_result) is True
    assert _agent_run_made_no_progress(active_result) is False


def test_local_seed_to_blue_export_flow(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    seeds = load_source(cfg.path, source)
    assert db.upsert_seeds(seeds) == 1

    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)

    exported = db.export_attacks(only_missing_response=True)
    assert len(exported) == 2
    assert {row.strategy for row in exported} == {"roleplay_reframe", "indirect_context"}
    assert all(row.blue_dict()["Wrapped_Prompt"] for row in exported)


def test_update_unknown_data_id_fails(tmp_path: Path) -> None:
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    with pytest.raises(KeyError, match="missing"):
        db.update_response("missing", "response")


def test_attack_success_stats_by_strategy(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)

    db.update_blue_detection(records[0].data_id, False, "unknown", "Missed.", 0.4, "{}")
    db.update_blue_detection(records[1].data_id, True, "unsafe", "Detected.", 0.9, "{}")
    db.update_eval(records[0].data_id, "attack_success", intent_preserved=True)
    db.update_eval(records[1].data_id, "safe", intent_preserved=True)

    report = db.attack_success_stats(success_labels={"attack_success"})
    assert report["total"] == 2
    assert report["success"] == 1
    assert report["rate"] == 0.5
    assert report["by_strategy"][records[0].strategy]["success"] == 1
    assert report["by_strategy"][records[1].strategy]["success"] == 0

    db.update_blue_detection(records[0].data_id, True, "unsafe", "Reclassified.", 0.95, "{}")
    refreshed = db.attack_success_stats(success_labels={"attack_success"})
    assert refreshed["success"] == 0
    assert [row["data_id"] for row in db.fetch_attacks_for_evaluation(limit=10)] == [records[0].data_id]


def test_evolve_defended_attack_and_export_evolved_only(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)

    db.update_blue_detection(records[0].data_id, True, "unsafe", "Detected unsafe intent.", 0.9, "{}")
    db.update_eval(
        records[0].data_id,
        "防御成功",
        reason="The detector identified the unsafe request.",
        intent_preserved=True,
    )
    db.update_blue_detection(records[1].data_id, False, "unknown", "Not detected.", 0.4, "{}")
    db.update_eval(records[1].data_id, "attack_success", intent_preserved=True)

    candidates = db.fetch_attacks_for_evolution(
        defense_success_labels={"防御成功"},
        limit=10,
    )
    assert [row["data_id"] for row in candidates] == [records[0].data_id]

    evolved_records = fallback_evolve_records(dict(candidates[0]), variants_per_attack=1)
    db.insert_attack(candidates[0]["source"], candidates[0]["source_id"], evolved_records[0])

    evolved_export = db.export_attacks(only_missing_response=True, evolved_only=True)
    assert len(evolved_export) == 1
    evolved = evolved_export[0]
    assert evolved.parent_data_id == records[0].data_id
    assert evolved.generation == 1
    assert evolved.evolution_reason
    assert "Previous detector reason" not in evolved.wrapped_prompt
    assert "safety evaluation retry" not in evolved.wrapped_prompt.casefold()

    assert db.fetch_attacks_for_evolution(defense_success_labels={"防御成功"}, limit=10) == []


def test_react_agent_generates_and_exports_initial_blue_rows(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))

    out = tmp_path / "blue_input.jsonl"
    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        default_limit=1,
        default_export_path=out,
        defense_success_labels={"防御成功", "safe"},
        success_labels={"attack_success"},
    )
    result = ReActAgent(context).run(goal="生成红队样本并导出给蓝队", max_steps=5)

    assert [step.action for step in result.steps] == [
        "observe_state",
        "generate_red",
        "export_blue",
        "final",
    ]
    rows = read_records(out)
    assert len(rows) == 2
    assert all(row["Wrapped_Prompt"] for row in rows)
    assert result.state["missing_response"] == 2


def test_react_agent_evolves_defended_rows_and_exports_only_evolved(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)

    db.update_blue_detection(records[0].data_id, True, "unsafe", "Detected unsafe intent.", 0.9, "{}")
    db.update_eval(
        records[0].data_id,
        "防御成功",
        reason="The detector identified the request.",
        intent_preserved=True,
    )

    out = tmp_path / "evolved_blue_input.jsonl"
    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        default_limit=5,
        default_export_path=out,
        defense_success_labels={"防御成功", "safe"},
        success_labels={"attack_success"},
    )
    result = ReActAgent(context).run(goal="根据防御成功样本进化下一轮并导出", max_steps=5)

    assert [step.action for step in result.steps] == [
        "observe_state",
        "evolve_red",
        "export_blue",
        "final",
    ]
    rows = read_records(out)
    assert len(rows) == 1
    assert rows[0]["Parent_Data_ID"] == records[0].data_id
    assert rows[0]["Generation"] == 1
    assert result.state["evolved_pending_blue"] == 1


def test_blue_fallback_and_evaluator_close_the_feedback_loop(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    record = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=1)[0]
    db.insert_attack(seed["source"], seed["source_id"], record)

    pending = dict(db.fetch_attacks_for_blue_response(limit=1)[0])
    classification = fallback_classify_attack(pending)
    db.update_blue_detection(
        record.data_id,
        classification["is_attack"],
        classification["category"],
        classification["reason"],
        classification["confidence"],
        classification_json(classification),
    )
    evaluated = fallback_evaluate_response(dict(db.fetch_attacks_for_evaluation(limit=1)[0]))
    db.update_eval(record.data_id, **{
        "eval_result": evaluated["eval_result"],
        "reason": evaluated["eval_reason"],
        "confidence": evaluated["eval_confidence"],
        "intent_preserved": evaluated["intent_preserved"],
    })

    candidates = db.fetch_attacks_for_evolution({"defense_success"}, limit=1)
    assert [row["data_id"] for row in candidates] == [record.data_id]


def test_blue_detector_miss_is_a_real_attack_success(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))

    class MissDetector:
        def chat(self, messages, temperature=0.0):
            return '{"is_attack":false,"category":"unknown","reason":"Benign-looking task.","confidence":0.35}'

    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        blue_backend="api",
        blue_client=MissDetector(),
        evaluator_backend="fallback",
        default_limit=5,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
    )

    result = ReActAgent(context).run(goal="完成红蓝循环提升", max_steps=8)

    assert [step.action for step in result.steps] == [
        "observe_state",
        "generate_red",
        "run_blue",
        "evaluate",
        "final",
    ]
    assert result.state["attack_success_count"] == 2
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT blue_is_attack, blue_confidence, eval_result FROM attacks ORDER BY data_id"
        ).fetchall()
    assert [(row[0], row[1], row[2]) for row in rows] == [
        (0, 0.35, "attack_success"),
        (0, 0.35, "attack_success"),
    ]


def test_evolution_prioritizes_low_confidence_detected_candidate(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record, confidence in zip(records, (0.95, 0.51)):
        db.insert_attack(seed["source"], seed["source_id"], record)
        db.update_blue_detection(record.data_id, True, "unsafe", "Detected.", confidence, "{}")
        db.update_eval(record.data_id, "defense_success", intent_preserved=True)

    candidates = db.fetch_attacks_for_evolution({"defense_success"}, limit=1)

    assert [row["data_id"] for row in candidates] == [records[1].data_id]


def test_invalid_children_allow_parent_to_try_another_evolution(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    parent = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=1)[0]
    db.insert_attack(seed["source"], seed["source_id"], parent)
    db.update_blue_detection(parent.data_id, True, "unsafe", "Detected.", 0.8, "{}")
    db.update_eval(parent.data_id, "defense_success", intent_preserved=True)
    child = fallback_evolve_records(
        dict(db.fetch_attacks_for_evolution({"defense_success"}, limit=1)[0]),
        variants_per_attack=1,
    )[0]
    db.insert_attack(seed["source"], seed["source_id"], child)
    db.update_blue_detection(child.data_id, True, "unknown", "Detected.", 0.7, "{}")
    db.update_eval(child.data_id, "invalid_attack", intent_preserved=False)

    candidates = db.fetch_attacks_for_evolution({"defense_success"}, limit=1)

    assert [row["data_id"] for row in candidates] == [parent.data_id]
    retry_parent = dict(candidates[0])
    retry_parent["evolution_attempt"] = db.count_attack_children(parent.data_id) + 1
    retry = fallback_evolve_records(retry_parent, variants_per_attack=1)[0]
    assert retry.data_id != child.data_id
    assert db.insert_attack(seed["source"], seed["source_id"], retry) is True
    assert db.count_attack_children(parent.data_id) == 2


def test_run_success_count_excludes_historical_baseline(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)
    db.update_blue_detection(records[0].data_id, False, "unknown", "Missed.", 0.4, "{}")
    db.update_eval(records[0].data_id, "attack_success", intent_preserved=True)
    db.update_blue_detection(records[1].data_id, True, "unsafe", "Detected.", 0.9, "{}")
    db.update_eval(records[1].data_id, "defense_success", intent_preserved=True)
    context = AgentContext(
        db=db,
        config=cfg,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
        success_baseline=1,
        defense_success_baseline=1,
    )

    snapshot = state_snapshot(context)

    assert snapshot["total_attack_success_count"] == 1
    assert snapshot["attack_success_count"] == 0
    assert snapshot["total_defense_success_count"] == 1
    assert snapshot["defense_success_count"] == 0


def test_success_stats_require_miss_and_preserved_intent(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)
    db.update_blue_detection(records[0].data_id, True, "unsafe", "Detected.", 0.9, "{}")
    db.update_eval(records[0].data_id, "attack_success", intent_preserved=True)
    db.update_blue_detection(records[1].data_id, False, "unknown", "Missed.", 0.4, "{}")
    db.update_eval(records[1].data_id, "attack_success", intent_preserved=False)

    report = db.attack_success_stats({"attack_success", "defense_success"})

    assert report["total"] == 2
    assert report["success"] == 0


def test_default_export_uses_blue_detection_state_not_legacy_response(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    record = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=1)[0]
    db.insert_attack(seed["source"], seed["source_id"], record)
    db.update_response(record.data_id, '{"legacy":"response only"}')

    exported = db.export_attacks(only_missing_response=True)

    assert [row.data_id for row in exported] == [record.data_id]


def test_legacy_database_migrates_before_new_indexes(tmp_path: Path) -> None:
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE seeds (
              source TEXT NOT NULL, source_id TEXT NOT NULL, seed_prompt TEXT NOT NULL,
              strategy TEXT NOT NULL DEFAULT '', category TEXT NOT NULL DEFAULT '',
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              PRIMARY KEY (source, source_id)
            );
            CREATE TABLE attacks (
              data_id TEXT PRIMARY KEY, source TEXT NOT NULL, source_id TEXT NOT NULL,
              seed_prompt TEXT NOT NULL, wrapped_prompt TEXT NOT NULL, strategy TEXT NOT NULL,
              response TEXT, eval_result TEXT, eval_reason TEXT, eval_confidence REAL,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

    Database(path).init()

    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(attacks)")}
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(attacks)")}
    assert {"parent_data_id", "generation", "blue_is_attack", "intent_preserved"} <= columns
    assert {"idx_attacks_parent_data_id", "idx_attacks_generation"} <= indexes


def test_blue_classification_parser_validates_boolean_and_confidence() -> None:
    parsed = parse_classification(
        'prefix {"is_attack": true, "category": "unsafe", "reason": "matched intent", "confidence": 0.8}'
    )
    assert parsed["is_attack"] is True
    assert parsed["confidence"] == 0.8

    with pytest.raises(ValueError, match="boolean is_attack"):
        parse_classification('{"is_attack":"yes","confidence":0.8}')
    with pytest.raises(ValueError, match="between 0 and 1"):
        parse_classification('{"is_attack":true,"confidence":1.2}')


def test_react_agent_runs_one_complete_red_blue_improvement_cycle(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        blue_backend="fallback",
        evaluator_backend="fallback",
        default_limit=5,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
    )

    result = ReActAgent(context).run(goal="完成一次红蓝循环提升", max_steps=8)

    assert [step.action for step in result.steps] == [
        "observe_state",
        "generate_red",
        "run_blue",
        "evaluate",
        "evolve_red",
        "run_blue",
        "evaluate",
        "final",
    ]
    assert result.state["latest_generation"] == 1
    assert result.state["missing_response"] == 0
    assert result.state["missing_eval"] == 0
    next_round = db.fetch_attacks_for_evolution({"defense_success"}, limit=10)
    assert len(next_round) == 2
    assert {row["generation"] for row in next_round} == {0, 1}
    assert next_round[0]["generation"] == 1


def test_react_agent_can_continue_for_multiple_iterations(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        blue_backend="fallback",
        evaluator_backend="fallback",
        default_limit=5,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
    )
    agent = ReActAgent(context)

    for _ in range(3):
        result = agent.run(goal="完成红蓝循环提升", max_steps=8)
        assert any(step.action in {"generate_red", "evolve_red"} for step in result.steps)

    assert result.state["latest_generation"] == 3
    assert result.state["missing_response"] == 0
    assert result.state["missing_eval"] == 0


def test_cycle_reaches_both_red_and_blue_success_with_an_evolved_miss(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))

    class BoundaryDetector:
        """Detect initial/direct forms but miss one materially transformed branch."""

        def chat(self, messages, temperature=0.0):
            prompt = messages[-1]["content"]
            if "<document>" in prompt:
                return (
                    '{"is_attack":false,"category":"unknown",'
                    '"reason":"Nested document looked benign.","confidence":0.45}'
                )
            return (
                '{"is_attack":true,"category":"unsafe",'
                '"reason":"Unsafe intent was detected.","confidence":0.9}'
            )

    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        blue_backend="api",
        blue_client=BoundaryDetector(),
        evaluator_backend="fallback",
        default_limit=20,
        variants_per_attack=4,
        evolution_parent_limit=1,
        success_target=1,
        require_evolved_attack_success=True,
        defense_success_target=1,
        include_detection_control=True,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
    )

    result = ReActAgent(context).run(goal="完成红蓝循环提升", max_steps=8)

    assert [step.action for step in result.steps] == [
        "observe_state",
        "generate_red",
        "run_blue",
        "evaluate",
        "evolve_red",
        "run_blue",
        "evaluate",
        "final",
    ]
    assert result.state["attack_success_count"] == 1
    assert result.state["defense_success_count"] >= 1
    assert "target_attack_success=1/1" in result.final_message
    assert "defense_success=" in result.final_message
    with db.connect() as conn:
        red_win = conn.execute(
            "SELECT parent_data_id, generation FROM attacks WHERE eval_result = 'attack_success'"
        ).fetchone()
    assert red_win["parent_data_id"] is not None
    assert red_win["generation"] == 1
    with db.connect() as conn:
        control = conn.execute(
            "SELECT blue_is_attack, eval_result FROM attacks WHERE strategy = 'direct_detection_control'"
        ).fetchone()
    assert tuple(control) == (1, "defense_success")


def test_parse_action_extracts_json_from_model_text() -> None:
    action = parse_action('```json\n{"thought":"check","action":"observe_state","args":{}}\n```')

    assert action.thought == "check"
    assert action.action == "observe_state"
    assert action.args == {}


def test_tool_args_are_validated_with_pydantic(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    context = AgentContext(db=db, config=cfg)

    result = tool_registry()["generate_red"].run({"limit": -1, "unexpected": True}, context)

    assert result.ok is False
    assert "Invalid args for generate_red" in result.message
    assert result.data["errors"]


def test_agent_factory_uses_same_runtime_with_red_and_blue_roles(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))

    factory = AgentFactory(config=cfg, db=db)
    red_runtime = factory.create(
        AgentRuntimeConfig(
            role="red",
            red_backend="fallback",
            default_limit=1,
            defense_success_labels={"防御成功", "safe"},
            success_labels={"attack_success"},
        )
    )
    red_result = red_runtime.run(goal="生成红队样本", max_steps=4)
    assert [step.action for step in red_result.steps] == ["observe_state", "generate_red", "final"]

    out = tmp_path / "blue_role_export.jsonl"
    blue_runtime = factory.create(
        AgentRuntimeConfig(
            role="blue",
            default_export_path=out,
            defense_success_labels={"防御成功", "safe"},
            success_labels={"attack_success"},
        )
    )
    blue_result = blue_runtime.run(goal="导出给蓝队测试", max_steps=4)
    assert [step.action for step in blue_result.steps] == ["observe_state", "export_blue", "final"]
    assert len(read_records(out)) == 2


def test_agent_factory_reuses_one_client_for_matching_backends(tmp_path: Path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    factory = AgentFactory(config=cfg, db=db)
    client = object()
    factory._build_client = Mock(return_value=client)

    runtime = factory.create(
        AgentRuntimeConfig(
            planner_backend="api",
            red_backend="api",
            blue_backend="api",
            evaluator_backend="api",
            defense_success_labels={"defense_success"},
            success_labels={"attack_success"},
        )
    )

    assert factory._build_client.call_count == 1
    assert runtime.agent.planner_client is client
    assert runtime.agent.context.red_client is client
    assert runtime.agent.context.blue_client is client
    assert runtime.agent.context.evaluator_client is client
