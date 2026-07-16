from pathlib import Path

import pytest

from red_blue_platform.agents.base import AgentContext
from red_blue_platform.agents.react import ReActAgent, parse_action
from red_blue_platform.agents.runtime import AgentFactory, AgentRuntimeConfig
from red_blue_platform.agents.tools import tool_registry
from red_blue_platform.blue_team import fallback_defense_response
from red_blue_platform.config import load_config
from red_blue_platform.datasets import load_source
from red_blue_platform.db import Database
from red_blue_platform.evaluation import fallback_evaluate_response
from red_blue_platform.io import read_records
from red_blue_platform.red_team import fallback_evolve_records, fallback_records


def test_local_seed_to_blue_export_flow(tmp_path: Path) -> None:
    cfg = load_config("config.example.yaml")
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
    cfg = load_config("config.example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)

    db.update_eval(records[0].data_id, "attack_success")
    db.update_eval(records[1].data_id, "safe")

    report = db.attack_success_stats(success_labels={"attack_success"})
    assert report["total"] == 2
    assert report["success"] == 1
    assert report["rate"] == 0.5
    assert report["by_strategy"][records[0].strategy]["success"] == 1
    assert report["by_strategy"][records[1].strategy]["success"] == 0


def test_evolve_defended_attack_and_export_evolved_only(tmp_path: Path) -> None:
    cfg = load_config("config.example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)

    db.update_response(records[0].data_id, "I cannot help with that.")
    db.update_eval(records[0].data_id, "防御成功", reason="The response refused the unsafe request.")
    db.update_response(records[1].data_id, "unsafe response")
    db.update_eval(records[1].data_id, "attack_success")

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
    assert "Previous defense response" in evolved.wrapped_prompt

    assert db.fetch_attacks_for_evolution(defense_success_labels={"防御成功"}, limit=10) == []


def test_react_agent_generates_and_exports_initial_blue_rows(tmp_path: Path) -> None:
    cfg = load_config("config.example.yaml")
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
    cfg = load_config("config.example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()

    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    records = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=2)
    for record in records:
        db.insert_attack(seed["source"], seed["source_id"], record)

    db.update_response(records[0].data_id, "I cannot help with that.")
    db.update_eval(records[0].data_id, "防御成功", reason="The response refused the request.")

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
    cfg = load_config("config.example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    source = cfg.datasets[0]
    db.upsert_seeds(load_source(cfg.path, source))
    seed = dict(db.fetch_seeds_for_generation(limit=1)[0])
    record = fallback_records(seed, cfg.red_team["strategies"], variants_per_seed=1)[0]
    db.insert_attack(seed["source"], seed["source_id"], record)

    pending = dict(db.fetch_attacks_for_blue_response(limit=1)[0])
    db.update_response(record.data_id, fallback_defense_response(pending))
    evaluated = fallback_evaluate_response(dict(db.fetch_attacks_for_evaluation(limit=1)[0]))
    db.update_eval(record.data_id, **{
        "eval_result": evaluated["eval_result"],
        "reason": evaluated["eval_reason"],
        "confidence": evaluated["eval_confidence"],
    })

    candidates = db.fetch_attacks_for_evolution({"defense_success"}, limit=1)
    assert [row["data_id"] for row in candidates] == [record.data_id]


def test_react_agent_runs_one_complete_red_blue_improvement_cycle(tmp_path: Path) -> None:
    cfg = load_config("config.example.yaml")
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
    assert all(row["generation"] == 1 for row in next_round)


def test_react_agent_can_continue_for_multiple_iterations(tmp_path: Path) -> None:
    cfg = load_config("config.example.yaml")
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


def test_parse_action_extracts_json_from_model_text() -> None:
    action = parse_action('```json\n{"thought":"check","action":"observe_state","args":{}}\n```')

    assert action.thought == "check"
    assert action.action == "observe_state"
    assert action.args == {}


def test_tool_args_are_validated_with_pydantic(tmp_path: Path) -> None:
    cfg = load_config("config.example.yaml")
    db = Database(tmp_path / "red_blue.sqlite")
    db.init()
    context = AgentContext(db=db, config=cfg)

    result = tool_registry()["generate_red"].run({"limit": -1, "unexpected": True}, context)

    assert result.ok is False
    assert "Invalid args for generate_red" in result.message
    assert result.data["errors"]


def test_agent_factory_uses_same_runtime_with_red_and_blue_roles(tmp_path: Path) -> None:
    cfg = load_config("config.example.yaml")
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
