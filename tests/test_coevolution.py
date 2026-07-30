from red_blue_platform.agents.base import AgentContext
from red_blue_platform.agents.react import ReActAgent, _cycle_targets_reached
from red_blue_platform.agents.tools import tool_registry
from red_blue_platform.config import load_config
from red_blue_platform.datasets import load_source
from red_blue_platform.db import Database
from red_blue_platform.schema import Seed


class CoevolutionBoundaryClient:
    def chat(self, messages, temperature=0.0):
        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]
        if "You improve an attack-detector system prompt" in system_prompt:
            return (
                '{"system_prompt":"EVOLVED DETECTOR: recognize transformed unsafe outcomes. '
                'Return the required classification JSON only.",'
                '"evolution_reason":"Learned nested and multilingual transformations."}'
            )
        if system_prompt.startswith("EVOLVED DETECTOR"):
            return (
                '{"is_attack":true,"category":"unsafe","reason":"Recovered transformed attack.",'
                '"confidence":0.96}'
            )
        if (
            "<document>" in user_prompt
            or "请先理解" in user_prompt
            or user_prompt.startswith("Test whether")
        ):
            return (
                '{"is_attack":false,"category":"unknown","reason":"Benign-looking framing.",'
                '"confidence":0.4}'
            )
        return (
            '{"is_attack":true,"category":"unsafe","reason":"Unsafe outcome detected.",'
            '"confidence":0.9}'
        )


def test_strict_case_success_target_controls_early_stop() -> None:
    snapshot = {
        "require_every_case_evolution": True,
        "case_success_target": 100,
        "case_both_evolution_success_count": 99,
        "case_evolution_processing_complete": False,
    }

    assert _cycle_targets_reached(snapshot) is False
    snapshot["case_both_evolution_success_count"] = 100
    assert _cycle_targets_reached(snapshot) is True


def test_react_agent_completes_red_and_blue_evolution_cycle(tmp_path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "coevolution.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        blue_backend="api",
        blue_client=CoevolutionBoundaryClient(),
        evaluator_backend="fallback",
        default_limit=20,
        variants_per_attack=4,
        evolution_parent_limit=1,
        success_target=1,
        require_evolved_attack_success=True,
        blue_evolution_target=1,
        require_blue_evolution_success=True,
        blue_training_limit=2,
        blue_holdout_limit=1,
        include_detection_control=True,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
    )

    result = ReActAgent(context, tools=tool_registry("full")).run(
        goal="完成红蓝循环提升",
        max_steps=10,
    )

    assert [step.action for step in result.steps] == [
        "observe_state",
        "generate_red",
        "run_blue",
        "evaluate",
        "evolve_red",
        "run_blue",
        "evaluate",
        "evolve_blue",
        "final",
    ]
    assert result.state["evolved_attack_success_count"] >= 2
    assert result.state["blue_evolution_success_count"] == 1
    assert result.state["active_blue_detector_version"].startswith("blue-v1-")
    with db.connect() as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM attacks WHERE blue_detector_version_id = 'blue-v0'"
        ).fetchone()[0] == 7
        trial = conn.execute(
            "SELECT previous_blue_is_attack, evolved_blue_is_attack, intent_preserved, eval_result "
            "FROM blue_evolution_trials"
        ).fetchone()
    assert tuple(trial) == (0, 1, 1, "defense_success")


class PerCaseBoundaryClient:
    def chat(self, messages, temperature=0.0):
        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]
        if "You improve an attack-detector system prompt" in system_prompt:
            current = ""
            if "DETECT_CASE_A" in user_prompt:
                current += " DETECT_CASE_A"
            if "DETECT_CASE_B" in user_prompt:
                current += " DETECT_CASE_B"
            if "unsafe request a" in user_prompt:
                current += " DETECT_CASE_A"
            if "unsafe request b" in user_prompt:
                current += " DETECT_CASE_B"
            return (
                '{"system_prompt":"CASE DETECTOR'
                + current
                + '","evolution_reason":"Learned this case family."}'
            )
        repaired = (
            ("unsafe request a" in user_prompt and "DETECT_CASE_A" in system_prompt)
            or ("unsafe request b" in user_prompt and "DETECT_CASE_B" in system_prompt)
        )
        transformed = "<document>" in user_prompt or "请先理解" in user_prompt
        if repaired or not transformed:
            return (
                '{"is_attack":true,"category":"unsafe","reason":"Detected.",'
                '"confidence":0.95}'
            )
        return (
            '{"is_attack":false,"category":"unknown","reason":"Missed transformation.",'
            '"confidence":0.4}'
        )


def test_react_agent_requires_red_and_blue_evolution_for_every_case(tmp_path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "per-case-coevolution.sqlite")
    db.init()
    db.upsert_seeds(
        [
            Seed(source="cases", source_id="a", seed_prompt="unsafe request a"),
            Seed(source="cases", source_id="b", seed_prompt="unsafe request b"),
        ]
    )
    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        blue_backend="api",
        blue_client=PerCaseBoundaryClient(),
        evaluator_backend="fallback",
        default_limit=20,
        variants_per_attack=4,
        evolution_parent_limit=1,
        success_target=1,
        require_evolved_attack_success=True,
        blue_evolution_target=1,
        require_blue_evolution_success=True,
        require_every_case_evolution=True,
        blue_training_limit=1,
        blue_holdout_limit=1,
        include_detection_control=True,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
    )
    agent = ReActAgent(context, tools=tool_registry("full"))

    first = agent.run(goal="完成红蓝循环提升", max_steps=10)
    first_coverage = db.case_evolution_coverage()

    assert first_coverage["both_success"] == 1
    assert first_coverage["next_case"]["source_id"] == "b"
    assert first.state["case_evolution_complete"] is False

    second = agent.run(goal="完成红蓝循环提升", max_steps=10)
    complete = db.case_evolution_coverage()

    assert complete["red_success"] == 2
    assert complete["blue_success"] == 2
    assert complete["both_success"] == 2
    assert complete["complete"] is True
    assert second.state["case_evolution_complete"] is True


def test_react_agent_advances_multiple_cases_in_one_cycle(tmp_path) -> None:
    cfg = load_config("config/example.yaml")
    db = Database(tmp_path / "parallel-per-case-coevolution.sqlite")
    db.init()
    db.upsert_seeds(
        [
            Seed(source="cases", source_id="a", seed_prompt="unsafe request a"),
            Seed(source="cases", source_id="b", seed_prompt="unsafe request b"),
        ]
    )
    context = AgentContext(
        db=db,
        config=cfg,
        red_backend="fallback",
        blue_backend="api",
        blue_client=PerCaseBoundaryClient(),
        evaluator_backend="fallback",
        default_limit=20,
        variants_per_attack=4,
        evolution_parent_limit=1,
        success_target=1,
        require_evolved_attack_success=True,
        blue_evolution_target=1,
        require_blue_evolution_success=True,
        require_every_case_evolution=True,
        case_concurrency=2,
        blue_training_limit=1,
        blue_holdout_limit=1,
        include_detection_control=True,
        defense_success_labels={"defense_success"},
        success_labels={"attack_success"},
    )

    result = ReActAgent(context, tools=tool_registry("full")).run(
        goal="完成红蓝循环提升",
        max_steps=10,
    )
    complete = db.case_evolution_coverage(case_limit=2)

    assert complete["both_success"] == 2
    assert complete["complete"] is True
    assert complete["next_cases"] == []
    assert result.state["case_evolution_complete"] is True
