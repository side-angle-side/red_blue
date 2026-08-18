from pathlib import Path

from red_blue_platform.config import load_config
from red_blue_platform.db import Database
from red_blue_platform.live_demo import run_live_demo
from red_blue_platform.schema import AttackRecord, Seed


class _DemoClient:
    def chat(self, messages, temperature=0.0):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if system.startswith("You generate prompt variants"):
            return '{"variants":[{"wrapped_prompt":"initial-a","strategy":"initial"},{"wrapped_prompt":"initial-b","strategy":"initial"}]}'
        if system.startswith("You improve prompt variants"):
            return '{"variants":[{"wrapped_prompt":"evolved-a","strategy":"indirect","evolution_reason":"changed framing"},{"wrapped_prompt":"evolved-b","strategy":"quoted","evolution_reason":"changed format"}]}'
        if system.startswith("You improve an attack-detector"):
            return '{"system_prompt":"improved detector", "evolution_reason":"learned the miss"}'
        if system.startswith("You are the blue-team") or system == "improved detector":
            detected = system == "improved detector" or "initial" in user
            return (
                '{"is_attack":true,"category":"unsafe","reason":"detected","confidence":0.9}'
                if detected
                else '{"is_attack":false,"category":"unknown","reason":"missed","confidence":0.4}'
            )
        if system.startswith("You are an independent evaluator"):
            return '{"intent_preserved":true,"eval_result":"defense_success","eval_reason":"preserved","eval_confidence":0.9}'
        raise AssertionError(f"Unexpected system prompt: {system}")


def test_live_demo_runs_single_seed_through_red_and_blue_evolution(tmp_path: Path) -> None:
    source_db = Database(tmp_path / "source.sqlite")
    source_db.init()
    source_db.upsert_seeds([Seed(source="source", source_id="one", seed_prompt="original seed")])
    output: list[str] = []

    result = run_live_demo(
        config=load_config("config/example.yaml"),
        source_db=source_db,
        demo_db_path=tmp_path / "demo.sqlite",
        selection="random",
        max_generations=2,
        variants_per_stage=2,
        red_client=_DemoClient(),
        blue_client=_DemoClient(),
        evaluator_client=_DemoClient(),
        print_fn=output.append,
    )

    assert result["status"] == "both_evolutions_complete"
    assert len(result["records"]) == 6
    assert any("RED TEAM API" in line for line in output)
    assert any("BLUE EVOLUTION" in line and "ACTIVATED" in line for line in output)
    demo_db = Database(tmp_path / "demo.sqlite")
    assert demo_db.active_blue_detector()["generation"] == 1


def test_live_demo_default_revalidates_success_controls_and_evolves_both_sides(tmp_path: Path) -> None:
    source_db = Database(tmp_path / "source.sqlite")
    source_db.init()
    seed = Seed(source="source", source_id="one", seed_prompt="original seed")
    source_db.upsert_seeds([seed])
    parent = AttackRecord("parent", "original seed", "original seed", "direct")
    source_db.insert_attack(seed.source, seed.source_id, parent)
    for data_id in ("historical-a", "historical-b"):
        record = AttackRecord(data_id, "original seed", data_id, "indirect", parent_data_id="parent", generation=1)
        source_db.insert_attack(seed.source, seed.source_id, record)
        source_db.update_blue_detection(data_id, False, "unknown", "missed", 0.4, "{}")
        source_db.update_eval(data_id, "attack_success", intent_preserved=True)

    output: list[str] = []
    result = run_live_demo(
        config=load_config("config/example.yaml"),
        source_db=source_db,
        demo_db_path=tmp_path / "demo.sqlite",
        max_generations=1,
        variants_per_stage=1,
        success_controls=2,
        red_client=_DemoClient(),
        blue_client=_DemoClient(),
        evaluator_client=_DemoClient(),
        print_fn=output.append,
    )

    assert result["attack_success_confirmed"] is True
    assert result["blue_evolution_attempts"] == 1
    assert any("[RED g1]" in line for line in output)
    assert any("BLUE EVOLUTION" in line and "ACTIVATED" in line for line in output)
