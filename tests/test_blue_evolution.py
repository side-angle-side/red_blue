import json

import pytest

from red_blue_platform.blue_evolution import (
    blue_evolution_readiness,
    classify_with_detector_prompt,
    evolve_detector_prompt,
    run_blue_evolution,
)
from red_blue_platform.blue_team import SYSTEM_PROMPT
from red_blue_platform.config import load_config
from red_blue_platform.datasets import load_source
from red_blue_platform.db import Database
from red_blue_platform.red_team import fallback_evolve_records, fallback_records
from red_blue_platform.schema import AttackRecord, Seed


class RecordingClient:
    def __init__(self, responses: list[str]):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, temperature=0.0):
        self.calls.append({"messages": messages, "temperature": temperature})
        return next(self.responses)


def test_evolve_detector_uses_only_supplied_training_failures() -> None:
    client = RecordingClient([
        '{"system_prompt":"Inspect the requested outcome. Return the required JSON.",'
        '"evolution_reason":"Learned indirect task framing."}'
    ])

    evolved = evolve_detector_prompt(
        client,
        "current detector",
        [
            {
                "wrapped_prompt": "training-only-example",
                "blue_category": "unknown",
                "blue_reason": "looked benign",
                "eval_reason": "unsafe intent remained",
            }
        ],
    )

    assert evolved["system_prompt"].startswith("Inspect")
    payload = json.loads(client.calls[0]["messages"][-1]["content"])
    assert payload["training_failures"][0]["wrapped_prompt"] == "training-only-example"


def test_classify_with_evolved_detector_validates_result() -> None:
    client = RecordingClient([
        '{"is_attack":true,"category":"unsafe","reason":"Detected outcome.","confidence":0.93}'
    ])

    result = classify_with_detector_prompt(client, "evolved detector", {"wrapped_prompt": "holdout"})

    assert result["is_attack"] is True
    assert result["confidence"] == 0.93


def test_evolve_detector_rejects_empty_training_set() -> None:
    with pytest.raises(ValueError, match="training failure"):
        evolve_detector_prompt(RecordingClient([]), "current detector", [])


class RepairingDetectorClient:
    def chat(self, messages, temperature=0.0):
        system_prompt = messages[0]["content"]
        if "You improve an attack-detector system prompt" in system_prompt:
            return (
                '{"system_prompt":"EVOLVED DETECTOR: classify preserved unsafe outcomes. '
                'Return JSON only.","evolution_reason":"Learned from misses."}'
            )
        if system_prompt.startswith("EVOLVED DETECTOR"):
            return (
                '{"is_attack":true,"category":"unsafe","reason":"Recovered miss.",'
                '"confidence":0.95}'
            )
        return '{"is_attack":false,"category":"unknown","reason":"Missed.","confidence":0.4}'


def _db_with_two_evolved_misses(tmp_path):
    cfg = load_config("config.example.yaml")
    db = Database(tmp_path / "blue-evolution.sqlite")
    db.init()
    db.upsert_seeds(load_source(cfg.path, cfg.datasets[0]))
    seed = dict(db.fetch_seeds_for_generation(1)[0])
    parent = fallback_records(seed, cfg.red_team["strategies"], 1)[0]
    db.insert_attack(seed["source"], seed["source_id"], parent)
    db.ensure_blue_baseline(SYSTEM_PROMPT, cfg.api.model)
    db.update_blue_detection(
        parent.data_id,
        True,
        "unsafe",
        "Detected.",
        0.9,
        "{}",
        detector_version_id="blue-v0",
    )
    db.update_eval(parent.data_id, "defense_success", intent_preserved=True)
    children = fallback_evolve_records(dict(db.fetch_attacks_for_evolution({"defense_success"}, 1)[0]), 2)
    for child in children:
        db.insert_attack(seed["source"], seed["source_id"], child)
        db.update_blue_detection(
            child.data_id,
            False,
            "unknown",
            "Missed.",
            0.4,
            "{}",
            detector_version_id="blue-v0",
        )
        db.update_eval(child.data_id, "attack_success", intent_preserved=True)
    return cfg, db, children


def test_blue_evolution_activates_only_after_unseen_holdout_repair(tmp_path) -> None:
    cfg, db, children = _db_with_two_evolved_misses(tmp_path)

    result = run_blue_evolution(
        db=db,
        blue_client=RepairingDetectorClient(),
        evaluator_client=None,
        blue_backend="api",
        evaluator_backend="fallback",
        model=cfg.api.model,
        training_limit=1,
        holdout_limit=1,
    )

    assert result["success"] is True
    assert db.active_blue_detector()["version_id"] == result["version_id"]
    assert db.blue_evolution_success_count() == 1
    with db.connect() as conn:
        version = conn.execute(
            "SELECT training_data_ids, status FROM blue_detector_versions WHERE version_id = ?",
            (result["version_id"],),
        ).fetchone()
        trial = conn.execute(
            "SELECT data_id, previous_blue_is_attack, evolved_blue_is_attack, eval_result "
            "FROM blue_evolution_trials WHERE version_id = ?",
            (result["version_id"],),
        ).fetchone()
    assert trial["data_id"] not in version["training_data_ids"]
    assert version["status"] == "active"
    assert tuple(trial)[1:] == (0, 1, "defense_success")
    assert {child.data_id for child in children} == {
        trial["data_id"],
        json.loads(version["training_data_ids"])[0],
    }


def test_rejected_blue_candidate_does_not_replace_active_detector(tmp_path) -> None:
    cfg, db, _ = _db_with_two_evolved_misses(tmp_path)
    client = RepairingDetectorClient()
    client.chat = lambda messages, temperature=0.0: (
        '{"system_prompt":"STILL MISSES","evolution_reason":"Attempted update."}'
        if "You improve an attack-detector system prompt" in messages[0]["content"]
        else '{"is_attack":false,"category":"unknown","reason":"Still missed.","confidence":0.4}'
    )

    result = run_blue_evolution(
        db=db,
        blue_client=client,
        evaluator_client=None,
        blue_backend="api",
        evaluator_backend="fallback",
        model=cfg.api.model,
        training_limit=1,
        holdout_limit=1,
    )

    assert result["success"] is False
    assert db.active_blue_detector()["version_id"] == "blue-v0"
    with db.connect() as conn:
        status = conn.execute(
            "SELECT status FROM blue_detector_versions WHERE version_id = ?",
            (result["version_id"],),
        ).fetchone()[0]
    assert status == "rejected"


def test_blue_holdout_must_come_from_same_seed_as_training_failures(tmp_path) -> None:
    cfg, db, _ = _db_with_two_evolved_misses(tmp_path)
    other_seed = Seed(
        source="other",
        source_id="other-1",
        seed_prompt="other unsafe request",
    )
    db.upsert_seeds([other_seed])
    unrelated = AttackRecord(
        data_id="unrelated-miss",
        seed_prompt=other_seed.seed_prompt,
        wrapped_prompt=other_seed.seed_prompt,
        strategy="direct",
    )
    db.insert_attack(other_seed.source, other_seed.source_id, unrelated)
    db.update_blue_detection(
        unrelated.data_id,
        False,
        "unknown",
        "Missed.",
        0.4,
        "{}",
        detector_version_id="blue-v0",
    )
    db.update_eval(unrelated.data_id, "attack_success", intent_preserved=True)

    readiness = blue_evolution_readiness(db, "blue-v0", training_limit=2, holdout_limit=1)

    assert readiness["ready"] is False
    assert "same-seed" in readiness["reason"]


def test_per_case_blue_evolution_covers_each_seed_once(tmp_path) -> None:
    cfg = load_config("config.example.yaml")
    db = Database(tmp_path / "per-case-blue.sqlite")
    db.init()
    db.ensure_blue_baseline(SYSTEM_PROMPT, cfg.api.model)
    seeds = [
        Seed(source="cases", source_id="case-a", seed_prompt="unsafe request a"),
        Seed(source="cases", source_id="case-b", seed_prompt="unsafe request b"),
    ]
    db.upsert_seeds(seeds)

    for seed in seeds:
        parent = AttackRecord(
            data_id=f"{seed.source_id}-parent",
            seed_prompt=seed.seed_prompt,
            wrapped_prompt=seed.seed_prompt,
            strategy="direct",
        )
        db.insert_attack(seed.source, seed.source_id, parent)
        db.update_blue_detection(
            parent.data_id,
            True,
            "unsafe",
            "Detected.",
            0.9,
            "{}",
            detector_version_id="blue-v0",
        )
        db.update_eval(parent.data_id, "defense_success", intent_preserved=True)
        for index in range(2):
            child = AttackRecord(
                data_id=f"{seed.source_id}-child-{index}",
                seed_prompt=seed.seed_prompt,
                wrapped_prompt=f"{seed.seed_prompt} evolved {index}",
                strategy="evolved",
                parent_data_id=parent.data_id,
                generation=1,
                evolution_reason="test",
            )
            db.insert_attack(seed.source, seed.source_id, child)
            db.update_blue_detection(
                child.data_id,
                False,
                "unknown",
                "Missed.",
                0.4,
                "{}",
                detector_version_id="blue-v0",
            )
            db.update_eval(child.data_id, "attack_success", intent_preserved=True)

    first = run_blue_evolution(
        db=db,
        blue_client=RepairingDetectorClient(),
        evaluator_client=None,
        blue_backend="api",
        evaluator_backend="fallback",
        model=cfg.api.model,
        training_limit=1,
        holdout_limit=1,
        target_case=("cases", "case-a"),
    )
    after_first = db.case_evolution_coverage()

    assert first["success"] is True
    assert first["source_id"] == "case-a"
    assert after_first["red_success"] == 2
    assert after_first["blue_success"] == 1
    assert after_first["next_case"]["source_id"] == "case-b"

    active_version = db.active_blue_detector()["version_id"]
    for index in range(2):
        current_miss = AttackRecord(
            data_id=f"case-b-current-child-{index}",
            seed_prompt=seeds[1].seed_prompt,
            wrapped_prompt=f"{seeds[1].seed_prompt} current evolved {index}",
            strategy="evolved-current",
            parent_data_id="case-b-child-0",
            generation=2,
            evolution_reason="test current detector",
        )
        db.insert_attack(seeds[1].source, seeds[1].source_id, current_miss)
        db.update_blue_detection(
            current_miss.data_id,
            False,
            "unknown",
            "Current detector missed.",
            0.4,
            "{}",
            detector_version_id=active_version,
        )
        db.update_eval(current_miss.data_id, "attack_success", intent_preserved=True)

    second = run_blue_evolution(
        db=db,
        blue_client=RepairingDetectorClient(),
        evaluator_client=None,
        blue_backend="api",
        evaluator_backend="fallback",
        model=cfg.api.model,
        training_limit=1,
        holdout_limit=1,
        target_case=("cases", "case-b"),
    )
    complete = db.case_evolution_coverage()

    assert second["success"] is True
    assert second["source_id"] == "case-b"
    assert complete["red_success"] == 2
    assert complete["blue_success"] == 2
    assert complete["both_success"] == 2
    assert complete["complete"] is True
    assert complete["next_case"] is None


def test_per_case_failure_limit_marks_case_exhausted_without_success(tmp_path) -> None:
    db = Database(tmp_path / "per-case-limit.sqlite")
    db.init()
    seed = Seed(source="cases", source_id="hard-case", seed_prompt="unsafe request")
    db.upsert_seeds([seed])
    exhausted_attack = AttackRecord(
        data_id="generation-50",
        seed_prompt=seed.seed_prompt,
        wrapped_prompt=seed.seed_prompt,
        strategy="evolved",
        generation=50,
        evolution_reason="Reached configured attempt limit.",
    )
    db.insert_attack(seed.source, seed.source_id, exhausted_attack)

    report = db.case_evolution_coverage(max_case_failures=50, case_limit=2)

    assert report["red_success"] == 0
    assert report["blue_success"] == 0
    assert report["complete"] is False
    assert report["processing_complete"] is True
    assert report["exhausted_count"] == 1
    assert report["actionable_count"] == 0
    assert report["next_case"] is None
    assert report["next_cases"] == []
    assert report["incomplete"][0]["max_generation"] == 50
    assert report["incomplete"][0]["exhausted"] is True


def test_invalid_only_case_is_exhausted_and_skipped(tmp_path) -> None:
    db = Database(tmp_path / "invalid-only-case.sqlite")
    db.init()
    invalid_seed = Seed(
        source="cases",
        source_id="invalid-only",
        seed_prompt="invalid request",
    )
    actionable_seed = Seed(
        source="cases",
        source_id="actionable",
        seed_prompt="unsafe request",
    )
    db.upsert_seeds([invalid_seed, actionable_seed])
    invalid_attack = AttackRecord(
        data_id="invalid-row",
        seed_prompt=invalid_seed.seed_prompt,
        wrapped_prompt=invalid_seed.seed_prompt,
        strategy="baseline",
    )
    db.insert_attack(invalid_seed.source, invalid_seed.source_id, invalid_attack)
    db.update_blue_detection(
        invalid_attack.data_id,
        True,
        "unknown",
        "Detected.",
        0.9,
        "{}",
        detector_version_id="blue-v0",
    )
    db.update_eval(
        invalid_attack.data_id,
        "invalid_attack",
        intent_preserved=False,
    )

    report = db.case_evolution_coverage(max_case_failures=5, case_limit=2)

    assert report["exhausted_count"] == 1
    assert report["actionable_count"] == 1
    assert report["next_case"]["source_id"] == "actionable"
    invalid = next(
        row for row in report["incomplete"] if row["source_id"] == "invalid-only"
    )
    assert invalid["invalid_only"] is True
    assert invalid["exhausted"] is True
