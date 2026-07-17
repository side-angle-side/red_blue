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
