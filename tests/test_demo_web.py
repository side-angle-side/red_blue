from pathlib import Path

from red_blue_platform.demo_web import load_demo_payload
from red_blue_platform.db import Database
from red_blue_platform.schema import AttackRecord, Seed


def test_demo_web_payload_reads_recorded_live_run(tmp_path: Path) -> None:
    db = Database(tmp_path / "demo.sqlite")
    db.init()
    seed = Seed("live_demo_test", "case-1", "original prompt", category="test")
    db.upsert_seeds([seed])
    parent = AttackRecord("parent", "original prompt", "original prompt", "control")
    child = AttackRecord(
        "child",
        "original prompt",
        "variant prompt",
        "indirect",
        parent_data_id="parent",
        generation=1,
    )
    db.insert_attack(seed.source, seed.source_id, parent)
    db.insert_attack(seed.source, seed.source_id, child)
    db.update_blue_detection("child", False, "benign", "missed", 0.8, "{}")
    db.update_eval("child", "attack_success", "preserved", 0.9, True)

    payload = load_demo_payload(db.path)

    assert payload["run"]["source"] == "live_demo_test"
    assert payload["runs"] == [
        {"source": "live_demo_test", "source_id": "case-1", "started_at": payload["run"]["started_at"]}
    ]
    assert payload["seed"]["seed_prompt"] == "original prompt"
    attacks = {row["data_id"]: row for row in payload["attacks"]}
    assert attacks["child"]["eval_result"] == "attack_success"
