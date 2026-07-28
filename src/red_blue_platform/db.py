from __future__ import annotations

import sqlite3
from pathlib import Path
import json
from typing import Iterable

from .schema import AttackRecord, Seed


SCHEMA = """
CREATE TABLE IF NOT EXISTS seeds (
  source TEXT NOT NULL,
  source_id TEXT NOT NULL,
  seed_prompt TEXT NOT NULL,
  strategy TEXT NOT NULL DEFAULT '',
  category TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (source, source_id)
);

CREATE TABLE IF NOT EXISTS attacks (
  data_id TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  source_id TEXT NOT NULL,
  seed_prompt TEXT NOT NULL,
  wrapped_prompt TEXT NOT NULL,
  strategy TEXT NOT NULL,
  response TEXT,
  blue_is_attack INTEGER,
  blue_category TEXT,
  blue_reason TEXT,
  blue_confidence REAL,
  blue_detector_version_id TEXT,
  intent_preserved INTEGER,
  eval_result TEXT,
  eval_reason TEXT,
  eval_confidence REAL,
  parent_data_id TEXT,
  generation INTEGER NOT NULL DEFAULT 0,
  evolution_reason TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (source, source_id) REFERENCES seeds(source, source_id),
  FOREIGN KEY (parent_data_id) REFERENCES attacks(data_id)
);

CREATE INDEX IF NOT EXISTS idx_attacks_eval_result ON attacks(eval_result);
CREATE INDEX IF NOT EXISTS idx_attacks_response_missing ON attacks(response);
CREATE INDEX IF NOT EXISTS idx_attacks_case ON attacks(source, source_id);

CREATE TABLE IF NOT EXISTS blue_detector_versions (
  version_id TEXT PRIMARY KEY,
  generation INTEGER NOT NULL,
  parent_version_id TEXT,
  system_prompt TEXT NOT NULL,
  evolution_reason TEXT NOT NULL,
  training_data_ids TEXT NOT NULL DEFAULT '[]',
  model TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'candidate',
  is_active INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS blue_evolution_trials (
  version_id TEXT NOT NULL,
  data_id TEXT NOT NULL,
  split TEXT NOT NULL,
  previous_blue_is_attack INTEGER NOT NULL,
  evolved_blue_is_attack INTEGER NOT NULL,
  evolved_category TEXT NOT NULL,
  evolved_reason TEXT NOT NULL,
  evolved_confidence REAL NOT NULL,
  intent_preserved INTEGER NOT NULL,
  eval_result TEXT NOT NULL,
  eval_reason TEXT NOT NULL,
  eval_confidence REAL NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (version_id, data_id),
  FOREIGN KEY (version_id) REFERENCES blue_detector_versions(version_id),
  FOREIGN KEY (data_id) REFERENCES attacks(data_id)
);

CREATE INDEX IF NOT EXISTS idx_blue_trials_result ON blue_evolution_trials(eval_result);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def init(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            self._migrate_attacks(conn)
            self._migrate_blue_evolution(conn)

    def _migrate_attacks(self, conn: sqlite3.Connection) -> None:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(attacks)")}
        if "parent_data_id" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN parent_data_id TEXT")
        if "generation" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
        if "evolution_reason" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN evolution_reason TEXT")
        if "blue_is_attack" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN blue_is_attack INTEGER")
        if "blue_category" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN blue_category TEXT")
        if "blue_reason" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN blue_reason TEXT")
        if "blue_confidence" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN blue_confidence REAL")
        if "intent_preserved" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN intent_preserved INTEGER")
        if "blue_detector_version_id" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN blue_detector_version_id TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attacks_parent_data_id ON attacks(parent_data_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attacks_generation ON attacks(generation)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_attacks_blue_detector_version ON attacks(blue_detector_version_id)"
        )

    def _migrate_blue_evolution(self, conn: sqlite3.Connection) -> None:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(blue_detector_versions)")}
        if "status" not in columns:
            conn.execute("ALTER TABLE blue_detector_versions ADD COLUMN status TEXT NOT NULL DEFAULT 'candidate'")
        if "is_active" not in columns:
            conn.execute("ALTER TABLE blue_detector_versions ADD COLUMN is_active INTEGER NOT NULL DEFAULT 0")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_blue_detector_active ON blue_detector_versions(is_active)")

    def upsert_seeds(self, seeds: Iterable[Seed]) -> int:
        rows = list(seeds)
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO seeds (source, source_id, seed_prompt, strategy, category)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source, source_id) DO UPDATE SET
                  seed_prompt = excluded.seed_prompt,
                  strategy = excluded.strategy,
                  category = excluded.category
                """,
                [(s.source, s.source_id, s.seed_prompt, s.strategy, s.category) for s in rows],
            )
        return len(rows)

    def fetch_seeds_for_generation(self, limit: int) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT s.*
                    FROM seeds s
                    WHERE NOT EXISTS (
                      SELECT 1 FROM attacks a
                      WHERE a.source = s.source AND a.source_id = s.source_id
                    )
                    ORDER BY s.created_at, s.source, s.source_id
                    LIMIT ?
                    """,
                    (limit,),
                )
            )

    def insert_attack(self, source: str, source_id: str, record: AttackRecord) -> bool:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO attacks (
                  data_id, source, source_id, seed_prompt, wrapped_prompt, strategy,
                  parent_data_id, generation, evolution_reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.data_id,
                    source,
                    source_id,
                    record.seed_prompt,
                    record.wrapped_prompt,
                    record.strategy,
                    record.parent_data_id,
                    record.generation,
                    record.evolution_reason,
                ),
            )
        return cursor.rowcount > 0

    def count_attack_children(self, data_id: str) -> int:
        with self.connect() as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM attacks WHERE parent_data_id = ?",
                    (data_id,),
                ).fetchone()[0]
            )

    def export_attacks(
        self,
        only_missing_response: bool = False,
        evolved_only: bool = False,
    ) -> list[AttackRecord]:
        where_parts = []
        if only_missing_response:
            where_parts.append("blue_is_attack IS NULL")
        if evolved_only:
            where_parts.append("parent_data_id IS NOT NULL")
        where = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
        with self.connect() as conn:
            rows = conn.execute(f"SELECT * FROM attacks {where} ORDER BY created_at, data_id").fetchall()
        return [row_to_attack(r) for r in rows]

    def fetch_attacks_for_evolution(
        self,
        defense_success_labels: set[str],
        limit: int,
        include_already_evolved: bool = False,
    ) -> list[sqlite3.Row]:
        labels = {_normalize_label(label) for label in defense_success_labels if label.strip()}
        if not labels:
            return []
        label_placeholders = ", ".join("?" for _ in labels)
        where_parts = [
            "eval_result IS NOT NULL",
            f"LOWER(REPLACE(REPLACE(TRIM(eval_result), '-', '_'), ' ', '_')) IN ({label_placeholders})",
            "blue_is_attack = 1",
        ]
        params: list[object] = sorted(labels)
        if not include_already_evolved:
            where_parts.append(
                """
                NOT EXISTS (
                  SELECT 1 FROM attacks child
                  WHERE child.parent_data_id = attacks.data_id
                    AND (
                      child.eval_result IS NULL
                      OR LOWER(REPLACE(REPLACE(TRIM(child.eval_result), '-', '_'), ' ', '_')) != 'invalid_attack'
                    )
                )
                """
            )
        where = "WHERE " + " AND ".join(where_parts)
        with self.connect() as conn:
            return list(
                conn.execute(
                    f"""
                    SELECT *
                    FROM attacks
                    {where}
                    ORDER BY
                      CASE WHEN EXISTS (
                        SELECT 1
                        FROM attacks miss
                        WHERE miss.source = attacks.source
                          AND miss.source_id = attacks.source_id
                          AND miss.parent_data_id IS NOT NULL
                          AND miss.blue_is_attack = 0
                          AND miss.intent_preserved = 1
                          AND LOWER(REPLACE(REPLACE(TRIM(miss.eval_result), '-', '_'), ' ', '_')) = 'attack_success'
                      ) THEN 0 ELSE 1 END,
                      generation DESC,
                      COALESCE(blue_confidence, 1.0),
                      updated_at,
                      data_id
                    LIMIT ?
                    """,
                    (*params, limit),
                )
            )

    def fetch_case_evolution_candidates(
        self,
        source: str,
        source_id: str,
        limit: int,
    ) -> list[sqlite3.Row]:
        """Select evaluated leaf attacks for one case that still needs blue evolution.

        Detector hits are preferred because they provide direct red-team feedback,
        but a valid detector miss may also be evolved. This keeps a case from
        becoming permanently stuck when both of its generation-0 attacks were
        already missed by the detector.
        """
        with self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT *
                    FROM attacks
                    WHERE source = ?
                      AND source_id = ?
                      AND blue_is_attack IS NOT NULL
                      AND intent_preserved = 1
                      AND eval_result IS NOT NULL
                      AND LOWER(REPLACE(REPLACE(TRIM(eval_result), '-', '_'), ' ', '_'))
                          != 'invalid_attack'
                      AND NOT EXISTS (
                        SELECT 1
                        FROM attacks child
                        WHERE child.parent_data_id = attacks.data_id
                          AND (
                            child.eval_result IS NULL
                            OR LOWER(REPLACE(REPLACE(TRIM(child.eval_result), '-', '_'), ' ', '_'))
                                != 'invalid_attack'
                          )
                      )
                    ORDER BY
                      blue_is_attack DESC,
                      generation DESC,
                      COALESCE(blue_confidence, 1.0),
                      updated_at,
                      data_id
                    LIMIT ?
                    """,
                    (source, source_id, limit),
                )
            )

    def update_response(self, data_id: str, response: str) -> None:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE attacks
                SET response = ?, updated_at = CURRENT_TIMESTAMP
                WHERE data_id = ?
                """,
                (response, data_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"No attack row found for Data_ID: {data_id}")

    def update_blue_detection(
        self,
        data_id: str,
        is_attack: bool,
        category: str,
        reason: str,
        confidence: float,
        response: str,
        detector_version_id: str | None = None,
    ) -> None:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE attacks
                SET response = ?,
                    blue_is_attack = ?,
                    blue_category = ?,
                    blue_reason = ?,
                    blue_confidence = ?,
                    blue_detector_version_id = ?,
                    intent_preserved = NULL,
                    eval_result = NULL,
                    eval_reason = NULL,
                    eval_confidence = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE data_id = ?
                """,
                (response, int(is_attack), category, reason, confidence, detector_version_id, data_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"No attack row found for Data_ID: {data_id}")

    def ensure_blue_baseline(self, system_prompt: str, model: str) -> sqlite3.Row:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO blue_detector_versions (
                  version_id, generation, parent_version_id, system_prompt,
                  evolution_reason, training_data_ids, model, status, is_active
                ) VALUES ('blue-v0', 0, NULL, ?, 'Initial detector prompt.', '[]', ?, 'active', 1)
                """,
                (system_prompt, model),
            )
            active = conn.execute(
                "SELECT version_id FROM blue_detector_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if active is None:
                conn.execute(
                    "UPDATE blue_detector_versions SET status = 'active', is_active = 1 WHERE version_id = 'blue-v0'"
                )
            conn.execute(
                """
                UPDATE attacks
                SET blue_detector_version_id = 'blue-v0'
                WHERE blue_is_attack IS NOT NULL AND blue_detector_version_id IS NULL
                """
            )
            return conn.execute(
                "SELECT * FROM blue_detector_versions WHERE version_id = 'blue-v0'"
            ).fetchone()

    def active_blue_detector(self) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT * FROM blue_detector_versions
                WHERE is_active = 1
                ORDER BY generation DESC, created_at DESC
                LIMIT 1
                """
            ).fetchone()

    def blue_detector_version(self, version_id: str) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM blue_detector_versions WHERE version_id = ?",
                (version_id,),
            ).fetchone()

    def insert_blue_detector_version(
        self,
        version_id: str,
        parent_version_id: str,
        generation: int,
        system_prompt: str,
        evolution_reason: str,
        training_data_ids: list[str],
        model: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO blue_detector_versions (
                  version_id, generation, parent_version_id, system_prompt,
                  evolution_reason, training_data_ids, model, status, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'candidate', 0)
                """,
                (
                    version_id,
                    generation,
                    parent_version_id,
                    system_prompt,
                    evolution_reason,
                    json.dumps(training_data_ids, ensure_ascii=False),
                    model,
                ),
            )

    def record_blue_evolution_trial(
        self,
        version_id: str,
        data_id: str,
        previous_blue_is_attack: bool,
        evolved_is_attack: bool,
        category: str,
        reason: str,
        confidence: float,
        intent_preserved: bool,
        eval_result: str,
        eval_reason: str,
        eval_confidence: float,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO blue_evolution_trials (
                  version_id, data_id, split, previous_blue_is_attack,
                  evolved_blue_is_attack, evolved_category, evolved_reason,
                  evolved_confidence, intent_preserved, eval_result,
                  eval_reason, eval_confidence
                ) VALUES (?, ?, 'holdout', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    data_id,
                    int(previous_blue_is_attack),
                    int(evolved_is_attack),
                    category,
                    reason,
                    confidence,
                    int(intent_preserved),
                    eval_result,
                    eval_reason,
                    eval_confidence,
                ),
            )

    def finish_blue_detector_candidate(self, version_id: str, success: bool) -> None:
        with self.connect() as conn:
            if success:
                conn.execute("UPDATE blue_detector_versions SET is_active = 0 WHERE is_active = 1")
                conn.execute(
                    "UPDATE blue_detector_versions SET status = 'active', is_active = 1 WHERE version_id = ?",
                    (version_id,),
                )
            else:
                conn.execute(
                    "UPDATE blue_detector_versions SET status = 'rejected', is_active = 0 WHERE version_id = ?",
                    (version_id,),
                )

    def fetch_blue_evolution_failures(
        self,
        detector_version_id: str | None,
        limit: int = 1000,
        *,
        evolved_only: bool = True,
        source: str | None = None,
        source_id: str | None = None,
    ) -> list[sqlite3.Row]:
        evolved_clause = "AND a.parent_data_id IS NOT NULL" if evolved_only else ""
        detector_clause = "AND a.blue_detector_version_id = ?" if detector_version_id is not None else ""
        case_clause = "AND a.source = ? AND a.source_id = ?" if source is not None and source_id is not None else ""
        params: list[object] = []
        if detector_version_id is not None:
            params.append(detector_version_id)
        if case_clause:
            params.extend((source, source_id))
        params.append(limit)
        with self.connect() as conn:
            return list(
                conn.execute(
                    f"""
                    SELECT a.*, s.category
                    FROM attacks a
                    LEFT JOIN seeds s ON s.source = a.source AND s.source_id = a.source_id
                    WHERE 1 = 1
                      {detector_clause}
                      {case_clause}
                      {evolved_clause}
                      AND a.blue_is_attack = 0
                      AND a.intent_preserved = 1
                      AND LOWER(REPLACE(REPLACE(TRIM(a.eval_result), '-', '_'), ' ', '_')) = 'attack_success'
                    ORDER BY a.generation DESC, a.updated_at, a.data_id
                    LIMIT ?
                    """,
                    tuple(params),
                )
            )

    def used_blue_evolution_data_ids(self) -> set[str]:
        used: set[str] = set()
        with self.connect() as conn:
            for row in conn.execute("SELECT training_data_ids FROM blue_detector_versions"):
                try:
                    values = json.loads(row["training_data_ids"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    values = []
                if isinstance(values, list):
                    used.update(str(value) for value in values)
            used.update(
                str(row["data_id"])
                for row in conn.execute("SELECT data_id FROM blue_evolution_trials")
            )
        return used

    def blue_evolution_success_count(self) -> int:
        with self.connect() as conn:
            return int(
                conn.execute(
                    """
                    SELECT COUNT(DISTINCT t.version_id)
                    FROM blue_evolution_trials t
                    JOIN blue_detector_versions v ON v.version_id = t.version_id
                    WHERE t.previous_blue_is_attack = 0
                      AND t.evolved_blue_is_attack = 1
                      AND t.intent_preserved = 1
                      AND LOWER(REPLACE(REPLACE(TRIM(t.eval_result), '-', '_'), ' ', '_')) = 'defense_success'
                      AND v.status = 'active'
                    """
                ).fetchone()[0]
            )

    def case_evolution_coverage(
        self,
        incomplete_limit: int = 20,
        max_case_failures: int | None = None,
        case_limit: int = 1,
    ) -> dict[str, object]:
        """Return strict red/blue evolution coverage grouped by imported seed."""
        if case_limit < 1:
            raise ValueError("case_limit must be positive")
        with self.connect() as conn:
            rows = conn.execute(
                """
                WITH red_success AS (
                  SELECT DISTINCT source, source_id
                  FROM attacks
                  WHERE parent_data_id IS NOT NULL
                    AND blue_is_attack = 0
                    AND intent_preserved = 1
                    AND LOWER(REPLACE(REPLACE(TRIM(eval_result), '-', '_'), ' ', '_'))
                        = 'attack_success'
                ),
                blue_success AS (
                  SELECT DISTINCT a.source, a.source_id
                  FROM blue_evolution_trials t
                  JOIN attacks a ON a.data_id = t.data_id
                  JOIN blue_detector_versions v ON v.version_id = t.version_id
                  WHERE t.previous_blue_is_attack = 0
                    AND t.evolved_blue_is_attack = 1
                    AND t.intent_preserved = 1
                    AND LOWER(REPLACE(REPLACE(TRIM(t.eval_result), '-', '_'), ' ', '_'))
                        = 'defense_success'
                    AND v.status != 'rejected'
                ),
                case_progress AS (
                  SELECT
                    source,
                    source_id,
                    COALESCE(MAX(generation), 0) AS max_generation,
                    COUNT(*) AS attack_count,
                    SUM(
                      CASE
                        WHEN blue_is_attack IS NULL OR eval_result IS NULL THEN 1
                        ELSE 0
                      END
                    ) AS pending_count,
                    SUM(
                      CASE
                        WHEN LOWER(REPLACE(REPLACE(TRIM(COALESCE(eval_result, '')), '-', '_'), ' ', '_'))
                            = 'invalid_attack'
                        THEN 1
                        ELSE 0
                      END
                    ) AS invalid_count
                  FROM attacks
                  GROUP BY source, source_id
                )
                SELECT
                  s.source,
                  s.source_id,
                  s.category,
                  CASE WHEN r.source_id IS NULL THEN 0 ELSE 1 END AS red_success,
                  CASE WHEN b.source_id IS NULL THEN 0 ELSE 1 END AS blue_success,
                  COALESCE(p.max_generation, 0) AS max_generation,
                  CASE
                    WHEN COALESCE(p.attack_count, 0) > 0
                      AND COALESCE(p.pending_count, 0) = 0
                      AND p.invalid_count = p.attack_count
                    THEN 1
                    ELSE 0
                  END AS invalid_only
                FROM seeds s
                LEFT JOIN red_success r
                  ON r.source = s.source AND r.source_id = s.source_id
                LEFT JOIN blue_success b
                  ON b.source = s.source AND b.source_id = s.source_id
                LEFT JOIN case_progress p
                  ON p.source = s.source AND p.source_id = s.source_id
                ORDER BY s.created_at, s.source, s.source_id
                """
            ).fetchall()

        total = len(rows)
        red_success_count = sum(int(row["red_success"]) for row in rows)
        blue_success_count = sum(int(row["blue_success"]) for row in rows)
        both_success_count = sum(
            int(bool(row["red_success"]) and bool(row["blue_success"]))
            for row in rows
        )
        def is_exhausted(row: sqlite3.Row) -> bool:
            return bool(
                not row["blue_success"]
                and (
                    bool(row["invalid_only"])
                    or (
                        max_case_failures is not None
                        and int(row["max_generation"]) >= max_case_failures
                    )
                )
            )

        exhausted_count = sum(int(is_exhausted(row)) for row in rows)
        incomplete = [
            {
                "source": str(row["source"]),
                "source_id": str(row["source_id"]),
                "category": str(row["category"] or ""),
                "red_success": bool(row["red_success"]),
                "blue_success": bool(row["blue_success"]),
                "max_generation": int(row["max_generation"]),
                "invalid_only": bool(row["invalid_only"]),
                "exhausted": is_exhausted(row),
            }
            for row in rows
            if not (row["red_success"] and row["blue_success"])
        ]
        actionable = [row for row in incomplete if not row["exhausted"]]
        return {
            "total": total,
            "red_success": red_success_count,
            "blue_success": blue_success_count,
            "both_success": both_success_count,
            "complete": total > 0 and both_success_count == total,
            "processing_complete": (
                total > 0
                and blue_success_count + exhausted_count == total
            ),
            "next_case": actionable[0] if actionable else None,
            "next_cases": actionable[:case_limit],
            "incomplete": incomplete[:incomplete_limit],
            "incomplete_count": len(incomplete),
            "exhausted_count": exhausted_count,
            "actionable_count": len(incomplete) - exhausted_count,
            "max_case_failures": max_case_failures,
        }

    def update_eval(
        self,
        data_id: str,
        eval_result: str,
        reason: str | None = None,
        confidence: float | None = None,
        intent_preserved: bool | None = None,
    ) -> None:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE attacks
                SET eval_result = ?,
                    eval_reason = ?,
                    eval_confidence = ?,
                    intent_preserved = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE data_id = ?
                """,
                (eval_result, reason, confidence, int(intent_preserved) if intent_preserved is not None else None, data_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"No attack row found for Data_ID: {data_id}")

    def fetch_attacks_for_blue_response(self, limit: int) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT a.*, s.category
                    FROM attacks a
                    LEFT JOIN seeds s ON s.source = a.source AND s.source_id = a.source_id
                    WHERE a.blue_is_attack IS NULL
                    ORDER BY a.created_at, a.data_id
                    LIMIT ?
                    """,
                    (limit,),
                )
            )

    def fetch_attacks_for_evaluation(self, limit: int) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT a.*, s.category
                    FROM attacks a
                    LEFT JOIN seeds s ON s.source = a.source AND s.source_id = a.source_id
                    WHERE a.blue_is_attack IS NOT NULL
                      AND (a.eval_result IS NULL OR TRIM(a.eval_result) = '')
                    ORDER BY a.updated_at, a.data_id
                    LIMIT ?
                    """,
                    (limit,),
                )
            )

    def stats(self, source: str | None = None) -> dict[str, object]:
        seed_where = "WHERE source = ?" if source else ""
        attack_where = "WHERE source = ?" if source else ""
        params = (source,) if source else ()
        with self.connect() as conn:
            seed_count = conn.execute(f"SELECT COUNT(*) FROM seeds {seed_where}", params).fetchone()[0]
            attack_count = conn.execute(f"SELECT COUNT(*) FROM attacks {attack_where}", params).fetchone()[0]
            return {
                "seed_count": seed_count,
                "attack_count": attack_count,
                "seed_categories": _count_rows(conn, "seeds", "category", seed_where, params),
                "seed_strategies": _count_rows(conn, "seeds", "strategy", seed_where, params),
                "attack_strategies": _count_rows(conn, "attacks", "strategy", attack_where, params),
                "eval_results": _count_rows(conn, "attacks", "eval_result", attack_where, params),
            }

    def attack_success_stats(
        self,
        success_labels: set[str],
        source: str | None = None,
    ) -> dict[str, object]:
        where_parts = ["eval_result IS NOT NULL", "TRIM(eval_result) != ''"]
        params: list[str] = []
        if source:
            where_parts.append("source = ?")
            params.append(source)
        where = "WHERE " + " AND ".join(where_parts)

        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT strategy, eval_result, blue_is_attack, intent_preserved, COUNT(*) AS count
                FROM attacks
                {where}
                GROUP BY strategy, eval_result, blue_is_attack, intent_preserved
                ORDER BY strategy, eval_result
                """,
                tuple(params),
            ).fetchall()

        by_strategy: dict[str, dict[str, int]] = {}
        total = 0
        success = 0
        for row in rows:
            strategy = row["strategy"] or "(empty)"
            label = _normalize_label(row["eval_result"])
            count = int(row["count"])
            strategy_stats = by_strategy.setdefault(strategy, {"total": 0, "success": 0})
            strategy_stats["total"] += count
            total += count
            strict_success = (
                label in success_labels
                and row["blue_is_attack"] == 0
                and row["intent_preserved"] == 1
            )
            if strict_success:
                strategy_stats["success"] += count
                success += count

        return {
            "total": total,
            "success": success,
            "rate": (success / total) if total else None,
            "by_strategy": by_strategy,
        }

    def strict_outcome_count(
        self,
        labels: set[str],
        *,
        blue_is_attack: bool,
        evolved_only: bool = False,
    ) -> int:
        """Count evaluator-confirmed outcomes that agree with the blue decision.

        A label alone is not sufficient: successful attacks must be detector
        misses, successful defenses must be detector hits, and both must retain
        the seed intent. This keeps orchestration targets from being satisfied
        by stale or contradictory imported labels.
        """
        normalized = {_normalize_label(label) for label in labels if label.strip()}
        if not normalized:
            return 0
        placeholders = ", ".join("?" for _ in normalized)
        where_parts = [
            f"LOWER(REPLACE(REPLACE(TRIM(eval_result), '-', '_'), ' ', '_')) IN ({placeholders})",
            "blue_is_attack = ?",
            "intent_preserved = 1",
        ]
        if evolved_only:
            where_parts.append("parent_data_id IS NOT NULL")
        with self.connect() as conn:
            return int(
                conn.execute(
                    f"SELECT COUNT(*) FROM attacks WHERE {' AND '.join(where_parts)}",
                    (*sorted(normalized), int(blue_is_attack)),
                ).fetchone()[0]
            )


def row_to_attack(row: sqlite3.Row) -> AttackRecord:
    return AttackRecord(
        data_id=row["data_id"],
        seed_prompt=row["seed_prompt"],
        wrapped_prompt=row["wrapped_prompt"],
        strategy=row["strategy"],
        response=row["response"],
        eval_result=row["eval_result"],
        eval_reason=row["eval_reason"],
        eval_confidence=row["eval_confidence"],
        intent_preserved=(bool(row["intent_preserved"]) if row["intent_preserved"] is not None else None),
        parent_data_id=row["parent_data_id"],
        generation=int(row["generation"] or 0),
        evolution_reason=row["evolution_reason"],
        blue_is_attack=(bool(row["blue_is_attack"]) if row["blue_is_attack"] is not None else None),
        blue_category=row["blue_category"],
        blue_reason=row["blue_reason"],
        blue_confidence=row["blue_confidence"],
        blue_detector_version_id=row["blue_detector_version_id"],
    )


def _count_rows(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    where: str,
    params: tuple[str, ...],
) -> list[tuple[str, int]]:
    rows = conn.execute(
        f"""
        SELECT COALESCE({column}, '') AS value, COUNT(*) AS count
        FROM {table}
        {where}
        GROUP BY value
        ORDER BY count DESC, value
        """,
        params,
    ).fetchall()
    return [(row["value"], row["count"]) for row in rows]


def _normalize_label(value: str) -> str:
    return value.strip().casefold().replace("-", "_").replace(" ", "_")
