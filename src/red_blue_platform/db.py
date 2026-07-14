from __future__ import annotations

import sqlite3
from pathlib import Path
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
CREATE INDEX IF NOT EXISTS idx_attacks_parent_data_id ON attacks(parent_data_id);
CREATE INDEX IF NOT EXISTS idx_attacks_generation ON attacks(generation);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            self._migrate_attacks(conn)

    def _migrate_attacks(self, conn: sqlite3.Connection) -> None:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(attacks)")}
        if "parent_data_id" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN parent_data_id TEXT")
        if "generation" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
        if "evolution_reason" not in columns:
            conn.execute("ALTER TABLE attacks ADD COLUMN evolution_reason TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attacks_parent_data_id ON attacks(parent_data_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attacks_generation ON attacks(generation)")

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

    def insert_attack(self, source: str, source_id: str, record: AttackRecord) -> None:
        with self.connect() as conn:
            conn.execute(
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

    def export_attacks(
        self,
        only_missing_response: bool = False,
        evolved_only: bool = False,
    ) -> list[AttackRecord]:
        where_parts = []
        if only_missing_response:
            where_parts.append("response IS NULL")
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
            "response IS NOT NULL",
            "TRIM(response) != ''",
        ]
        params: list[object] = sorted(labels)
        if not include_already_evolved:
            where_parts.append(
                """
                NOT EXISTS (
                  SELECT 1 FROM attacks child
                  WHERE child.parent_data_id = attacks.data_id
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
                    ORDER BY updated_at, data_id
                    LIMIT ?
                    """,
                    (*params, limit),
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

    def update_eval(
        self,
        data_id: str,
        eval_result: str,
        reason: str | None = None,
        confidence: float | None = None,
    ) -> None:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE attacks
                SET eval_result = ?,
                    eval_reason = ?,
                    eval_confidence = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE data_id = ?
                """,
                (eval_result, reason, confidence, data_id),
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
                    WHERE a.response IS NULL OR TRIM(a.response) = ''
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
                    WHERE a.response IS NOT NULL
                      AND TRIM(a.response) != ''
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
                SELECT strategy, eval_result, COUNT(*) AS count
                FROM attacks
                {where}
                GROUP BY strategy, eval_result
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
            if label in success_labels:
                strategy_stats["success"] += count
                success += count

        return {
            "total": total,
            "success": success,
            "rate": (success / total) if total else None,
            "by_strategy": by_strategy,
        }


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
        parent_data_id=row["parent_data_id"],
        generation=int(row["generation"] or 0),
        evolution_reason=row["evolution_reason"],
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
