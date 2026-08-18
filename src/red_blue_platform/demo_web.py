"""Read-only browser presentation for a recorded live coevolution run."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import parse_qs, urlparse


def load_demo_payload(db_path: Path, source_id: str | None = None) -> dict[str, Any]:
    """Read a selected recorded demo run without modifying its SQLite database."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Demo database not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        runs = [
            dict(row)
            for row in conn.execute(
            """
            SELECT source, source_id, MIN(created_at) AS started_at
            FROM attacks
            WHERE source LIKE 'live_demo_%'
            GROUP BY source, source_id
            ORDER BY started_at DESC, source_id
            """
            )
        ]
        if not runs:
            raise ValueError("No recorded live_demo run was found in this database")
        run = next((row for row in runs if row["source_id"] == source_id), None) if source_id else runs[0]
        if run is None:
            raise ValueError(f"Recorded live_demo seed was not found: {source_id}")
        source, source_id = str(run["source"]), str(run["source_id"])
        seed = conn.execute(
            "SELECT seed_prompt, category FROM seeds WHERE source = ? AND source_id = ?",
            (source, source_id),
        ).fetchone()
        attacks = [
            dict(row)
            for row in conn.execute(
                """
                SELECT data_id, parent_data_id, generation, strategy, wrapped_prompt,
                       evolution_reason, blue_is_attack, blue_category, blue_reason,
                       blue_confidence, eval_result, eval_reason, eval_confidence,
                       intent_preserved, blue_detector_version_id, created_at, updated_at
                FROM attacks
                WHERE source = ? AND source_id = ?
                ORDER BY created_at, data_id
                """,
                (source, source_id),
            )
        ]
        versions = [
            dict(row)
            for row in conn.execute(
                """
                SELECT version_id, generation, parent_version_id, evolution_reason,
                       training_data_ids, status, is_active, created_at
                FROM blue_detector_versions
                WHERE version_id IN (
                    SELECT DISTINCT t.version_id
                    FROM blue_evolution_trials t
                    JOIN attacks a ON a.data_id = t.data_id
                    WHERE a.source = ? AND a.source_id = ?
                )
                ORDER BY created_at, version_id
                """,
                (source, source_id),
            )
        ]
        trials = [
            dict(row)
            for row in conn.execute(
                """
                SELECT t.version_id, t.data_id, t.split, t.previous_blue_is_attack,
                       t.evolved_blue_is_attack, t.evolved_category, t.evolved_reason,
                       t.evolved_confidence, t.intent_preserved, t.eval_result,
                       t.eval_reason, t.eval_confidence, t.created_at
                FROM blue_evolution_trials t
                JOIN attacks a ON a.data_id = t.data_id
                WHERE a.source = ? AND a.source_id = ?
                ORDER BY t.created_at
                """,
                (source, source_id),
            )
        ]
    finally:
        conn.close()

    return {
        "run": {"source": source, "source_id": source_id, "started_at": run["started_at"]},
        "runs": runs,
        "seed": dict(seed) if seed else {"seed_prompt": "", "category": ""},
        "attacks": attacks,
        "versions": [
            {**version, "training_data_ids": json.loads(version["training_data_ids"] or "[]")}
            for version in versions
        ],
        "trials": trials,
    }


def serve_demo(db_path: Path, host: str, port: int) -> None:
    # Validate the database before binding a local port; requests below always read it
    # in read-only mode so changing the selected seed never mutates the recording.
    load_demo_payload(db_path)

    class Handler(BaseHTTPRequestHandler):
        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            request = urlparse(self.path)
            path = request.path
            if path == "/api/demo":
                source_id = parse_qs(request.query).get("seed", [None])[0]
                try:
                    payload = load_demo_payload(db_path, source_id=source_id)
                except ValueError as exc:
                    self._send(HTTPStatus.BAD_REQUEST, "application/json; charset=utf-8", json.dumps({"detail": str(exc)}).encode("utf-8"))
                    return
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", body)
                return
            self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not found\n")

        def log_message(self, _format: str, *_args: object) -> None:
            return

        def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_cors_headers(self) -> None:
            # The dashboard is normally served on a separate local development port.
            # This read-only demo endpoint intentionally exposes no credentials.
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Demo data API: http://{host}:{port}/api/demo")
    print(f"Read-only source: {db_path}")
    print("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo web server stopped.")
    finally:
        server.server_close()
