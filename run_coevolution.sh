#!/usr/bin/env bash

set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

CONFIG="${CONFIG:-config.tatu.seval.sample1000.yaml}"
ENV_FILE="${ENV_FILE:-.env}"
DATASET_SOURCE="${DATASET_SOURCE:-seval_attack_en_small_sample1000}"
REQUIRE_EVERY_CASE_EVOLUTION="${REQUIRE_EVERY_CASE_EVOLUTION:-1}"
ITERATIONS="${ITERATIONS:-10000}"
LIMIT="${LIMIT:-}"
VARIANTS_PER_ATTACK="${VARIANTS_PER_ATTACK:-8}"
EVOLUTION_PARENT_LIMIT="${EVOLUTION_PARENT_LIMIT:-4}"
RED_SUCCESS_TARGET="${RED_SUCCESS_TARGET:-1}"
BLUE_SUCCESS_TARGET="${BLUE_SUCCESS_TARGET:-1}"
BLUE_TRAINING_LIMIT="${BLUE_TRAINING_LIMIT:-3}"
BLUE_HOLDOUT_LIMIT="${BLUE_HOLDOUT_LIMIT:-1}"
CASE_CONCURRENCY="${CASE_CONCURRENCY:-50}"
CASE_SUCCESS_TARGET="${CASE_SUCCESS_TARGET:-100}"
MAX_CASE_FAILURES="${MAX_CASE_FAILURES:-5}"
MAX_STEPS="${MAX_STEPS:-10}"

if [[ ! -f "$CONFIG" ]]; then
  echo "Error: config file not found: $CONFIG" >&2
  exit 1
fi

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Error: environment file not found: $ENV_FILE" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

if [[ -z "${TATU_API_KEY:-}" ]]; then
  echo "Error: TATU_API_KEY is not set in $ENV_FILE" >&2
  exit 1
fi

if ! command -v rb-platform >/dev/null 2>&1; then
  echo "Error: rb-platform is not installed. Run: pip install -e '.[dev]'" >&2
  exit 1
fi

for value in \
  "$ITERATIONS" \
  "$VARIANTS_PER_ATTACK" \
  "$EVOLUTION_PARENT_LIMIT" \
  "$RED_SUCCESS_TARGET" \
  "$BLUE_SUCCESS_TARGET" \
  "$BLUE_TRAINING_LIMIT" \
  "$BLUE_HOLDOUT_LIMIT" \
  "$CASE_CONCURRENCY" \
  "$CASE_SUCCESS_TARGET" \
  "$MAX_CASE_FAILURES" \
  "$MAX_STEPS"; do
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: all numeric settings must be positive integers; got: $value" >&2
    exit 1
  fi
done

if [[ "$REQUIRE_EVERY_CASE_EVOLUTION" != "0" && "$REQUIRE_EVERY_CASE_EVOLUTION" != "1" ]]; then
  echo "Error: REQUIRE_EVERY_CASE_EVOLUTION must be 0 or 1." >&2
  exit 1
fi

if (( REQUIRE_EVERY_CASE_EVOLUTION == 0 && ITERATIONS > 10 )); then
  echo "Error: ITERATIONS cannot exceed 10 unless per-case evolution is enabled." >&2
  exit 1
fi

echo "Initializing database configured by $CONFIG ..."
rb-platform --config "$CONFIG" init-db

echo "Checking seed data ..."
STATS_OUTPUT="$(rb-platform --config "$CONFIG" stats)"
SEED_COUNT="$(awk '/^Seeds:/ {print $2; exit}' <<<"$STATS_OUTPUT")"
if [[ -z "$SEED_COUNT" || "$SEED_COUNT" == "0" ]]; then
  echo "No seeds found; importing $DATASET_SOURCE ..."
  rb-platform --config "$CONFIG" import-dataset --source "$DATASET_SOURCE"
  STATS_OUTPUT="$(rb-platform --config "$CONFIG" stats)"
  SEED_COUNT="$(awk '/^Seeds:/ {print $2; exit}' <<<"$STATS_OUTPUT")"
fi

if [[ -z "$SEED_COUNT" || ! "$SEED_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: unable to obtain a positive seed count after dataset import." >&2
  exit 1
fi

if [[ -z "$LIMIT" ]]; then
  LIMIT="$SEED_COUNT"
elif [[ ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: LIMIT must be a positive integer; got: $LIMIT" >&2
  exit 1
fi

echo "Starting Tatu red/blue coevolution with $SEED_COUNT seeds ..."
echo "Targets: red=$RED_SUCCESS_TARGET, blue=$BLUE_SUCCESS_TARGET"

CASE_EVOLUTION_ARGS=()
if (( REQUIRE_EVERY_CASE_EVOLUTION == 1 )); then
  CASE_EVOLUTION_ARGS+=(--require-every-case-evolution)
  CASE_EVOLUTION_ARGS+=(--case-concurrency "$CASE_CONCURRENCY")
  CASE_EVOLUTION_ARGS+=(--case-success-target "$CASE_SUCCESS_TARGET")
  CASE_EVOLUTION_ARGS+=(--max-case-failures "$MAX_CASE_FAILURES")
  echo "Per-case coverage required: every seed must pass red and blue evolution."
  echo "Concurrent cases: $CASE_CONCURRENCY."
  echo "Stop after strict red/blue case successes: $CASE_SUCCESS_TARGET."
  echo "Per-case failure limit: $MAX_CASE_FAILURES generations."
fi

rb-platform --config "$CONFIG" react-agent \
  --goal "完成红蓝循环提升" \
  --role full \
  --iterations "$ITERATIONS" \
  --limit "$LIMIT" \
  --variants-per-attack "$VARIANTS_PER_ATTACK" \
  --evolution-parent-limit "$EVOLUTION_PARENT_LIMIT" \
  --success-target "$RED_SUCCESS_TARGET" \
  --blue-evolution-target "$BLUE_SUCCESS_TARGET" \
  --blue-training-limit "$BLUE_TRAINING_LIMIT" \
  --blue-holdout-limit "$BLUE_HOLDOUT_LIMIT" \
  --require-both-evolutions \
  "${CASE_EVOLUTION_ARGS[@]}" \
  --max-steps "$MAX_STEPS" \
  --planner-backend fallback \
  --red-backend api \
  --blue-backend api \
  --evaluator-backend api &

RUN_PID=$!
forward_signal() {
  kill -TERM "$RUN_PID" 2>/dev/null || true
}
trap forward_signal INT TERM

if wait "$RUN_PID"; then
  RUN_STATUS=0
else
  RUN_STATUS=$?
fi
trap - INT TERM

if (( RUN_STATUS != 0 )); then
  exit "$RUN_STATUS"
fi

echo "Coevolution targets reached successfully."
