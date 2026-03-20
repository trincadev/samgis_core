#!/bin/bash
# Run cosmic-ray mutation testing for a single samgis_core module.
# Output stored in cosmic_ray_output/<module_slug>/
#
# Usage: ./run_cosmic_ray.sh <module_path> [timeout_seconds]
#        ./run_cosmic_ray.sh --report-only <module_path>
#        ./run_cosmic_ray.sh --all [timeout_seconds]
#   Example: ./run_cosmic_ray.sh samgis_core/utilities/serialize.py        # 30s timeout
#   Example: ./run_cosmic_ray.sh samgis_core/utilities/serialize.py 60.0   # 60s timeout
#   Example: ./run_cosmic_ray.sh --report-only samgis_core/utilities/serialize.py
#   Example: ./run_cosmic_ray.sh --all
#   Example: ./run_cosmic_ray.sh --all 60.0
#
# NOTE: cosmic-ray must be installed (pip install cosmic-ray).
# Activate your virtualenv before running.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# --- All testable modules ---
ALL_MODULES=(
    "samgis_core/prediction_api/model_registry.py"
    "samgis_core/prediction_api/model_downloader.py"
    "samgis_core/prediction_api/prompt_adapter.py"
    "samgis_core/prediction_api/sam2_adapter.py"
    "samgis_core/geo/coordinates.py"
    "samgis_core/utilities/serialize.py"
    "samgis_core/utilities/utilities.py"
    "samgis_core/utilities/session_logger.py"
    "samgis_core/utilities/request_context.py"
    "samgis_core/utilities/create_folders_if_not_exists.py"
    "samgis_core/utilities/frontend_builder.py"
    "samgis_core/utilities/plot_images.py"
    "samgis_core/geo/types.py"
    "samgis_core/geo/ports.py"
    "samgis_core/prediction_api/ports.py"
)

# --- Argument parsing ---
REPORT_ONLY=false
RUN_ALL=false

if [ "$1" = "--report-only" ]; then
    REPORT_ONLY=true
    shift
elif [ "$1" = "--all" ]; then
    RUN_ALL=true
    shift
fi

if [ "$RUN_ALL" = true ]; then
    TIMEOUT="${1:-30.0}"
    echo "Running cosmic-ray for all modules (timeout=${TIMEOUT}s)..."
    echo ""
    for MODULE in "${ALL_MODULES[@]}"; do
        echo "========================================================"
        echo "MODULE: $MODULE"
        echo "========================================================"
        bash "$SCRIPT_DIR/run_cosmic_ray.sh" "$MODULE" "$TIMEOUT" || true
        echo ""
    done
    echo "All modules complete."
    exit 0
fi

if [ -z "$1" ]; then
    echo "Usage: $0 [--report-only] <module_path> [timeout_seconds]"
    echo "       $0 --all [timeout_seconds]"
    echo "  Example: $0 samgis_core/utilities/serialize.py"
    echo "  Example: $0 --report-only samgis_core/utilities/serialize.py"
    echo "  Example: $0 --all"
    exit 1
fi

MODULE_PATH="$1"
TIMEOUT="${2:-30.0}"

# Validate module file exists
if [ ! -f "$PROJECT_ROOT/$MODULE_PATH" ]; then
    echo "Error: Module file not found: $MODULE_PATH"
    exit 1
fi

# --- Derive slug from module path ---
# samgis_core/utilities/serialize.py → samgis_core_utilities_serialize
SLUG="${MODULE_PATH//\//_}"  # Replace / with _
SLUG="${SLUG%.py}"           # Remove .py extension

OUTPUT_DIR="$PROJECT_ROOT/cosmic_ray_output/$SLUG"
SESSION_DB="$OUTPUT_DIR/session.sqlite"
CONFIG="$OUTPUT_DIR/config.toml"

mkdir -p "$OUTPUT_DIR"

# --- Map module to test file(s) ---
# Standard: samgis_core/<pkg>/<name>.py → tests/<pkg>/test_<name>.py
# Hardcoded exception: prompt_adapter maps to two test files.
if [ "$MODULE_PATH" = "samgis_core/prediction_api/prompt_adapter.py" ]; then
    TEST_FILES="tests/prediction_api/test_prompt_adapter.py tests/prediction_api/test_sam2_adapter.py"
else
    REL_PATH="${MODULE_PATH#samgis_core/}"  # Remove samgis_core/ prefix
    DIR_PATH="$(dirname "$REL_PATH")"
    FILE_NAME="$(basename "$REL_PATH" .py)"

    if [ "$DIR_PATH" = "." ]; then
        TEST_FILES="tests/test_${FILE_NAME}.py"
    else
        TEST_FILES="tests/${DIR_PATH}/test_${FILE_NAME}.py"
    fi
fi

# Validate test file(s) exist
ALL_FOUND=true
for TF in $TEST_FILES; do
    if [ ! -f "$PROJECT_ROOT/$TF" ]; then
        echo "Warning: Test file not found: $TF"
        ALL_FOUND=false
    fi
done
if [ "$ALL_FOUND" = false ]; then
    echo "Skipping mutation testing for $MODULE_PATH"
    exit 0
fi

echo "Module:           $MODULE_PATH"
echo "Test file(s):     $TEST_FILES"
echo "Output directory: $OUTPUT_DIR"
echo ""

# --- Generate per-module TOML config ---
cat > "$CONFIG" <<EOF
[cosmic-ray]
module-path = "$MODULE_PATH"
timeout = ${TIMEOUT}
test-command = "python -m pytest $TEST_FILES -x -q --no-header --no-cov -o 'addopts=' -m 'not integration'"

[cosmic-ray.distributor]
name = "local"
EOF

cd "$PROJECT_ROOT"

if [ "$REPORT_ONLY" = false ]; then
    # --- Cosmic Ray workflow ---
    # Remove old session to avoid "already contains results" error
    rm -f "$SESSION_DB"

    echo "=== Initializing session ==="
    cosmic-ray --verbosity INFO init "$CONFIG" "$SESSION_DB" 2>&1 | tee "$OUTPUT_DIR/init.log"

    echo ""
    echo "=== Filtering out print/logging mutations ==="
    python "$SCRIPT_DIR/cr_filter_skip_lines.py" "$SESSION_DB" 2>&1 | tee "$OUTPUT_DIR/filter.log"

    echo ""
    echo "=== Filtering out low-value operators ==="
    python "$SCRIPT_DIR/cr_filter_operators.py" "$SESSION_DB" 2>&1 | tee -a "$OUTPUT_DIR/filter.log"

    echo ""
    echo "=== Running baseline (unmutated tests) ==="
    cosmic-ray --verbosity INFO baseline "$CONFIG" 2>&1 | tee "$OUTPUT_DIR/baseline.log"

    echo ""
    echo "=== Executing mutations ==="
    cosmic-ray --verbosity INFO exec "$CONFIG" "$SESSION_DB" 2>&1 | tee "$OUTPUT_DIR/exec.log"
else
    if [ ! -f "$SESSION_DB" ]; then
        echo "Error: No session DB found at $SESSION_DB. Run without --report-only first."
        exit 1
    fi
    echo "=== Report-only mode (reusing existing session) ==="
fi

echo ""
echo "=== Results ==="
cr-report "$SESSION_DB" 2>&1 | tee "$OUTPUT_DIR/report.txt"

echo ""
echo "=== Survival rate ==="
cr-rate "$SESSION_DB" 2>&1 | tee "$OUTPUT_DIR/rate.txt"

echo ""
echo "=== JSON dump ==="
python "$SCRIPT_DIR/cr_dump.py" "$SESSION_DB" > "$OUTPUT_DIR/results.json"

echo ""
echo "=== HTML report ==="
cr-html "$SESSION_DB" > "$OUTPUT_DIR/report.html" 2>&1

echo ""
echo "Output saved to $OUTPUT_DIR/"
