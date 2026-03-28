#!/bin/bash
# Validate a LangChain agent project structure and code.
# Usage: bash validate.sh [project_directory]

set -e

PROJECT_DIR="${1:-.}"
ERRORS=0

echo "=== LangChain Project Validator ==="
echo "Checking: $PROJECT_DIR"
echo ""

# Check Python files exist
PY_FILES=$(find "$PROJECT_DIR" -name "*.py" -not -path "*/venv/*" -not -path "*/__pycache__/*" 2>/dev/null)
if [ -z "$PY_FILES" ]; then
    echo "[WARN] No Python files found in $PROJECT_DIR"
else
    echo "[OK] Found Python files"

    # Check Python syntax
    echo ""
    echo "--- Syntax Check ---"
    for f in $PY_FILES; do
        if python3 -c "import py_compile; py_compile.compile('$f', doraise=True)" 2>/dev/null; then
            echo "[OK] $f"
        else
            echo "[FAIL] Syntax error in $f"
            ERRORS=$((ERRORS + 1))
        fi
    done

    # Check for required imports
    echo ""
    echo "--- Import Check ---"
    if grep -rl "from langchain" $PY_FILES > /dev/null 2>&1; then
        echo "[OK] LangChain imports found"
    else
        echo "[WARN] No LangChain imports found — is this a LangChain project?"
    fi

    # Check for common issues
    echo ""
    echo "--- Common Issues ---"

    # Tools without docstrings
    TOOLS_WITHOUT_DOCS=$(grep -n "@tool" $PY_FILES 2>/dev/null | while read -r line; do
        file=$(echo "$line" | cut -d: -f1)
        lineno=$(echo "$line" | cut -d: -f2)
        next_lines=$(sed -n "$((lineno+1)),$((lineno+5))p" "$file" 2>/dev/null)
        if ! echo "$next_lines" | grep -q '"""'; then
            echo "  $file:$lineno"
        fi
    done)

    if [ -n "$TOOLS_WITHOUT_DOCS" ]; then
        echo "[WARN] Tools possibly missing docstrings:"
        echo "$TOOLS_WITHOUT_DOCS"
    else
        echo "[OK] All @tool functions appear to have docstrings"
    fi

    # HITL without checkpointer
    if grep -rl "HumanInTheLoopMiddleware" $PY_FILES > /dev/null 2>&1; then
        if ! grep -rl "checkpointer" $PY_FILES > /dev/null 2>&1; then
            echo "[WARN] HumanInTheLoopMiddleware found but no checkpointer — HITL requires a checkpointer"
            ERRORS=$((ERRORS + 1))
        else
            echo "[OK] HITL middleware has checkpointer"
        fi
    fi
fi

echo ""
echo "=== Done ==="
if [ $ERRORS -gt 0 ]; then
    echo "Found $ERRORS error(s)"
    exit 1
else
    echo "All checks passed"
    exit 0
fi
