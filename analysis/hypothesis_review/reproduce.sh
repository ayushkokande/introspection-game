#!/bin/sh
# Run from the supplied repository root. No downloading, generation, or GPU execution.
set -eu
review=analysis/hypothesis_review
python -B "$review/evidence.py"
python -B "$review/audit.py"
python -B "$review/checkpoints.py"
python -B "$review/sampling.py"
python -B "$review/diagnostics.py"
python -B "$review/tests_review.py" greedy
python -B "$review/tests_review.py" unanimity
python -B "$review/tests_review.py" scale
python -B "$review/verify.py"
cat "$review/results/outcomes.json"
