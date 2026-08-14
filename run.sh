#!/usr/bin/env bash
# run.sh - convenience runner + evaluator for COL774 A1, parts a/b/c.
# LOCAL USE ONLY - do NOT put this in the submission ZIP.
#
# RUN the scripts (produce predictions/weights in OUT_DIR):
#   ./run.sh a | b | c | all         (default: all)
#
# EVALUATE with the course eval_*.py:
#   ./run.sh eval a | b | c | all     (default: all)
#     - by default carves a LABELED holdout out of train.csv (eval public_test
#       must contain 'hr'), plus a matching fold_ends file for eval_b.
#     - or bring your own labeled public test:
#         PUBLIC_TEST=/path/labeled.csv ./run.sh eval all
#       (uses the full train.csv + DATA_DIR/folds.txt; that folds file must match
#        train.csv's row count).
#
# Layout expected next to this script: part_a.py part_b.py part_c.py
#   DATA_DIR (default ./partabc): train.csv test.csv folds.txt regularization.txt
#   EVAL_DIR (default .):         eval_a.py eval_b.py eval_c.py
# Env overrides: DATA_DIR OUT_DIR PYTHON EVAL_DIR PUBLIC_TEST HOLDOUT_FRAC
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/partabc}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs}"
PYTHON="${PYTHON:-python3}"
EVAL_DIR="${EVAL_DIR:-$ROOT}"
PUBLIC_TEST="${PUBLIC_TEST:-}"
HOLDOUT_FRAC="${HOLDOUT_FRAC:-0.2}"

TRAIN="$DATA_DIR/train.csv"
TEST="$DATA_DIR/test.csv"
FOLDS="$DATA_DIR/folds.txt"
REG="$DATA_DIR/regularization.txt"

die(){ echo "ERROR: $*" >&2; exit 1; }
need(){ [ -f "$1" ] || die "missing required file: $1"; }
need_eval(){ [ -f "$EVAL_DIR/$1" ] || die "evaluator not found: $EVAL_DIR/$1 (set EVAL_DIR=...)"; }
command -v "$PYTHON" >/dev/null 2>&1 || die "'$PYTHON' not found (conda activate col774?)"

csv_rows(){ echo $(( $(wc -l < "$1") - 1 )); }
lines(){ grep -c . "$1" 2>/dev/null || echo 0; }
banner(){ echo "-----------------------------------------------------------"; echo "$*"; }
check(){ local got; got=$(lines "$1")
  if [ "$got" -eq "$2" ]; then echo "  ok  : $3 = $got lines"
  else echo "  WARN: $3 = $got lines, expected $2" >&2; fi; }

# ------------------------------ RUN scripts --------------------------------
part_a(){
  need "$TRAIN"; need "$TEST"; need "$ROOT/part_a.py"
  local o="$OUT_DIR/part_a"; mkdir -p "$o"
  banner "[a] python3 part_a.py train.csv test.csv predictions.txt weights.txt"
  local t0=$SECONDS
  "$PYTHON" "$ROOT/part_a.py" "$TRAIN" "$TEST" "$o/predictions.txt" "$o/weights.txt"
  echo "[a] done in $((SECONDS-t0))s -> $o"
  check "$o/predictions.txt" "$(csv_rows "$TEST")" "predictions"
  local nfeat; nfeat=$(( $(head -1 "$TRAIN" | awk -F, '{print NF}') - 1 ))
  check "$o/weights.txt" "$((nfeat + 1))" "weights (intercept + $nfeat)"
}
part_b(){
  need "$TRAIN"; need "$TEST"; need "$FOLDS"; need "$REG"; need "$ROOT/part_b.py"
  local o="$OUT_DIR/part_b"; mkdir -p "$o"
  banner "[b] python3 part_b.py train test folds regularization pred weights bestlambda cverr"
  local t0=$SECONDS
  "$PYTHON" "$ROOT/part_b.py" "$TRAIN" "$TEST" "$FOLDS" "$REG" \
      "$o/predictions.txt" "$o/weights.txt" "$o/bestlambda.txt" "$o/crossvalidation_errors.txt"
  echo "[b] done in $((SECONDS-t0))s -> $o"
  check "$o/predictions.txt" "$(csv_rows "$TEST")" "predictions"
  check "$o/crossvalidation_errors.txt" "$(lines "$REG")" "cv errors (one per lambda)"
  echo "  best lambda: $(cat "$o/bestlambda.txt")"
}
part_c(){
  need "$TRAIN"; need "$TEST"; need "$ROOT/part_c.py"
  local o="$OUT_DIR/part_c"; mkdir -p "$o"
  banner "[c] python3 part_c.py train.csv test.csv predictions.txt"
  local t0=$SECONDS
  "$PYTHON" "$ROOT/part_c.py" "$TRAIN" "$TEST" "$o/predictions.txt"
  echo "[c] done in $((SECONDS-t0))s -> $o"
  check "$o/predictions.txt" "$(csv_rows "$TEST")" "predictions"
}

# ------------------------------ EVALUATE -----------------------------------
EV_TRAIN=""; EV_PUBLIC=""; EV_FOLDS=""; EVAL_FAILED=0

prepare_holdout(){
  need "$TRAIN"
  local e="$OUT_DIR/_eval"; mkdir -p "$e"
  "$PYTHON" - "$TRAIN" "$e" "$HOLDOUT_FRAC" <<'PY'
import sys, numpy as np, pandas as pd
train, out, frac = sys.argv[1], sys.argv[2], float(sys.argv[3])
df = pd.read_csv(train)
idx = np.random.default_rng(0).permutation(len(df))
ncut = int((1 - frac) * len(df))
df.iloc[idx[:ncut]].reset_index(drop=True).to_csv(f"{out}/train_sub.csv", index=False)
df.iloc[idx[ncut:]].reset_index(drop=True).to_csv(f"{out}/holdout.csv", index=False)
m = ncut
ends = [(k * m) // 5 for k in range(1, 6)]          # 5 contiguous folds, last == m
open(f"{out}/folds_sub.txt", "w").write("fold_ends = %s\n" % ends)
print("  holdout: train_sub=%d  holdout=%d  fold_ends=%s" % (m, len(df) - m, ends))
PY
}

resolve_eval_data(){
  if [ -n "$PUBLIC_TEST" ]; then
    [ -f "$PUBLIC_TEST" ] || die "PUBLIC_TEST not found: $PUBLIC_TEST"
    EV_TRAIN="$TRAIN"; EV_PUBLIC="$PUBLIC_TEST"; EV_FOLDS="$FOLDS"
    echo "eval data: train=$TRAIN  public=$PUBLIC_TEST (provided)  folds=$FOLDS"
  else
    echo "eval data: auto-holdout from $TRAIN"
    prepare_holdout
    local e="$OUT_DIR/_eval"
    EV_TRAIN="$e/train_sub.csv"; EV_PUBLIC="$e/holdout.csv"; EV_FOLDS="$e/folds_sub.txt"
  fi
}

run_eval(){ # label cmd...
  local label="$1"; shift
  banner "$label"
  if "$@"; then echo "[$label] evaluator exit 0"
  else echo "[$label] evaluator exit $? (non-zero -> a check FAILED, see above)" >&2; EVAL_FAILED=1; fi
}
eval_a(){ need_eval eval_a.py; need "$ROOT/part_a.py"
  run_eval "eval a" "$PYTHON" "$EVAL_DIR/eval_a.py" "$ROOT/part_a.py" "$EV_TRAIN" "$EV_PUBLIC"; }
eval_b(){ need_eval eval_b.py; need "$ROOT/part_b.py"; need "$REG"
  run_eval "eval b" "$PYTHON" "$EVAL_DIR/eval_b.py" "$ROOT/part_b.py" "$EV_TRAIN" "$EV_PUBLIC" "$EV_FOLDS" "$REG"; }
eval_c(){ need_eval eval_c.py; need "$ROOT/part_c.py"
  run_eval "eval c" "$PYTHON" "$EVAL_DIR/eval_c.py" "$ROOT/part_c.py" "$EV_TRAIN" "$EV_PUBLIC"; }

do_eval(){
  resolve_eval_data
  case "${1:-all}" in
    a) eval_a ;;
    b) eval_b ;;
    c) eval_c ;;
    all) eval_a; eval_b; eval_c ;;
    *) die "usage: $0 eval a|b|c|all" ;;
  esac
  banner "eval finished."
  [ "$EVAL_FAILED" -eq 0 ] || die "at least one evaluator reported a failure"
}

# ------------------------------ dispatch -----------------------------------
echo "root=$ROOT"
echo "data=$DATA_DIR   out=$OUT_DIR   eval_dir=$EVAL_DIR   python=$($PYTHON --version 2>&1)"
case "${1:-all}" in
  a)    part_a ;;
  b)    part_b ;;
  c)    part_c ;;
  all)  part_a; part_b; part_c ;;
  eval) shift; do_eval "${1:-all}" ;;
  *)    die "usage: $0 a|b|c|all  |  eval [a|b|c|all]" ;;
esac
banner "done."