#!/usr/bin/env bash
# run.sh - convenience runner + evaluator for COL774 A1, parts a/b/c.
# LOCAL USE ONLY - do NOT put this in the submission ZIP.
#
# RUN the scripts (produce predictions/weights in OUT_DIR):
#   ./run.sh a | b | c | all         (default: all)
#
# EVALUATE with the course eval_*.py:
#   ./run.sh eval a | b | c | all     (default: all)
#     Trains on the FULL train.csv (exactly as run mode does) and reports:
#       (1) TRAIN-set error  - scored on train.csv itself (resubstitution), and
#       (2) TEST-set error   - scored on test.csv (must contain an 'hr' column;
#                              skipped with a note if it doesn't).
#     Override the test scoring file:  PUBLIC_TEST=/path/labeled.csv ./run.sh eval all
#
# Layout expected next to this script: part_a.py part_b.py part_c.py
#   DATA_DIR (default ./partabc): train.csv test.csv folds.txt regularization.txt
#   EVAL_DIR (default .):         eval_a.py eval_b.py eval_c.py
# Env overrides: DATA_DIR OUT_DIR PYTHON EVAL_DIR PUBLIC_TEST
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/partabc}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs}"
PYTHON="${PYTHON:-python3}"
EVAL_DIR="${EVAL_DIR:-$ROOT}"
PUBLIC_TEST="${PUBLIC_TEST:-}"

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
has_hr(){ head -1 "$1" 2>/dev/null | tr ',' '\n' | grep -qx "hr"; }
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
# Every evaluator invocation trains the student program on $TRAIN (the full
# train.csv) and scores against whatever LABELED file is passed as "public".
# We call it twice per part: public=train.csv (training error), public=test.csv.
EVAL_FAILED=0
TEST_SET="${PUBLIC_TEST:-$TEST}"

run_eval(){ # label cmd...
  local label="$1"; shift
  banner "$label   (the evaluator's 'Public NMAE/NMSE' below is on THIS set)"
  if "$@"; then :; else echo "  [$label] evaluator exit $? -- a check FAILED (see above)" >&2; EVAL_FAILED=1; fi
}

ev_a(){ "$PYTHON" "$EVAL_DIR/eval_a.py" "$ROOT/part_a.py" "$TRAIN" "$1"; }
ev_b(){ "$PYTHON" "$EVAL_DIR/eval_b.py" "$ROOT/part_b.py" "$TRAIN" "$1" "$FOLDS" "$REG"; }
ev_c(){ "$PYTHON" "$EVAL_DIR/eval_c.py" "$ROOT/part_c.py" "$TRAIN" "$1"; }

eval_one(){ # letter evfunc
  local letter="$1" evfunc="$2"
  run_eval "eval $letter  [TRAIN-set error : train.csv]" "$evfunc" "$TRAIN"
  if has_hr "$TEST_SET"; then
    run_eval "eval $letter  [TEST-set error : $(basename "$TEST_SET")]" "$evfunc" "$TEST_SET"
  else
    banner "eval $letter  [TEST-set error]"
    echo "  skipped: '$TEST_SET' has no 'hr' column, so it cannot be scored locally."
  fi
}

eval_a(){ need_eval eval_a.py; need "$ROOT/part_a.py"; need "$TRAIN"; eval_one a ev_a; }
eval_b(){ need_eval eval_b.py; need "$ROOT/part_b.py"; need "$TRAIN"; need "$FOLDS"; need "$REG"; eval_one b ev_b; }
eval_c(){ need_eval eval_c.py; need "$ROOT/part_c.py"; need "$TRAIN"; eval_one c ev_c; }

do_eval(){
  if [ "${1:-}" = "d" ]; then eval_d "${2:-all}"; return; fi
  echo "training on: $TRAIN   |   test scoring on: $TEST_SET"
  case "${1:-all}" in
    a) eval_a ;;
    b) eval_b ;;
    c) eval_c ;;
    d) shift || true; eval_d "${1:-all}"; return ;;
    all) eval_a; eval_b; eval_c ;;
    *) die "usage: $0 eval a|b|c|all | eval d [d1|d2|d3|all]" ;;
  esac
  banner "eval finished. (TRAIN-set error is resubstitution -> optimistic; TEST-set is the real check.)"
  [ "$EVAL_FAILED" -eq 0 ] || die "at least one evaluator reported a failure"
}


# ------------------------------ PART (d) -----------------------------------
# Your dataset uses the SHARED layout (partd/: random_train random_test
# train_set[=a-files] test_set[=b-files] per Data_organization.md). The PDF's
# per-protocol dirs are constructed from it (symlinks; no data duplicated):
#   d1: random_train/ , random_test/
#   d2: train_set/ (a = earlier)     , test_set/ (b = later)
#   d3: 8 subjects a+b               , held-out c1s04 & c2s03 a+b
DATA_DIR_D="${DATA_DIR_D:-$ROOT/partd}"
PREP_D="$OUT_DIR/partd_prepared"
D3_TRAIN_SUBJ="c1s01 c1s02 c1s03 c1s05 c2s01 c2s02 c2s04 c2s05"
D3_TEST_SUBJ="c1s04 c2s03"

link_all(){ # srcdir dstdir [pattern]
  local s="$1" d="$2"; mkdir -p "$d"
  for f in "$s"/*.npz; do [ -e "$f" ] || die "no .npz in $s"
    ln -sf "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$d/$(basename "$f")"; done
}
link_one(){ local f="$1" d="$2"; need "$f"; mkdir -p "$d"
  ln -sf "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$d/$(basename "$f")"; }

d_setup(){
  [ -d "$DATA_DIR_D" ] || die "part-d data dir not found: $DATA_DIR_D (set DATA_DIR_D=...)"
  banner "[d-setup] building per-protocol dirs under $PREP_D (symlinks)"
  rm -rf "$PREP_D"
  link_all "$DATA_DIR_D/random_train" "$PREP_D/train_d1"
  link_all "$DATA_DIR_D/random_test"  "$PREP_D/test_d1"
  link_all "$DATA_DIR_D/train_set"    "$PREP_D/train_d2"
  link_all "$DATA_DIR_D/test_set"     "$PREP_D/test_d2"
  local s
  for s in $D3_TRAIN_SUBJ; do
    link_one "$DATA_DIR_D/train_set/${s}_a.npz" "$PREP_D/train_d3"
    link_one "$DATA_DIR_D/test_set/${s}_b.npz"  "$PREP_D/train_d3"
  done
  for s in $D3_TEST_SUBJ; do
    link_one "$DATA_DIR_D/train_set/${s}_a.npz" "$PREP_D/test_d3"
    link_one "$DATA_DIR_D/test_set/${s}_b.npz"  "$PREP_D/test_d3"
  done
  local dd
  for dd in train_d1 test_d1 train_d2 test_d2 train_d3 test_d3; do
    echo "  $dd: $(ls "$PREP_D/$dd" | wc -l) files"
  done
}

part_d_one(){ # proto
  local p="$1" o="$OUT_DIR/part_d"; mkdir -p "$o"
  [ -d "$PREP_D/train_$p" ] || d_setup
  banner "[d:$p] python3 part_d.py train $p train_$p/ model_$p.pkl"
  local t0=$SECONDS
  "$PYTHON" "$ROOT/part_d.py" train "$p" "$PREP_D/train_$p/" "$o/model_$p.pkl"
  banner "[d:$p] python3 part_d.py feature_engineering $p test_$p/ model_$p.pkl features_$p.npy"
  "$PYTHON" "$ROOT/part_d.py" feature_engineering "$p" "$PREP_D/test_$p/" "$o/model_$p.pkl" "$o/features_$p.npy"
  echo "[d:$p] done in $((SECONDS-t0))s -> $o/model_$p.pkl , $o/features_$p.npy"
}
part_d(){ case "${1:-all}" in
  d1|d2|d3) part_d_one "$1" ;;
  all) part_d_one d1; part_d_one d2; part_d_one d3 ;;
  *) die "usage: $0 d [d1|d2|d3|all]" ;; esac; }

eval_d_one(){ # proto
  local p="$1" o="$OUT_DIR/part_d"
  need_eval eval_d.py
  [ -f "$o/model_$p.pkl" ] && [ -f "$o/features_$p.npy" ] || part_d_one "$p"
  run_eval "eval d:$p  [scored on test_$p labels]" \
    "$PYTHON" "$EVAL_DIR/eval_d.py" --model "$o/model_$p.pkl" \
      --features "$o/features_$p.npy" --labels "$PREP_D/test_$p"
}
eval_d(){ case "${1:-all}" in
  d1|d2|d3) eval_d_one "$1" ;;
  all) eval_d_one d1; eval_d_one d2; eval_d_one d3 ;;
  *) die "usage: $0 eval d [d1|d2|d3|all]" ;; esac
  [ "$EVAL_FAILED" -eq 0 ] || die "at least one evaluator reported a failure"; }

# ------------------------------ dispatch -----------------------------------
echo "root=$ROOT"
echo "data=$DATA_DIR   out=$OUT_DIR   eval_dir=$EVAL_DIR   python=$($PYTHON --version 2>&1)"
case "${1:-all}" in
  a)    part_a ;;
  b)    part_b ;;
  c)    part_c ;;
  d-setup) d_setup ;;
  d)    shift || true; part_d "${1:-all}" ;;
  all)  part_a; part_b; part_c ;;
  eval) shift; do_eval "${1:-all}" "${2:-}" ;;
  *)    die "usage: $0 a|b|c|all | d-setup | d [d1|d2|d3|all] | eval [a|b|c|all] | eval d [d1|d2|d3|all]" ;;
esac
banner "done."