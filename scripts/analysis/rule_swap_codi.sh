#!/usr/bin/env bash
# Rule-type swap test for one CODI checkpoint (paper Appendix B.1).
#   bash scripts/analysis/rule_swap_codi.sh <run folder> <inputs dir> <pairs.json> <out dir> [limit]
# <run folder>: one folder of the CODI checkpoint archive (docs/models.md), holding eval_command.txt and checkpoint-*.
# <inputs dir>: written by rule_swap_inputs.py. <pairs.json>: artifacts/rule_swap/simcoconut/pairs.json.
# Reads the model's eval_command.txt for its exact flags and data order (start-last or start-first), answers the shared
# original + edited questions, scores them with the statistics of rule_swap.py, and writes <out dir>/{preds,summary}.json.
# limit > 0 = smoke test on the first <limit> questions (predictions only, no scoring).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BASE="${LRM_WORKSPACE:-$(cd "$REPO/.." && pwd)}"
SRC="$(cd "$1" && pwd)"; IND="$(cd "$2" && pwd)"; PAIRS="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
mkdir -p "$4"; OUT="$(cd "$4" && pwd)"; LIMIT="${5:-0}"
CK="$(ls -d "$SRC"/checkpoint-* | head -1)"
CMD="$(cat "$SRC/eval_command.txt")"
if [[ "$CMD" == *startlast* ]]; then IN="$IND/startlast.json"; else IN="$IND/startfirst.json"; fi
FLAGS="$(sed -E 's/.*--output_dir/--output_dir/; s/ --bf16//' <<<"$CMD")"
PRED="$OUT/preds.json"; [[ "$LIMIT" != 0 ]] && PRED="$OUT/smoke_preds.json"
echo "model $(basename "$SRC") | checkpoint $(basename "$CK") | input $(basename "$IN")"
cd "$BASE/codi"
# shellcheck disable=SC2086
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 .venv/bin/python "$HERE/rule_swap_codi_predict.py" \
  --in_json "$IN" --out_json "$PRED" --limit "$LIMIT" --device "${DEVICE:-mps}" $FLAGS --ckpt_dir "$CK"
[[ "$LIMIT" != 0 ]] && exit 0
.venv/bin/python "$HERE/rule_swap_score.py" "$(basename "$SRC")" "$PRED" "$PAIRS" "$OUT" | tee "$OUT/table.txt"
