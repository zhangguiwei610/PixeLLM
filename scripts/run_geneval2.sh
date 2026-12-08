#!/usr/bin/env bash
# GenEval2 of PixeLLM-T2I on one node: 800 images (geneval2_generate.py) -> official Soft-TIFA (geneval2_score.py).
#   bash scripts/run_geneval2.sh runs/geneval2
#   cat runs/geneval2/score/summary.json
# Environment variables:
#   GENEVAL2      clone of github.com/facebookresearch/GenEval2; cloned at commit a6e82d2 if missing [GenEval2]
#   SCORE_PYTHON  python of the scoring environment (official: transformers 4.57.0) [python]
#   NPROC         GPUs [8];  AR, DECODER  weight directories [weights/PixeLLM-T2I-AR, weights/PixeLLM-T2I-JiT-H]
#   AR_CFG        AR guidance scale [7];  DEC_CFG  decoder guidance scale [5];  SEED  AR seed [0]
set -euo pipefail
OUT=${1:-runs/geneval2}
GENEVAL2=${GENEVAL2:-GenEval2}
SCORE_PYTHON=${SCORE_PYTHON:-python}
NPROC=${NPROC:-8}
AR=${AR:-weights/PixeLLM-T2I-AR}
DECODER=${DECODER:-weights/PixeLLM-T2I-JiT-H}
if [[ ! -f $GENEVAL2/evaluation.py ]]; then
  git clone https://github.com/facebookresearch/GenEval2 "$GENEVAL2"
  git -C "$GENEVAL2" checkout a6e82d2289e8d418f27f0adee77908b07060eea3
fi
torchrun --standalone --nproc_per_node "$NPROC" scripts/geneval2_generate.py --ar "$AR" --decoder "$DECODER" \
  --benchmark "$GENEVAL2/geneval2_data.jsonl" --out "$OUT" --ar_cfg "${AR_CFG:-7}" --dec_cfg "${DEC_CFG:-5}" --seed "${SEED:-0}"
mkdir -p "$OUT/score"
for k in $(seq 0 $((NPROC - 1))); do
  CUDA_VISIBLE_DEVICES=$k "$SCORE_PYTHON" scripts/geneval2_score.py shard --geneval2 "$GENEVAL2" \
    --images "$OUT/image_filepath_data.json" --out "$OUT/score" --shard "$k" --nshard "$NPROC" > "$OUT/score/shard$k.log" 2>&1 &
done
wait
"$SCORE_PYTHON" scripts/geneval2_score.py merge --geneval2 "$GENEVAL2" --images "$OUT/image_filepath_data.json" \
  --out "$OUT/score" --nshard "$NPROC"
