#!/bin/zsh
# Full GPU queue for Models 1-3. Launch detached so it survives the terminal session:
#   nohup caffeinate -i -s zsh ml/scripts/run_all.sh > ml/logs/queue.log 2>&1 &!
# Each step logs to ml/logs/<step>.log; a failed step is reported and the queue continues.
cd "$(dirname "$0")/../.." || exit 1
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=ml/.venv/bin/python
step() {  # step <name> <command...>
  local name=$1; shift
  echo "[$(date '+%H:%M:%S')] START $name"
  "$@" > ml/logs/$name.log 2>&1
  local rc=$?
  echo "[$(date '+%H:%M:%S')] END   $name rc=$rc"
  grep -E "^SWEEP|^epoch|^BEST|early stopping|selected|Traceback|Error:" ml/logs/$name.log | tail -12 | sed 's/^/    /'
  return $rc
}

# ---- Model 1: finish sweep (3 configs already done, see sweep_part1.log), then final run
step m1_sweep_part2 $PY -m ml.sentiment.train_transformer --sweep --max-train 15000 --epochs 2 --patience 5 \
  --configs "3e-5:sqrt,5e-5:none,5e-5:sqrt" --sweep-out sweep_results_part2.json
read LR CW <<< $($PY - <<'EOF'
import re
best = None
for f in ["ml/logs/sweep_part1.log", "ml/logs/m1_sweep_part2.log"]:
    for m in re.finditer(r"SWEEP lr=(\S+) cw=(\S+) best val macro-F1=([\d.]+)", open(f).read()):
        r = (float(m.group(3)), m.group(1), m.group(2))
        best = max(best, r) if best else r
print(best[1], best[2])
EOF
)
echo "    Model 1 best sweep config: lr=$LR class_weighting=$CW"
step m1_final_train $PY -m ml.sentiment.train_transformer --lr $LR --class-weighting $CW --epochs 4 --patience 1 --save
step m1_evaluate $PY -m ml.sentiment.evaluate

# ---- Model 2
step m2_train_distilbert $PY -m ml.emotion.train --model distilbert-base-uncased --name distilbert --lr 5e-5 --epochs 4
step m2_train_roberta $PY -m ml.emotion.train --model roberta-base --name roberta --lr 3e-5 --epochs 4
step m2_evaluate $PY -m ml.emotion.evaluate

# ---- Model 3
step m3_train_distilbert $PY -m ml.intent.train --model distilbert-base-uncased --name distilbert --lr 5e-5 --epochs 3
step m3_train_roberta $PY -m ml.intent.train --model roberta-base --name roberta --lr 3e-5 --epochs 3
step m3_evaluate $PY -m ml.intent.evaluate

step tests $PY -m pytest ml/tests -q
tail -5 ml/logs/tests.log | sed 's/^/    /'
echo "[$(date '+%H:%M:%S')] ALL DONE"
