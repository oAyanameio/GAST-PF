#!/usr/bin/env bash
# 等待 clean 剩余场景（ZARA1/ZARA2）训练+评估完成，自动刷新 README 对比表并推送。
set -u
REPO=/home/lbh/GAST-PF
OUT=$REPO/outputs/formal_gast_seed2024_gpu2/clean
PY=/home/lbh/.conda/envs/DeMo/bin/python
LOG=$OUT/logs/auto_update.log
mkdir -p "$(dirname "$LOG")"

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "auto-updater started; waiting for ZARA1 and ZARA2 eval"

for i in $(seq 1 720); do
  z1=$(ls $OUT/GAST_ZARA1_clean_seed2024_uni/eval/*/*/results.json 2>/dev/null | head -1)
  z2=$(ls $OUT/GAST_ZARA2_clean_seed2024_uni/eval/*/*/results.json 2>/dev/null | head -1)
  if [ -n "$z1" ] && [ -n "$z2" ]; then
    log "both eval results present; refreshing table"
    cd "$REPO" || exit 1
    $PY scripts/结果分析/gen_readme_comparison.py > /tmp/table_auto.md 2>>"$LOG" || { log "generator failed"; exit 1; }
    $PY - <<'PYEOF' >> "$LOG" 2>&1
from pathlib import Path
p = Path('README.md')
s = p.read_text()
new = Path('/tmp/table_auto.md').read_text().strip()
lines = s.split('\n')
start = end = None
for i, l in enumerate(lines):
    if l.startswith('| 场景 | 条件 |'):
        start = i
    if start is not None and l.startswith('| ZARA2 | Hard-impute |'):
        end = i
        break
if start is None or end is None:
    raise SystemExit('table anchors not found')
old = '\n'.join(lines[start:end + 1])
p.write_text(s.replace(old, new, 1))
print('README table updated')
PYEOF
    git add README.md scripts/结果分析/gen_readme_comparison.py >> "$LOG" 2>&1
    git commit -m "docs(results): clean 条件补全，刷新三条件对比表" >> "$LOG" 2>&1
    git -c http.proxy=http://127.0.0.1:10808 -c https.proxy=http://127.0.0.1:10808 push origin main >> "$LOG" 2>&1
    log "push rc=$?"
    log "DONE"
    exit 0
  fi
  sleep 60
done
log "TIMEOUT after 12h"
