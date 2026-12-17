#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
exec 9>"$here/execution.lock"
flock -n 9
main_py="$HOME/miniconda3/envs/zcy/bin/python"
mp_py=experiments/rgb_suite_2026_11_24/env_mediapipe/bin/python
step() {
    squeue -u "$USER"
    local jid
    jid=$(squeue -h -u "$USER" -t RUNNING -p Students -o "%i" | head -1)
    test -n "$jid"
    srun --jobid="$jid" --overlap -n1 -c4 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOG_minloglevel=2 "$@"
}
if [ ! -f "$here/mediapipe_complexity_audit.json" ]; then
    step "$mp_py" -u "$here/extract.py"
fi
for phase in 1 2 3; do
    step "$main_py" -u "$here/run_phases.py" "$phase"
done
PYTHONDONTWRITEBYTECODE=1 "$main_py" "$here/report.py"
