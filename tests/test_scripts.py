"""Shell scripts: valid bash, and the shared GPU helpers run commands in order when GPUS is empty."""
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_scripts_parse_and_gpu_helpers_run_in_order(tmp_path):
    for f in sorted(SCRIPTS.glob("*.sh")):
        subprocess.run(["bash", "-n", str(f)], check=True)
    code = f"""set -euo pipefail
OUT={tmp_path}
sr() {{ echo "$(gpu_env)|$(gpu_tp)|$*"; }}
source {SCRIPTS / 'gpu_jobs.sh'}
on_gpu a echo one
on_gpu b sr two
wait_gpus
MODEL_GPUS=0,1
sr closed-book
TEACHER_GPUS=0,1,2,3
teacher --set x=1 run
sr after-teacher
GPUS="2,3 4"
on_gpu c sr three
wait_gpus
cat $OUT/logs/c.log
"""
    out = subprocess.run(["bash", "-c", code], check=True, capture_output=True, text=True).stdout.split("\n")
    assert out[:2] == ["one", "||two"]
    assert out[2] == "env CUDA_VISIBLE_DEVICES=0,1|--set model.tensor_parallel_size=2|closed-book"
    assert out[3] == "env CUDA_VISIBLE_DEVICES=0,1,2,3|--set model.tensor_parallel_size=4|--set x=1 run"
    assert out[4].startswith("env CUDA_VISIBLE_DEVICES=0,1|")                 # teacher cards not kept after
    assert out[5].startswith(">> c → card 2,3")
    assert out[6] == "env CUDA_VISIBLE_DEVICES=2,3|--set model.tensor_parallel_size=2|three"
