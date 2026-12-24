"""Continue the current benchmark into profiles and the authorized formal queue."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


def main():
    status=Path('reports/full/queue_status.json')
    def save(stage,**extra):
        status.write_text(json.dumps({'stage':stage,'updated_at':datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),**extra},indent=2))
    env=os.environ.copy()
    env.update(PYTHONPATH=str(Path('src').resolve()),TORCH_HOME=str(Path('.cache/torch').resolve()),
               MPLCONFIGDIR=str(Path('.cache/matplotlib').resolve()))
    try:
        save('waiting_for_complete_benchmark')
        start=time.monotonic()
        while not Path('runs/full_benchmark_C/learning_curves.png').exists():
            if time.monotonic()-start>7200:raise TimeoutError('Benchmark completion not observed within two hours')
            time.sleep(5)
        save('profiling_A_B')
        subprocess.run([sys.executable,'scripts/profile_ab.py'],check=True,env=env)
        save('planning_and_running_formal')
        subprocess.run([sys.executable,'scripts/plan_and_run.py','--run'],check=True,env=env)
        plan=json.loads(Path('reports/full/experiment_plan.json').read_text())
        save('completed' if plan['estimate_within_budget'] else 'formal_not_started_budget_exceeded')
    except Exception as e:
        save('failed',error=str(e));raise


if __name__=='__main__':main()
