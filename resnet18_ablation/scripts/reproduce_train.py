"""Run the reported fixed five-epoch experiment, without machine-time adaptation."""
import argparse
from datetime import datetime
import json,os
from pathlib import Path
import subprocess,sys,time
from zoneinfo import ZoneInfo

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['auto','cuda','mps','cpu'],default='auto');args=p.parse_args()
    if any(Path(f'runs/formal_{e}').exists() for e in 'ABC'):
        raise ValueError('Formal run directories exist; use a fresh checkout for retraining')
    env=os.environ.copy();env.update(PYTHONPATH=str(Path('src').resolve()),TORCH_HOME=str(Path('.cache/torch').resolve()),MPLCONFIGDIR=str(Path('.cache/matplotlib').resolve()))
    out=Path('reports/full');out.mkdir(parents=True,exist_ok=True)
    status=out/'formal_status.json';start=time.monotonic()
    state={'started_at':datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),'state':'running','completed':[],'epochs_per_experiment':5}
    def save():status.write_text(json.dumps(state,indent=2))
    for e in 'ABC':
        state['current_experiment']=e;state['current_log']=str(out/f'formal_{e}.log');save()
        try:
            with (out/f'formal_{e}.log').open('w') as f:
                subprocess.run([sys.executable,'-m','multicancer.train','train','--root','data/full','--manifest','data/full_manifest.json','--experiment',e,'--epochs','5','--device',args.device,'--out',f'runs/formal_{e}'],env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
            state['completed'].append(e);save();print(f'{e} completed',flush=True)
        except Exception as ex:
            state.update(state='failed',error=str(ex));save();raise
    state.update(state='completed',elapsed_seconds=time.monotonic()-start,finished_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat());save()

if __name__=='__main__':main()
