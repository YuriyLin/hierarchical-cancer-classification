"""Create a measured plan; run A/B/C only within the authorized six-hour estimate.

Run after the complete C one-epoch benchmark. Status/logs survive app disconnects.
The formal queue never evaluates the test set.
"""
import argparse
from datetime import datetime,timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');a=p.parse_args()
    benchmark=Path('runs/full_benchmark_C')
    config=json.loads((benchmark/'config.json').read_text())
    history=json.loads((benchmark/'history.json').read_text())
    split=json.loads(Path('reports/full/split_summary.json').read_text())
    if config['smoke'] or config['experiment']!='C' or len(history)!=1:
        raise ValueError('Expected one complete C benchmark epoch')
    h=history[0]
    if h['train']['samples']!=split['totals']['train'] or h['val']['samples']!=split['totals']['val']:
        raise ValueError('Benchmark did not cover the complete train and validation partitions')
    epoch=h['seconds']
    profiles_path=Path('reports/full/profiles_ab.json')
    profiles=json.loads(profiles_path.read_text()) if profiles_path.exists() else None
    if profiles and profiles['manifest_sha256']!=config['manifest_sha256']:
        raise ValueError('Timing profile/manifest mismatch')
    per_epoch={exp:profiles['profiles'][exp]['estimated_full_train_seconds']+h['val_seconds'] if profiles else epoch for exp in ['A','B']}
    per_epoch['C']=epoch
    # Each train command also reloads data integrity and evaluates best validation again.
    estimates={n:(n*sum(per_epoch.values())+3*(h['val_seconds']+90))*1.30 for n in [10,5,3]}
    eligible=[n for n in [10,5,3] if estimates[n]<=21600]
    epochs=eligible[0] if eligible else 3
    seconds=estimates[epochs]
    now=datetime.now(ZoneInfo('Asia/Taipei'))
    plan={'created_at':now.isoformat(),'benchmark_experiment':'C','measured_epoch_seconds':epoch,
          'measured_train_seconds':h['train_seconds'],'measured_val_seconds':h['val_seconds'],
          'train_images_per_second':h['train_images_per_second'],'epochs_per_experiment':epochs,
          'per_experiment_epoch_seconds':per_epoch,'candidate_estimated_seconds':estimates,
          'order':['A','B','C'],'estimated_total_seconds_with_30_percent_margin':seconds,
          'estimated_finish':(now+timedelta(seconds=seconds)).isoformat(),
          'automatic_run_authorized_if_estimate_within_seconds':21600,'estimate_within_budget':seconds<=21600,
          'manifest_sha256':config['manifest_sha256'],'test_evaluation':'not run during training or selection',
          'limitations':['C is measured for a full epoch; A/B full epoch times extrapolated from 200-batch probes if available.',
                         'Thermal throttling and other applications can change wall time.',
                         'Image-derived groups do not establish patient-independent evaluation.'],
          'settings':{k:config[k] for k in ['device','seed','batch_size','workers','head_lr','backbone_lr']},
          'epoch_policy':'Same epochs for all experiments; largest of 10, 5, 3 fitting six hours including 30% margin.'}
    report=Path('reports/full/experiment_plan.json');report.write_text(json.dumps(plan,indent=2))
    print(json.dumps(plan,indent=2),flush=True)
    if not a.run or seconds>21600:return
    env=os.environ.copy()
    env.update(PYTHONPATH=str(Path('src').resolve()),TORCH_HOME=str(Path('.cache/torch').resolve()),
               MPLCONFIGDIR=str(Path('.cache/matplotlib').resolve()))
    state_path=Path('reports/full/formal_status.json')
    state={'started_at':now.isoformat(),'plan':str(report),'state':'running','completed':[]}
    def save():state_path.write_text(json.dumps(state,indent=2))
    save();start=time.monotonic()
    for exp in ['A','B','C']:
        state['current_experiment']=exp;save()
        cmd=[sys.executable,'-m','multicancer.train','train','--root','data/full','--manifest','data/full_manifest.json',
             '--experiment',exp,'--epochs',str(epochs),'--out',f'runs/formal_{exp}']
        log=Path(f'reports/full/formal_{exp}.log')
        state['current_log']=str(log);save()
        try:
            remaining=21600-(time.monotonic()-start)
            if remaining<=0:raise TimeoutError('Six-hour formal execution budget exhausted')
            with log.open('w') as f:
                subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=remaining)
            state['completed'].append(exp);state['elapsed_seconds']=time.monotonic()-start;save()
            print(f'Formal {exp} completed',flush=True)
        except Exception as e:
            state.update(state='failed',error=str(e),elapsed_seconds=time.monotonic()-start);save();raise
    state.update(state='completed',finished_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),elapsed_seconds=time.monotonic()-start)
    save()
    summary={exp:{'validation':json.loads(Path(f'runs/formal_{exp}/metrics_val.json').read_text()),
                  'epochs':json.loads(Path(f'runs/formal_{exp}/history.json').read_text())} for exp in ['A','B','C']}
    Path('reports/full/formal_results.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
