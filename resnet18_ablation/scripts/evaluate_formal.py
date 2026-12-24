"""Freeze validation selection, then evaluate each best checkpoint on fixed test."""
from datetime import datetime
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import torch
from multicancer.data import digest,validate


def main():
    p=argparse.ArgumentParser();p.add_argument('--report-dir',type=Path,default=Path('reports/final'));p.add_argument('--device',choices=['auto','cuda','mps','cpu'],default='auto');args=p.parse_args()
    out=args.report_dir;out.mkdir(parents=True,exist_ok=True)
    selection_path=out/'selection_before_test.json'
    if selection_path.exists():raise ValueError('Selection already frozen; inspect existing results before rerunning')
    state=json.loads(Path('reports/full/formal_status.json').read_text())
    if state['state']!='completed' or state['completed']!=['A','B','C']:
        raise ValueError('Formal training incomplete')
    manifest_path=Path('data/full_manifest.json')
    manifest=json.loads(manifest_path.read_text());validate(manifest)
    sha=digest(manifest_path);records=[]
    for exp in ['A','B','C']:
        run=Path(f'runs/formal_{exp}');history=json.loads((run/'history.json').read_text())
        val=json.loads((run/'metrics_val.json').read_text())
        checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        best=max(history,key=lambda h:h['val']['macro_f1'])
        if len(history)!=5 or checkpoint['epoch']!=best['epoch']:raise ValueError('Incorrect best epoch')
        if checkpoint['config']['smoke'] or checkpoint['classes']!=manifest['classes'] or checkpoint['config']['manifest_sha256']!=sha:
            raise ValueError('Checkpoint/manifest mismatch')
        if abs(val['macro_f1']-best['val']['macro_f1'])>1e-10:raise ValueError('Best validation mismatch')
        if not all(math.isfinite(h[s]['loss']) for h in history for s in ['train','val']):raise ValueError('Nonfinite training loss')
        if Path(f'runs/final_test_{exp}').exists():raise ValueError('Test outputs already exist')
        records.append({'experiment':exp,'checkpoint':str(run/'best.pt'),'checkpoint_sha256':digest(run/'best.pt'),
                        'best_epoch':checkpoint['epoch'],'validation':val,
                        'epoch_train_val_seconds':sum(h['seconds'] for h in history)})
    chosen=max(records,key=lambda r:r['validation']['macro_f1'])['experiment']
    selection={'frozen_at':datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),'selection_metric':'validation Macro-F1',
               'selected_experiment_before_test':chosen,'manifest_sha256':sha,
               'test_images':sum(r['split']=='test' for r in manifest['records']),'checkpoints':records,
               'policy':'Evaluate all three fixed models once for comparison; no test-driven tuning or reselection.'}
    selection_path.write_text(json.dumps(selection,indent=2));del checkpoint,manifest
    env=os.environ.copy();env.update(PYTHONPATH=str(Path('src').resolve()),MPLCONFIGDIR=str(Path('.cache/matplotlib').resolve()))
    status=out/'evaluation_status.json'
    progress={'state':'running','completed':[],'manifest_sha256':sha}
    for record in records:
        exp=record['experiment'];progress['current_experiment']=exp;status.write_text(json.dumps(progress,indent=2))
        try:
            with (out/f'test_{exp}.log').open('w') as log:
                subprocess.run([sys.executable,'-m','multicancer.train','evaluate','--root','data/full','--manifest',str(manifest_path),
                    '--checkpoint',record['checkpoint'],'--out',f'runs/final_test_{exp}','--device',args.device],
                    check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
            progress['completed'].append(exp);print(f'Test {exp} completed',flush=True)
        except Exception as e:
            progress.update(state='failed',error=str(e));status.write_text(json.dumps(progress,indent=2));raise
    progress.update(state='completed',finished_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat())
    status.write_text(json.dumps(progress,indent=2))


if __name__=='__main__':main()
