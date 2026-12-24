"""Print local queue status without touching training or the test set."""
from collections import deque
import json
from pathlib import Path


for name in ['queue_status','formal_status','experiment_plan']:
    path=Path(f'reports/full/{name}.json')
    if path.exists():
        x=json.loads(path.read_text())
        if name=='experiment_plan':
            print(f'Epochs per experiment: {x["epochs_per_experiment"]}; estimated total {x["estimated_total_seconds_with_30_percent_margin"]/3600:.2f} h')
        else:print(name,json.dumps(x,ensure_ascii=False))
for exp in ['A','B','C']:
    path=Path(f'runs/formal_{exp}/history.json')
    if path.exists():
        h=json.loads(path.read_text());last=h[-1]
        best=max(h,key=lambda r:r['val']['macro_f1'])
        print(f'{exp}: {len(h)} epochs completed; last validation accuracy={last["val"]["accuracy"]:.4f}, Macro-F1={last["val"]["macro_f1"]:.4f}; best epoch={best["epoch"]}, best validation Macro-F1={best["val"]["macro_f1"]:.4f}')
    log=Path(f'reports/full/formal_{exp}.log')
    if log.exists():
        with log.open() as f:
            for line in deque(f,maxlen=1):print(f'{exp} latest: {line.strip()}')
results=Path('reports/reproduced/results.json')
if not results.exists():results=Path('reports/final/results.json')
if results.exists():
    print('Published reference test results:' if 'final' in results.parts else 'Current reproduction test results:')
    for r in json.loads(results.read_text())['comparison']:
        print(f'{r["experiment"]} fixed test: accuracy={r["test_accuracy"]:.4f}, Macro-F1={r["test_macro_f1"]:.4f}, errors={r["test_errors"]}')
