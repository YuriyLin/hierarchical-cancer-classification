"""Package the exact split and recorded predictions; never package images or weights."""
import gzip,hashlib,io,json,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    out=ROOT/'artifacts';out.mkdir(exist_ok=True);info={'version':1,'split_files':[],'recorded_results':[]}
    for name in ['full_manifest','sample_manifest']:
        source=f'data/{name}.json';b=(ROOT/source).read_bytes();packed=gzip.compress(b,compresslevel=6,mtime=0)
        file=name+'.json.gz';(out/file).write_bytes(packed)
        info['split_files'].append({'file':file,'target':source,'sha256':sha(b),'bytes':len(b),'archive_sha256':sha(packed)})
    sources=[]
    for e in 'ABC':
        sources += [(f'runs/formal_{e}/{n}',f'recorded_runs/formal_{e}/{n}') for n in ['config.json','classes.json','history.json','metrics_val.json','predictions.csv','confusion_matrix.csv','classification_report.json']]
        sources += [(f'runs/final_test_{e}/{n}',f'recorded_runs/final_test_{e}/{n}') for n in ['metrics.json','predictions.csv','confusion_matrix.csv','classification_report.json']]
    sources.append(('reports/full/formal_status.json','recorded_runs/training_status.json'))
    sources.append(('reports/final/evaluation_status.json','recorded_runs/evaluation_status.json'))
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w') as tar:
        for source,target in sources:
            b=(ROOT/source).read_bytes();entry=tarfile.TarInfo(target);entry.size=len(b);entry.mtime=0;entry.mode=0o644
            tar.addfile(entry,io.BytesIO(b));info['recorded_results'].append({'target':target,'sha256':sha(b),'bytes':len(b)})
    packed=gzip.compress(buffer.getvalue(),compresslevel=6,mtime=0)
    (out/'recorded_results.tar.gz').write_bytes(packed)
    info['results_archive']={'file':'recorded_results.tar.gz','sha256':sha(packed),'bytes':len(packed)}
    info['excluded']=['dataset images','model checkpoint binaries','virtual environments','credentials']
    (out/'manifest.json').write_text(json.dumps(info,indent=2))
    print('Frozen exact manifests and',len(sources),'recorded files; no images or checkpoints')
if __name__=='__main__':main()
