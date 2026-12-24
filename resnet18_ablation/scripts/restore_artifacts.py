"""Restore immutable split; --results also restores recorded predictions in a separate tree."""
import argparse,gzip,hashlib,io,json,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def write_checked(root,target,data,expected):
    path=(root/target).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Unsafe snapshot path')
    if sha(data)!=expected:raise ValueError(f'Checksum mismatch: {target}')
    if path.exists():
        if sha(path.read_bytes())!=expected:raise ValueError(f'Refusing to overwrite changed file: {target}')
        return
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
def restore(destination,results=False):
    source=ROOT/'artifacts';meta=json.loads((source/'manifest.json').read_text())
    for r in meta['split_files']:
        packed=(source/r['file']).read_bytes()
        if sha(packed)!=r['archive_sha256']:raise ValueError('Corrupt compressed manifest')
        b=gzip.decompress(packed)
        if len(b)!=r['bytes']:raise ValueError('Unexpected manifest length')
        write_checked(destination,r['target'],b,r['sha256'])
    if results:
        archive=meta['results_archive'];packed=(source/archive['file']).read_bytes()
        if sha(packed)!=archive['sha256']:raise ValueError('Corrupt results archive')
        expected={r['target']:r for r in meta['recorded_results']};seen=set()
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(packed)),mode='r:') as tar:
            for entry in tar:
                if not entry.isfile() or entry.name not in expected or entry.name in seen:raise ValueError('Unexpected archive member')
                b=tar.extractfile(entry).read();r=expected[entry.name]
                if len(b)!=r['bytes']:raise ValueError('Unexpected snapshot file size')
                write_checked(destination,entry.name,b,r['sha256']);seen.add(entry.name)
        if seen!=set(expected):raise ValueError('Incomplete snapshot')
    return meta
def main():
    p=argparse.ArgumentParser();p.add_argument('--results',action='store_true');p.add_argument('--dest',type=Path,default=ROOT);a=p.parse_args()
    meta=restore(a.dest,a.results)
    print('Restored exact split SHA256:',meta['split_files'][0]['sha256'])
    if a.results:print('Recorded predictions restored under recorded_runs/; weights and raw images are not included')
if __name__=='__main__':main()
