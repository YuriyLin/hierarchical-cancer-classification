"""Resumable parallel byte-range download and CRC-checked safe extraction."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

from download_sample import RemoteZip


def main():
    Path('reports/full').mkdir(parents=True,exist_ok=True)
    archive=Path('data/archive/multi-cancer-v3.zip')
    state_path=archive.with_suffix('.progress.json')
    archive.parent.mkdir(parents=True,exist_ok=True)
    remote=RemoteZip()
    chunk=32*1024*1024
    state=json.loads(state_path.read_text()) if state_path.exists() else {'size':remote.size,'chunk':chunk,'done':list(range(archive.stat().st_size//chunk)) if archive.exists() else []}
    if state['size']!=remote.size or state['chunk']!=chunk:
        raise ValueError('Download state mismatch')
    done=set(state['done'])
    fd=os.open(archive,os.O_RDWR|os.O_CREAT)
    os.ftruncate(fd,remote.size)
    def fetch(i):
        start=i*chunk
        data=remote.fetch(start,min(chunk,remote.size-start))
        offset=0
        while offset<len(data):
            offset+=os.pwrite(fd,data[offset:],start+offset)
        return i
    start=time.monotonic()
    total=(remote.size+chunk-1)//chunk
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(fetch,i) for i in range(total) if i not in done]
        for future in concurrent.futures.as_completed(futures):
            i=future.result()
            done.add(i)
            state['done']=sorted(done)
            tmp=state_path.with_suffix('.tmp');tmp.write_text(json.dumps(state));tmp.replace(state_path)
            if len(done)%8==0 or len(done)==total:
                print(f'Download {len(done)}/{total} chunks; elapsed {time.monotonic()-start:.0f}s',flush=True)
    os.fsync(fd);os.close(fd)
    sha=hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):sha.update(block)
    out=Path('data/full').resolve();out.mkdir(parents=True,exist_ok=True)
    inventory=[]
    with zipfile.ZipFile(archive) as z:
        for i,info in enumerate(z.infolist()):
            dest=(out/info.filename).resolve()
            if not dest.is_relative_to(out):raise ValueError('Unsafe ZIP path')
            if info.is_dir():continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            # Reading to EOF validates CRC. Replace partial files atomically.
            tmp=dest.with_suffix(dest.suffix+'.partial')
            with z.open(info) as src,tmp.open('wb') as dst:
                while block:=src.read(1024*1024):dst.write(block)
            tmp.replace(dest)
            inventory.append({'path':info.filename,'bytes':info.file_size,'crc32':f'{info.CRC:08x}'})
            if (i+1)%10000==0:print(f'Extracted and CRC checked {i+1} entries',flush=True)
    Path('reports/full/download.json').write_text(json.dumps({'dataset':'obulisainaren/multi-cancer','version':3,'archive_bytes':remote.size,'sha256':sha.hexdigest(),'entries':len(inventory),'crc_checked':True},indent=2))
    Path('data/archive/entries.json').write_text(json.dumps(inventory))
    print('Full download and extraction complete',flush=True)


if __name__=='__main__':main()
