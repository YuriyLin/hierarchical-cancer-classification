"""Fetch a deterministic real-image subset from Kaggle v3 via ZIP byte ranges.

No credentials or full archive required. Public access may change; no auth bypass.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import time
import urllib.request
import zipfile
import zlib

API = 'https://www.kaggle.com/api/v1/datasets/download/obulisainaren/multi-cancer?datasetVersionNumber=3'


class RemoteZip(io.RawIOBase):
    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(API, headers={'Range': 'bytes=0-0'}), timeout=60) as r:
            if r.status != 206:
                raise RuntimeError('Range download unavailable; use the Kaggle download UI.')
            self.url = r.url
            self.size = int(r.headers['Content-Range'].split('/')[-1])
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def fetch(self, start, size):
        if not size:
            return b''
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{start+size-1}'})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise RuntimeError('Server ignored Range')
                    value = r.read()
                if len(value) != size:
                    raise RuntimeError('Truncated range')
                return value
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def read(self, size=-1):
        size = self.size-self.pos if size < 0 else min(size, self.size-self.pos)
        value = self.fetch(self.pos, size)
        self.pos += size
        return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('data/sample'))
    p.add_argument('--per-class', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    remote = RemoteZip()
    with zipfile.ZipFile(remote) as z:
        groups = {}
        for f in z.infolist():
            if Path(f.filename).suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                groups.setdefault(str(Path(f.filename).parent), []).append(f)
    if len(groups) != 26:
        raise RuntimeError(f'Expected 26 leaf classes, got {len(groups)}')
    rng = random.Random(args.seed)
    selected = [f for key in sorted(groups) for f in rng.sample(sorted(groups[key], key=lambda f:f.filename), args.per_class)]
    print(f'Archive: {remote.size:,} bytes; {len(groups)} classes; fetching {len(selected)} images', flush=True)

    def download(f):
        out = args.out / Path(f.filename)
        if not out.resolve().is_relative_to(args.out.resolve()):
            raise RuntimeError('Unsafe archive path')
        if not out.exists():
            # Local header is small; include extra-field room in this single request.
            raw = remote.fetch(f.header_offset, min(f.compress_size + 4096, remote.size-f.header_offset))
            if raw[:4] != b'PK\x03\x04':
                raise RuntimeError('Invalid ZIP local header')
            n, e = struct.unpack_from('<HH', raw, 26)
            start = 30+n+e
            if start+f.compress_size > len(raw):
                raw = remote.fetch(f.header_offset, start+f.compress_size)
            compressed = raw[start:start+f.compress_size]
            if f.compress_type not in {zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED}:
                raise RuntimeError('Unsupported ZIP compression')
            data = zlib.decompress(compressed, -15) if f.compress_type == zipfile.ZIP_DEFLATED else compressed
            if len(data) != f.file_size or zlib.crc32(data) != f.CRC:
                raise RuntimeError('ZIP integrity failure')
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        return {'path': str(out.relative_to(args.out)), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(download, selected))
    (args.out / 'download.json').write_text(json.dumps({'dataset': API, 'version': 3, 'seed': args.seed,
        'per_class': args.per_class, 'archive_image_counts': {k:len(v) for k,v in groups.items()}, 'files': records}, indent=2))
    print(f'Done: {len(records)} verified real images in {args.out}', flush=True)


if __name__ == '__main__':
    main()
