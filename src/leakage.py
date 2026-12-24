"""Near-duplicate audit.

The Kaggle Multi-Cancer set was balanced to 5,000 images/class by augmenting
smaller source datasets (rotations, flips, ...). A random split can therefore
put an image in train and its rotated copy in test -> optimistic accuracy.

We compute a rotation/flip-invariant perceptual hash (pHash over the 8 dihedral
variants, keep the minimum), link images whose hashes differ by <= `thr` bits
(within the same subtype), and union them into groups. The groups are then used
for a near-duplicate-aware split (data.random_split(groups=...)).
Note: pHash misses crop/zoom augmentation, so the duplicate rate is a lower bound.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.fft import dctn

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _phash_bits(a):
    d = dctn(a, norm="ortho")[:8, :8]
    return (d > np.median(d)).flatten()


def dihedral_phash(path: str) -> np.uint64:
    a = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)
    best = None
    for k in range(4):
        r = np.rot90(a, k)
        for v in (r, r[:, ::-1]):
            h = np.packbits(_phash_bits(v)).view(">u8")[0]
            best = h if best is None or h < best else best
    return np.uint64(best)


def hash_all(paths, workers=4, chunksize=256):
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(dihedral_phash, paths, chunksize=chunksize)), dtype=np.uint64)


def _hamming(a: np.ndarray, b: np.ndarray):
    x = np.bitwise_xor(a[:, None], b[None, :]).view(np.uint8).reshape(len(a), len(b), 8)
    return _POP[x].sum(-1)


class _UF:
    def __init__(self, n): self.p = np.arange(n)
    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]; i = self.p[i]
        return i
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[rb] = ra


def duplicate_groups(df, hashes, thr=6, block=1024):
    """Return group id per row (aligned with df) linking near-duplicates within subtype."""
    uf = _UF(len(df))
    for _, g in df.groupby("subtype"):
        idx = g.index.to_numpy(); h = hashes[idx]
        for s in range(0, len(idx), block):
            d = _hamming(h[s:s + block], h)
            ii, jj = np.nonzero(d <= thr)
            for i, j in zip(ii + s, jj):
                if i < j: uf.union(idx[i], idx[j])
    return np.array([uf.find(i) for i in range(len(df))])


def cross_split_leak_rate(train_df, test_df, hashes_by_path, thr=6):
    """Fraction of test images that have a near-duplicate in train (same subtype)."""
    leaks = 0
    for s, gt in test_df.groupby("subtype"):
        tr = train_df[train_df.subtype == s]
        if len(tr) == 0: continue
        ht = np.array([hashes_by_path[p] for p in gt.path], dtype=np.uint64)
        hr = np.array([hashes_by_path[p] for p in tr.path], dtype=np.uint64)
        for s0 in range(0, len(ht), 512):
            leaks += int((_hamming(ht[s0:s0 + 512], hr).min(1) <= thr).sum())
    return leaks / len(test_df)
