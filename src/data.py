"""Dataset indexing, splitting and PyTorch loaders for the Kaggle Multi-Cancer dataset.

Expected layout (Kaggle: obulisainaren/multi-cancer). The folder depth may differ
between dataset versions, so we glob recursively and infer:
    subtype = parent folder name   (26 classes, e.g. "lung_aca")
    organ   = grand-parent folder  (8 classes, e.g. "Lung and Colon Cancer")
"""
from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_index(root: str) -> pd.DataFrame:
    """Walk `root` and return a DataFrame with path / subtype / organ / ids."""
    paths = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
             if p.lower().endswith(IMG_EXT)]
    if not paths:
        raise FileNotFoundError(f"No images found under {root}")
    df = pd.DataFrame({"path": sorted(paths)})
    df["subtype"] = df.path.map(lambda p: os.path.basename(os.path.dirname(p)))
    df["organ"] = df.path.map(lambda p: os.path.basename(os.path.dirname(os.path.dirname(p))))
    subtypes = sorted(df.subtype.unique())
    organs = sorted(df.organ.unique())
    df["y"] = df.subtype.map({s: i for i, s in enumerate(subtypes)})
    df["y_organ"] = df.organ.map({o: i for i, o in enumerate(organs)})
    return df


def class_names(df: pd.DataFrame):
    subtypes = sorted(df.subtype.unique())
    organs = sorted(df.organ.unique())
    sub2organ = (df.drop_duplicates("subtype").set_index("subtype").y_organ
                 .reindex(subtypes).to_numpy())
    return subtypes, organs, sub2organ


def random_split(df, n_train, n_val, n_test, seed=42, groups=None):
    """Per-class split. If `groups` (array aligned with df) is given, whole
    near-duplicate groups go to one side only (leakage-free split)."""
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for _, g in df.groupby("subtype"):
        idx = g.index.to_numpy()
        if groups is None:
            idx = rng.permutation(idx)
            te, va, tr = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
            tr = tr[:n_train] if n_train else tr
        else:
            gid = groups[idx]
            uniq = rng.permutation(np.unique(gid))
            te, va, tr, c_te, c_va = [], [], [], 0, 0
            for u in uniq:  # greedily fill test, then val, then train
                members = idx[gid == u]
                if c_te < n_test:
                    te.extend(members); c_te += len(members)
                elif c_va < n_val:
                    va.extend(members); c_va += len(members)
                else:
                    tr.extend(members)
            tr = np.array(tr); tr = rng.permutation(tr)[:n_train] if n_train else tr
        parts["train"].append(tr); parts["val"].append(np.asarray(va)); parts["test"].append(np.asarray(te))
    out = {k: df.loc[np.concatenate(v).astype(int)].reset_index(drop=True) for k, v in parts.items()}
    return out


def get_transforms(img_size=224, train=True):
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(90)], p=0.3),
            T.ColorJitter(0.15, 0.15, 0.1, 0.02),
            T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class CancerDS(Dataset):
    def __init__(self, df, tfm):
        self.p, self.y, self.yo, self.tfm = df.path.values, df.y.values, df.y_organ.values, tfm

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = Image.open(self.p[i]).convert("RGB")
        return self.tfm(img), int(self.y[i]), int(self.yo[i])


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader


def make_loaders(splits, img_size=224, bs=64, workers=4):
    kw = dict(batch_size=bs, num_workers=workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=workers > 0)
    return Loaders(
        DataLoader(CancerDS(splits["train"], get_transforms(img_size, True)), shuffle=True, drop_last=True, **kw),
        DataLoader(CancerDS(splits["val"], get_transforms(img_size, False)), shuffle=False, **kw),
        DataLoader(CancerDS(splits["test"], get_transforms(img_size, False)), shuffle=False, **kw))
