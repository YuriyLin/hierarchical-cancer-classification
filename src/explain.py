"""Figures: training curves, confusion matrix, Grad-CAM, t-SNE, leakage examples."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

from .data import MEAN, STD, get_transforms
from .train import DEV

plt.rcParams.update({"figure.dpi": 150, "font.size": 9})


def plot_curves(histories: dict, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, h in histories.items():
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["train_loss"] for r in h], label=n)
        ax[1].plot(ep, [r["macro_f1"] for r in h], marker="o", label=n)
    ax[0].set(title="Training loss", xlabel="epoch"); ax[1].set(title="Validation macro-F1", xlabel="epoch")
    ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_confusion(y, pred, names, path, title="Confusion matrix (test)"):
    cm = confusion_matrix(y, pred, labels=range(len(names)), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=7); ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j] >= 0.01 and i != j:
                ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=5, color="red")
    ax.set(title=title, xlabel="Predicted", ylabel="True"); fig.colorbar(im, fraction=0.04)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return cm


def top_confusions(cm, names, k=8):
    c = cm.copy(); np.fill_diagonal(c, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-c.ravel()), c.shape))[0][:k]
    return [(names[i], names[j], float(c[i, j])) for i, j in idx if c[i, j] > 0]


def gradcam(model, x):
    """Grad-CAM on the last spatial feature map of any timm backbone."""
    model.eval()
    fm = model.feature_map(x).detach().requires_grad_(True)
    logits = model.head_from_map(fm)
    cls = logits.argmax(1)
    logits.gather(1, cls[:, None]).sum().backward()
    w = fm.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * fm).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin((1, 2), keepdim=True)
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy(), cls.cpu().numpy()


def plot_gradcam(model, test_df, names, path, per_class=1, img_size=224, seed=0):
    rows = test_df.groupby("subtype").sample(per_class, random_state=seed)
    tfm = get_transforms(img_size, False)
    x = torch.stack([tfm(Image.open(p).convert("RGB")) for p in rows.path]).to(DEV)
    cams, preds = [], []
    for s in range(0, len(x), 16):
        c, p = gradcam(model, x[s:s + 16]); cams.append(c); preds.append(p)
    cams, preds = np.concatenate(cams), np.concatenate(preds)
    img = (x.cpu().permute(0, 2, 3, 1).numpy() * STD + MEAN).clip(0, 1)
    n = len(rows); cols = 7; r = int(np.ceil(n / cols))
    fig, axes = plt.subplots(r, cols, figsize=(cols * 1.9, r * 2.1))
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= n: continue
        ax.imshow(img[i]); ax.imshow(cams[i], cmap="jet", alpha=0.4)
        ok = preds[i] == rows.y.values[i]
        ax.set_title(f"{rows.subtype.values[i]}\npred: {names[preds[i]]}", fontsize=6, color="green" if ok else "red")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_tsne(feats, y_organ, organ_names, path, n=3000, seed=0):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(feats))[:n]
    z = TSNE(2, init="pca", perplexity=min(30, len(idx) - 1), random_state=seed).fit_transform(feats[idx])
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, o in enumerate(organ_names):
        m = y_organ[idx] == k
        ax.scatter(z[m, 0], z[m, 1], s=3, label=o)
    ax.legend(markerscale=4, fontsize=7); ax.set(title="t-SNE of learned features (colour = organ)", xticks=[], yticks=[])
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_samples(df, path, seed=0):
    rows = df.groupby("subtype").sample(1, random_state=seed)
    cols = 7; r = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(r, cols, figsize=(cols * 1.9, r * 2.0))
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i < len(rows):
            ax.imshow(Image.open(rows.path.values[i]).convert("RGB")); ax.set_title(rows.subtype.values[i], fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_duplicate_examples(df, groups, path, k=6):
    sizes = np.bincount(groups, minlength=len(df))
    big = np.argsort(-sizes)[:k]
    fig, axes = plt.subplots(k, 4, figsize=(7, k * 1.8))
    for r, gid in enumerate(big):
        members = df.path.values[groups == gid][:4]
        for c in range(4):
            ax = axes[r, c]; ax.axis("off")
            if c < len(members):
                ax.imshow(Image.open(members[c]).convert("RGB"))
                if c == 0: ax.set_title(f"{df.subtype.values[groups == gid][0]} (group of {sizes[gid]})", fontsize=7, loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
