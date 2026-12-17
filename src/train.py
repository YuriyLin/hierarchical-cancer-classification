"""Training / evaluation loop (AMP, AdamW, cosine schedule, label smoothing)."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from .models import CancerNet, count_params

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, loader, return_feats=False):
    model.eval()
    P, Y, YO, FE = [], [], [], []
    for x, y, yo in loader:
        x = x.to(DEV, non_blocking=True)
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            if return_feats:
                f = model.embed(x); logit = model.head_sub(f); FE.append(f.float().cpu())
            else:
                logit, _ = model(x)
        P.append(logit.float().softmax(1).cpu()); Y.append(y); YO.append(yo)
    out = dict(prob=torch.cat(P).numpy(), y=torch.cat(Y).numpy(), y_organ=torch.cat(YO).numpy())
    if return_feats:
        out["feats"] = torch.cat(FE).numpy()
    return out


def metrics(prob, y, y_organ, sub2organ):
    pred = prob.argmax(1)
    return dict(
        acc=float(accuracy_score(y, pred)),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro")),
        organ_acc=float((sub2organ[pred] == y_organ).mean()),
        top5=float(np.mean([yy in np.argsort(-p)[:5] for p, yy in zip(prob, y)])),
    )


def train_model(name, arch, loaders, n_sub, n_organ, sub2organ, out_dir, epochs=5, lr=3e-4,
                wd=0.05, hierarchical=False, organ_w=0.5, label_smoothing=0.1, pretrained=True,
                max_minutes=None):
    os.makedirs(out_dir, exist_ok=True)
    model = CancerNet(arch, n_sub, n_organ, hierarchical, pretrained).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * len(loaders.train)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    hist, best, t0 = [], -1, time.time()
    for ep in range(epochs):
        model.train(); tl, n = 0.0, 0
        for x, y, yo in loaders.train:
            x, y, yo = x.to(DEV, non_blocking=True), y.to(DEV), yo.to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                ls, lo = model(x)
                loss = ce(ls, y)
                if hierarchical:
                    loss = loss + organ_w * ce(lo, yo)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(x); n += len(x)
        v = predict(model, loaders.val)
        m = metrics(v["prob"], v["y"], v["y_organ"], sub2organ)
        m.update(epoch=ep + 1, train_loss=tl / n, val_loss=float(F.nll_loss(
            torch.log(torch.as_tensor(v["prob"]) + 1e-8), torch.as_tensor(v["y"])).item()),
            minutes=(time.time() - t0) / 60)
        hist.append(m); print(f"[{name}] ep{ep+1} " + " ".join(f"{k}={v:.4f}" for k, v in m.items()), flush=True)
        if m["macro_f1"] > best:
            best = m["macro_f1"]; torch.save(model.state_dict(), f"{out_dir}/{name}.pt")
        if max_minutes and (time.time() - t0) / 60 > max_minutes:
            print(f"[{name}] time budget reached, stopping"); break
    model.load_state_dict(torch.load(f"{out_dir}/{name}.pt", map_location=DEV))
    # inference speed
    x = next(iter(loaders.test))[0][:32].to(DEV); model.eval()
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for _ in range(3): model(x)
        if DEV == "cuda": torch.cuda.synchronize()
        t = time.time(); model(x)
        if DEV == "cuda": torch.cuda.synchronize()
    info = dict(name=name, arch=arch, hierarchical=hierarchical, params_M=count_params(model),
                ms_per_img=(time.time() - t) / 32 * 1000, train_minutes=(time.time() - t0) / 60)
    json.dump(dict(info=info, history=hist), open(f"{out_dir}/{name}_history.json", "w"), indent=1)
    return model, hist, info
