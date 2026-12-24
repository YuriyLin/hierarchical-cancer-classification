"""Organ-first two-stage triage vs. a flat 26-way classifier, on a near-duplicate-aware group split."""
import argparse
import gc
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src import explain, leakage
from src.data import build_index, class_names, make_loaders, random_split, seed_everything
from src.train import predict, train_model

LR = {"swin_tiny_patch4_window7_224": 1e-4, "convnext_tiny": 2e-4}


def relabel(df, col_y, col_o=None):
    d = df.copy()
    d["y"] = d[col_y].values
    d["y_organ"] = d[col_o].values if col_o else 0
    return d


def group_split(df, n_train, n_val, n_test, cache, workers):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        hp = dict(zip(z["paths"], z["hashes"]))
        hashes = np.array([hp[p] for p in df.path], dtype=np.uint64)
    else:
        t = time.time(); hashes = leakage.hash_all(df.path.tolist(), workers=workers)
        np.savez(cache, paths=df.path.values, hashes=hashes); print(f"hashed in {(time.time()-t)/60:.1f} min")
    groups = leakage.duplicate_groups(df, hashes, thr=6)
    return random_split(df, n_train, n_val, n_test, groups=groups)


@torch.no_grad()
def predict_two_heads(model, loader):
    model.eval(); dev = next(model.parameters()).device; PS, PO = [], []
    for x, _, _ in loader:
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            ls, lo = model(x.to(dev, non_blocking=True))
        PS.append(ls.float().softmax(1).cpu()); PO.append(lo.float().softmax(1).cpu())
    return torch.cat(PS).numpy(), torch.cat(PO).numpy()


def organ_marginal(P, s2o, n_org):
    return np.stack([P[:, s2o == o].sum(1) for o in range(n_org)], 1)


def ms_per_img(model, loader):
    x = next(iter(loader))[0][:32].cuda() if torch.cuda.is_available() else next(iter(loader))[0][:32]
    model.eval()
    with torch.no_grad():
        for _ in range(3): model(x)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t = time.time(); model(x)
        if torch.cuda.is_available(): torch.cuda.synchronize()
    return (time.time() - t) / len(x) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--archs", nargs="+", default=["resnet18", "swin_tiny_patch4_window7_224"])
    ap.add_argument("--out", default="outputs_twostage")
    ap.add_argument("--n_train", type=int, default=1500)
    ap.add_argument("--n_val", type=int, default=250)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pretrained", type=int, default=1)
    a = ap.parse_args()
    R, FIG, CK = f"{a.out}/results", f"{a.out}/figures", f"{a.out}/checkpoints"
    for d in (R, FIG, CK): os.makedirs(d, exist_ok=True)
    seed_everything(42); T0 = time.time()

    df = build_index(a.root)
    subs, organs, s2o = class_names(df)
    df["y_local"] = 0
    local_names = {}
    for o_i, o in enumerate(organs):
        members = [s for s in subs if s2o[subs.index(s)] == o_i]
        local_names[o_i] = members
        m = df.organ == o
        df.loc[m, "y_local"] = df.loc[m, "subtype"].map({s: i for i, s in enumerate(members)})
    sp = group_split(df, a.n_train, a.n_val, a.n_test, f"{a.out}/hashes.npz", a.workers)
    for k, v in sp.items(): v[["path", "organ", "subtype"]].to_csv(f"{R}/split_{k}.csv", index=False)
    print({k: len(v) for k, v in sp.items()})
    test = sp["test"]; y, yo = test.y.values, test.y_organ.values
    rows, recalls = [], {}
    pretrained = bool(a.pretrained)

    for arch in a.archs:
        lr = LR.get(arch, 3e-4); tag = arch.split("_")[0]
        L = make_loaders(sp, bs=a.bs, workers=a.workers)
        flat, _, info_f = train_model(f"{tag}_flat", arch, L, len(subs), len(organs), s2o, CK, a.epochs, lr=lr, pretrained=pretrained)
        pf = predict(flat, L.test)["prob"]; ms_f = ms_per_img(flat, L.test); del flat
        mt, _, info_m = train_model(f"{tag}_multitask", arch, L, len(subs), len(organs), s2o, CK, a.epochs, lr=lr,
                                    hierarchical=True, pretrained=pretrained)
        pm, pm_org = predict_two_heads(mt, L.test); ms_m = ms_per_img(mt, L.test); del mt
        del L; gc.collect()  # free persistent DataLoader workers (Windows spawns one process per worker)
        so = {k: relabel(v, "y_organ", "y_organ") for k, v in sp.items()}
        LO = make_loaders(so, bs=a.bs, workers=a.workers)
        router, _, info_o = train_model(f"{tag}_router", arch, LO, len(organs), len(organs), np.arange(len(organs)), CK,
                                        a.epochs, lr=lr, pretrained=pretrained)
        po = predict(router, LO.test)["prob"]; ms_o = ms_per_img(router, LO.test); del router
        del LO; gc.collect()
        p_cond = np.zeros((len(test), len(subs)), dtype=np.float32)
        params, ms_e = info_o["params_M"], []
        full_test = relabel(test, "y_local")
        for o_i, o in enumerate(organs):
            K = len(local_names[o_i]); cols = [subs.index(s) for s in local_names[o_i]]
            se = {k: relabel(v[v.organ == o], "y_local") for k, v in sp.items()}
            LE = make_loaders(se, bs=min(a.bs, len(se["train"]) // 4), workers=a.workers)
            ex, _, info_e = train_model(f"{tag}_expert_{o_i}", arch, LE, K, 1, np.zeros(K, int), CK, a.epochs, lr=lr,
                                        pretrained=pretrained)
            del LE; gc.collect()
            LT = make_loaders(dict(train=se["train"], val=se["val"], test=full_test), bs=a.bs, workers=a.workers)
            p_cond[:, cols] = predict(ex, LT.test)["prob"]
            params += info_e["params_M"]; ms_e.append(ms_per_img(ex, LT.test)); del ex
            del LT; gc.collect()
            torch.cuda.empty_cache()
        org_pred = po.argmax(1)
        p_soft = p_cond * po[:, s2o]
        mask = (s2o[None, :] == org_pred[:, None])
        p_hard = np.where(mask, p_cond, 0)
        p_mask = np.where(mask, pf, 0)
        ms_two = ms_o + float(np.mean(ms_e))
        p_oracle = np.where(s2o[None, :] == yo[:, None], p_cond, 0)
        n_org = len(organs)
        variants = (
            (f"{tag} flat 26-way", pf, organ_marginal(pf, s2o, n_org), ms_f, info_f["params_M"]),
            (f"{tag} multi-task heads", pm, pm_org, ms_m, info_m["params_M"]),
            (f"{tag} flat + organ mask", p_mask, po, ms_f + ms_o, info_f["params_M"] + info_o["params_M"]),
            (f"{tag} two-stage (hard routing)", p_hard, po, ms_two, params),
            (f"{tag} two-stage (soft)", p_soft, organ_marginal(p_soft, s2o, n_org), ms_o + float(np.sum(ms_e)), params),
            (f"{tag} oracle organ + experts", p_oracle, np.eye(n_org)[yo], float(np.mean(ms_e)), params - info_o["params_M"]))
        router_wrong = org_pred != yo
        for name, P, Porg, ms, prm in variants:
            pred = P.argmax(1); wrong = pred != y
            cross = int((wrong & (s2o[pred] != yo)).sum())
            r = dict(model=name, arch=arch, acc=float((~wrong).mean()), macro_f1=float(f1_score(y, pred, average="macro")),
                     organ_acc=float((s2o[pred] == yo).mean()), errors=int(wrong.sum()), cross_organ_errors=cross,
                     within_organ_errors=int(wrong.sum()) - cross,
                     hier_consistency=float((s2o[pred] == Porg.argmax(1)).mean()), params_M=prm, ms_per_img=ms)
            if "hard" in name:
                r.update(router_errors=int(router_wrong.sum()),
                         errors_from_routing=int((wrong & router_wrong).sum()),
                         errors_from_expert=int((wrong & ~router_wrong).sum()))
            rows.append(r)
            recalls[name] = {s: float((pred[y == k] == k).mean()) for k, s in enumerate(subs)}
            print(rows[-1], flush=True)
            if "hard" in name or "26-way" in name:
                explain.plot_confusion(y, pred, subs, f"{FIG}/confusion_{name.replace(' ', '_').replace('(', '').replace(')', '')}.png",
                                       title=f"{name} (group-split test)")
        rows.append(dict(model=f"{tag} router only (organ)", arch=arch, organ_acc=float((org_pred == yo).mean())))
        pd.DataFrame(rows).to_csv(f"{R}/twostage_summary.csv", index=False)
        pd.DataFrame(recalls).to_csv(f"{R}/twostage_recall_per_class.csv")
        np.savez_compressed(f"{R}/twostage_probs_{tag}.npz", flat=pf, router=po, cond=p_cond, y=y, y_organ=yo)

    rec = pd.DataFrame(recalls); rec["organ"] = [organs[s2o[subs.index(s)]] for s in rec.index]
    per_org = rec.groupby("organ").mean()
    per_org.to_csv(f"{R}/twostage_per_organ.csv")
    import matplotlib.pyplot as plt
    cols = [c for c in per_org.columns if "26-way" in c or "hard" in c]
    ax = (per_org[cols] * 100).plot.bar(figsize=(10, 4), width=0.8)
    ax.set(ylabel="mean subtype recall (%)", ylim=(max(0, per_org[cols].values.min() * 100 - 3), 100.5),
           title="Subtype recall per organ: flat vs. organ-first two-stage")
    ax.legend(fontsize=7); plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(f"{FIG}/twostage_per_organ.png", dpi=150)
    json.dump(dict(minutes=(time.time() - T0) / 60, archs=a.archs, epochs=a.epochs, n_train=a.n_train), open(f"{R}/twostage_meta.json", "w"))
    print(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
