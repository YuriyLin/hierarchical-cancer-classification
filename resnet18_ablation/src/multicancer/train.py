import argparse
import csv
import json
import os
from pathlib import Path
import platform
import random
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms as T
from torchvision.models import resnet18, ResNet18_Weights

from .data import digest, load_manifest, prepare


def device_for(name):
    if name == 'auto':
        if torch.cuda.is_available():
            name = 'cuda'
        elif torch.backends.mps.is_available():
            name = 'mps'
        else:
            raise RuntimeError('No CUDA or MPS device found. Use --device cpu only intentionally.')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check the driver and the installed torch build.')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable in this process. Run in a normal local Terminal outside the sandbox; use --device cpu only intentionally.')
    return torch.device(name)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # MPS kernels are not guaranteed bitwise deterministic between releases.


def build_model(experiment, pretrained=True):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 26)
    if experiment == 'A':
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
    return model


def set_training(model, experiment):
    model.train()
    if experiment == 'A':
        # Frozen backbone includes BatchNorm running statistics.
        model.eval()
        model.fc.train()


class Images(Dataset):
    def __init__(self, root, records, augment=False):
        self.root, self.records = Path(root), records
        # Conservative augmentation shared by all modalities; no flips/color shifts.
        ops = [T.Resize((224,224))]
        if augment:
            ops += [T.RandomAffine(degrees=10, translate=(.05,.05), scale=(.95,1.05))]
        self.transform = T.Compose(ops + [T.ToTensor(), T.Normalize((.485,.456,.406),(.229,.224,.225))])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(self.root / r['path']) as image:
            x = self.transform(ImageOps.exif_transpose(image).convert('RGB'))
        return x, r['target'], r['path']


def loader(root, manifest, split, batch, workers, seed, augment=False):
    data = Images(root, [r for r in manifest['records'] if r['split']==split], augment)
    return DataLoader(data, batch_size=batch, shuffle=split=='train', num_workers=workers,
                      pin_memory=False, generator=torch.Generator().manual_seed(seed))


def pass_epoch(model, batches, device, optimizer=None, experiment='B', max_batches=0):
    if optimizer is None:
        model.eval()
    else:
        set_training(model, experiment)
    total, n, truth, pred, paths, confidence = 0., 0, [], [], [], []
    started=time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for step, (x,y,names) in enumerate(batches):
            if max_batches and step >= max_batches:
                break
            x,y = x.to(device), y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits,y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item()*len(y)
            n += len(y)
            probability = logits.detach().softmax(1)
            conf, guess = probability.max(1)
            truth.extend(y.cpu().tolist())
            pred.extend(guess.cpu().tolist())
            paths.extend(names)
            confidence.extend(conf.cpu().tolist())
            if (step+1)%200==0:
                elapsed=time.perf_counter()-started
                print(json.dumps({'stage':'train' if optimizer is not None else 'evaluate',
                                  'batch':step+1,'total_batches':len(batches),'images':n,
                                  'elapsed_seconds':elapsed,'images_per_second':n/elapsed}),flush=True)
    return dict(loss=total/n, accuracy=accuracy_score(truth,pred),
                macro_f1=f1_score(truth,pred,labels=list(range(26)),average='macro',zero_division=0),
                samples=n), (truth,pred,paths,confidence)


def write_predictions(out, values, classes, root):
    truth,pred,paths,confidence = values
    with (out/'predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['path','true','predicted','confidence','correct'])
        writer.writerows((p,classes[y],classes[g],c,y==g) for y,g,p,c in zip(truth,pred,paths,confidence))
    report = classification_report(truth,pred,labels=list(range(26)),target_names=classes,zero_division=0,output_dict=True)
    (out/'classification_report.json').write_text(json.dumps(report,indent=2))
    matrix = confusion_matrix(truth,pred,labels=list(range(26)))
    np.savetxt(out/'confusion_matrix.csv',matrix,fmt='%d',delimiter=',')
    fig,ax=plt.subplots(figsize=(15,13))
    im=ax.imshow(matrix,cmap='Blues')
    names=[x.split('/')[-1] for x in classes]
    ax.set(xticks=range(26),yticks=range(26),xticklabels=names,yticklabels=names,xlabel='Predicted',ylabel='True')
    plt.setp(ax.get_xticklabels(),rotation=90)
    fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=150);plt.close(fig)
    errors = sorted([(c,p,y,g) for y,g,p,c in zip(truth,pred,paths,confidence) if y!=g],reverse=True)[:12]
    if errors:
        fig,axes=plt.subplots(3,4,figsize=(14,11))
        for ax in axes.flat:
            ax.axis('off')
        for ax,(c,p,y,g) in zip(axes.flat,errors):
            with Image.open(Path(root)/p) as image:
                ax.imshow(ImageOps.exif_transpose(image).convert('RGB'))
            ax.set_title(f'T: {names[y]}\nP: {names[g]} ({c:.2f})',fontsize=9)
        fig.tight_layout();fig.savefig(out/'errors.png',dpi=140);plt.close(fig)


def train(args):
    if args.epochs < 1 or args.batch_size < 2:
        raise ValueError('epochs >=1, batch-size >=2 required')
    out=Path(args.out)
    if out.exists():
        raise ValueError('Output exists; choose a fresh --out to preserve results')
    device=device_for(args.device)
    manifest=load_manifest(args.manifest,args.root)
    if len(manifest['classes']) != 26:
        raise ValueError('ResNet18 output requires 26 classes')
    seed_all(args.seed)
    model=build_model(args.experiment).to(device)
    if args.experiment=='A':
        parameters=[{'params':model.fc.parameters(),'lr':args.head_lr}]
    else:
        parameters=[{'params':[p for n,p in model.named_parameters() if not n.startswith('fc.')],'lr':args.backbone_lr},
                    {'params':model.fc.parameters(),'lr':args.head_lr}]
    optimizer=torch.optim.AdamW(parameters,weight_decay=1e-4)
    train_dl=loader(args.root,manifest,'train',args.batch_size,args.workers,args.seed,args.experiment=='C')
    val_dl=loader(args.root,manifest,'val',args.batch_size,args.workers,args.seed)
    out.mkdir(parents=True)
    config=vars(args).copy()
    config['device']=device.type
    config.update(torch=str(torch.__version__),torchvision=str(torchvision.__version__),python=platform.python_version(),
                  platform=platform.platform(),manifest_sha256=digest(args.manifest),weights='ResNet18_Weights.IMAGENET1K_V1',
                  smoke=bool(args.max_batches),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'classes.json').write_text(json.dumps(manifest['classes'],indent=2))
    history,best=[], -1.
    for epoch in range(args.epochs):
        start=time.perf_counter()
        tr,_=pass_epoch(model,train_dl,device,optimizer,args.experiment,args.max_batches)
        train_seconds=time.perf_counter()-start
        va,_=pass_epoch(model,val_dl,device)
        seconds=time.perf_counter()-start
        row=dict(epoch=epoch+1,seconds=seconds,train_seconds=train_seconds,val_seconds=seconds-train_seconds,
                 train_images_per_second=tr['samples']/train_seconds,train=tr,val=va)
        history.append(row)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print(json.dumps(row),flush=True)
        if va['macro_f1']>best:
            best=va['macro_f1']
            torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'classes':manifest['classes'],'config':config,'epoch':epoch+1,'best_val_macro_f1':best},out/'best.pt')
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    metrics,values=pass_epoch(model,val_dl,device)
    (out/'metrics_val.json').write_text(json.dumps(metrics,indent=2))
    write_predictions(out,values,manifest['classes'],args.root)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for split in ['train','val']:
        axes[0].plot([h['epoch'] for h in history],[h[split]['loss'] for h in history],label=split)
        axes[1].plot([h['epoch'] for h in history],[h[split]['macro_f1'] for h in history],label=split)
    for ax,title in zip(axes,['Loss','Macro-F1']):
        ax.set(xlabel='Epoch',title=title);ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    print(f'Saved {out}; validation only. Test evaluation is a separate command.',flush=True)


def evaluate(args):
    device=device_for(args.device)
    out=Path(args.out)
    if out.exists():
        raise ValueError('Use a new output directory')
    manifest=load_manifest(args.manifest,args.root)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint['classes']!=manifest['classes'] or checkpoint['config']['manifest_sha256']!=digest(args.manifest):
        raise ValueError('Checkpoint/manifest mismatch')
    model=build_model('B',pretrained=False)
    model.load_state_dict(checkpoint['state_dict']);model.to(device)
    dl=loader(args.root,manifest,args.split,16,0,42)
    metrics,values=pass_epoch(model,dl,device)
    out.mkdir(parents=True)
    metrics.update(split=args.split,checkpoint_sha256=digest(args.checkpoint),manifest_sha256=digest(args.manifest))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    write_predictions(out,values,manifest['classes'],args.root)
    print(json.dumps(metrics),flush=True)


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('--root',required=True);prep.add_argument('--manifest',required=True)
    prep.add_argument('--seed',type=int,default=42);prep.add_argument('--groups-csv')
    prep.add_argument('--phash-radius',type=int,default=4)
    tr=sub.add_parser('train')
    ev=sub.add_parser('evaluate')
    for child in (tr,ev):
        child.add_argument('--root',required=True);child.add_argument('--manifest',required=True)
        child.add_argument('--out',required=True);child.add_argument('--device',choices=['auto','cuda','mps','cpu'],default='auto')
    tr.add_argument('--experiment',choices=['A','B','C'],required=True)
    tr.add_argument('--epochs',type=int,default=10);tr.add_argument('--batch-size',type=int,default=16)
    tr.add_argument('--workers',type=int,default=0);tr.add_argument('--seed',type=int,default=42)
    tr.add_argument('--head-lr',type=float,default=1e-3);tr.add_argument('--backbone-lr',type=float,default=1e-4)
    tr.add_argument('--max-batches',type=int,default=0,help='Smoke only; limits training, never validation')
    ev.add_argument('--checkpoint',required=True);ev.add_argument('--split',choices=['val','test'],default='test')
    args=p.parse_args()
    if args.command=='prepare':
        m=prepare(args.root,args.manifest,args.seed,args.groups_csv,args.phash_radius)
        print(json.dumps({s:sum(r['split']==s for r in m['records']) for s in ('train','val','test')}))
    elif args.command=='train':train(args)
    else:evaluate(args)


if __name__=='__main__':main()
