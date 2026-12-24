"""Short throughput probes only; no test access or model selection."""
import gc
import json
from pathlib import Path
import time

import torch
from multicancer.data import load_manifest,digest
from multicancer.train import build_model,device_for,loader,pass_epoch,seed_all


def main():
    manifest='data/full_manifest.json'
    m=load_manifest(manifest,'data/full');device=device_for('mps')
    result={'manifest_sha256':digest(manifest),'batch_size':16,'workers':0,'batches':200,'profiles':{},
            'purpose':'Short training throughput probes; no evaluation or model selection'}
    for exp in ['A','B']:
        seed_all(42);model=build_model(exp).to(device)
        parameters=[{'params':model.fc.parameters(),'lr':1e-3}] if exp=='A' else [
            {'params':[p for name,p in model.named_parameters() if not name.startswith('fc.')],'lr':1e-4},
            {'params':model.fc.parameters(),'lr':1e-3}]
        optimizer=torch.optim.AdamW(parameters,weight_decay=1e-4)
        dl=loader('data/full',m,'train',16,0,42)
        torch.mps.synchronize();start=time.perf_counter()
        metrics,_=pass_epoch(model,dl,device,optimizer,exp,200)
        torch.mps.synchronize();elapsed=time.perf_counter()-start
        result['profiles'][exp]={'samples':metrics['samples'],'seconds':elapsed,'images_per_second':metrics['samples']/elapsed,
                                'estimated_full_train_seconds':len(dl.dataset)*elapsed/metrics['samples']}
        print(json.dumps({exp:result['profiles'][exp]}),flush=True)
        del model,optimizer,dl;gc.collect();torch.mps.empty_cache()
    Path('reports/full/profiles_ab.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
