"""Decode all images, cache hashes, group exact and D4-invariant near duplicates.

This is image-derived grouping, NOT recovery of patient identity.
Audit and split are separate commands; inspect audit before freezing a manifest.
"""
import argparse
from collections import Counter,defaultdict
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageOps
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

from multicancer.data import BKTree,EXTENSIONS,digest,validate


class HammingIndex:
    """Exact radius search by radius+1 disjoint bands (pigeonhole principle)."""
    def __init__(self,radius):
        self.radius=radius
        count=radius+1
        sizes=[64//count+(i<64%count) for i in range(count)]
        self.bands=[];offset=0
        for size in sizes:
            self.bands.append((offset,(1<<size)-1,defaultdict(list)));offset+=size
        self.values={}

    def insert(self,value,index):
        self.values[index]=value
        for offset,mask,buckets in self.bands:buckets[(value>>offset)&mask].append(index)

    def query(self,value,radius):
        if radius!=self.radius:raise ValueError('Index radius mismatch')
        candidates=set()
        for offset,mask,buckets in self.bands:candidates.update(buckets.get((value>>offset)&mask,()))
        return [i for i in candidates if (value^self.values[i]).bit_count()<=radius]


def inspect_image(item):
    root,path=item
    rel=path.relative_to(root).as_posix()
    record={'path':rel,'label':path.parent.relative_to(root).as_posix(),'bytes':path.stat().st_size}
    try:
        with Image.open(path) as image:
            record.update(width=image.width,height=image.height,mode=image.mode,format=image.format)
            rgb=ImageOps.exif_transpose(image).convert('RGB')
            rgb.load()
            record['pixel_hash']=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            small=np.asarray(rgb.convert('L').resize((32,32)),dtype=float)
            hashes=[]
            for flip in (False,True):
                base=np.fliplr(small) if flip else small
                for rotation in range(4):
                    low=dctn(np.rot90(base,rotation),norm='ortho')[:8,:8]
                    hashes.append(f'{int.from_bytes(np.packbits(low>np.median(low.ravel()[1:])).tobytes(),"big"):016x}')
            record['phash']=hashes[0];record['phashes_d4']=hashes
        record['sha256']=digest(path)
    except Exception as e:record['error']=f'{type(e).__name__}: {e}'
    return record


def inventory(root,out):
    cache=out/'inventory.jsonl'
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    existing={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                r=json.loads(line);existing[r['path']]=r
    missing=[p for p in files if p.relative_to(root).as_posix() not in existing]
    start=time.monotonic()
    with cache.open('a') as f,concurrent.futures.ThreadPoolExecutor(6) as pool:
        for i,r in enumerate(pool.map(inspect_image,((root,p) for p in missing))):
            existing[r['path']]=r;f.write(json.dumps(r)+'\n')
            if (i+1)%2000==0:
                f.flush();print(f'Image audit {len(existing)}/{len(files)}; {time.monotonic()-start:.0f}s',flush=True)
    records=[existing[p.relative_to(root).as_posix()] for p in files]
    if any(r['bytes']!=(root/r['path']).stat().st_size for r in records):
        raise ValueError('Files changed since inventory; rebuild audit in a fresh directory')
    return records


def audit(root,out,radius):
    out.mkdir(parents=True,exist_ok=True)
    all_records=inventory(root,out)
    bad=[r for r in all_records if 'error' in r]
    records=[r for r in all_records if 'error' not in r]
    byte_duplicates=len(records)-len({r['sha256'] for r in records})
    renamed=sum(bool(re.fullmatch(re.escape(Path(r['label']).name)+r'_\d+\.(jpg|jpeg|png)',Path(r['path']).name,re.I)) for r in records)
    pixels=defaultdict(list)
    for i,r in enumerate(records):pixels[r['pixel_hash']].append(i)
    conflicts={h for h,indices in pixels.items() if len({records[i]['label'] for i in indices})>1}
    quarantined=[r for r in records if r['pixel_hash'] in conflicts]
    records=[r for r in records if r['pixel_hash'] not in conflicts]
    parents=list(range(len(records)))
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parents[max(a,b)]=min(a,b)
    tree,hashes,exacts=HammingIndex(radius),{},{}
    pairs=[];links=0;rejected_source=0;rejected_similarity=0;start=time.monotonic()
    thumbnails={}
    def thumbnail(index):
        if index not in thumbnails:
            with Image.open(root/records[index]['path']) as image:
                thumbnails[index]=np.asarray(ImageOps.exif_transpose(image).convert('L').resize((32,32)),dtype=np.float32)
        return thumbnails[index]
    def correlated(i,j,orientation):
        a=thumbnail(i);b=thumbnail(j)
        if orientation>=4:a=np.fliplr(a)
        a=np.rot90(a,orientation%4)
        # Brightness-invariant correlation plus a foreground check for radiology.
        def corr(x,y):
            x=x-x.mean();y=y-y.mean();den=float(np.linalg.norm(x)*np.linalg.norm(y))
            return float(np.sum(x*y))/den if den>1e-8 else 0.
        if corr(a,b)<.98:return False
        mask=(a>.10*a.max()) | (b>.10*b.max())
        return mask.sum()>=16 and corr(a[mask],b[mask])>=.95
    pair_per_class=Counter()
    for i,r in enumerate(records):
        if r['pixel_hash'] in exacts:union(i,exacts[r['pixel_hash']])
        else:exacts[r['pixel_hash']]=i
        candidates=defaultdict(list)
        for orientation,h in enumerate(r['phashes_d4']):
            value=int(h,16)
            for j in tree.query(value,radius):
                distance=(value^int(records[j]['phash'],16)).bit_count()
                candidates[j].append((distance,orientation))
        for j,matches in candidates.items():
            if Path(r['label']).parent!=Path(records[j]['label']).parent:
                rejected_source+=1;continue
            identical=records[j]['pixel_hash']==r['pixel_hash']
            if not identical and not any(correlated(i,j,orientation) for _,orientation in matches):
                rejected_similarity+=1;continue
            d=min(distance for distance,_ in matches)
            union(i,j);links+=1
            if pair_per_class[r['label']]<8 and records[j]['pixel_hash']!=r['pixel_hash']:
                pairs.append({'a':records[j]['path'],'b':r['path'],'distance':d,'same_label':r['label']==records[j]['label']})
                pair_per_class[r['label']]+=1
        value=int(r['phash'],16)
        # Verification depends on actual pixels, so same-hash/different-image
        # candidates must all remain searchable (not just one hash representative).
        if r['pixel_hash'] not in hashes:
            tree.insert(value,i);hashes[r['pixel_hash']]=i
        if (i+1)%5000==0:print(f'Near-duplicate grouping {i+1}/{len(records)}; {time.monotonic()-start:.0f}s',flush=True)
    for i,r in enumerate(records):r['group']=f'image_{find(i):06d}';r['source_group']=''
    duplicates=[r for i,r in enumerate(records) if exacts[r['pixel_hash']]!=i]
    kept=[r for i,r in enumerate(records) if exacts[r['pixel_hash']]==i]
    labels=sorted({r['label'] for r in all_records})
    for r in kept:r['target']=labels.index(r['label'])
    grouped=defaultdict(list)
    for r in kept:grouped[r['group']].append(r)
    counts=[]
    for label in labels:
        original=[r for r in all_records if r['label']==label]
        good=[r for r in kept if r['label']==label]
        counts.append({'label':label,'original':len(original),'kept':len(good),
                       'corrupt':sum(r['label']==label for r in bad),
                       'conflicting_label_quarantine':sum(r['label']==label for r in quarantined),
                       'exact_duplicates_removed':sum(r['label']==label for r in duplicates),
                       'image_groups':len({r['group'] for r in good})})
    def save(name,obj):(out/name).write_text(json.dumps(obj,indent=2))
    save('grouped_records.json',{'classes':labels,'records':kept,'phash_radius':radius,
          'method':'D4 pHash + same source family + correlation >=0.98/global and >=0.95/foreground; no patient metadata'})
    save('quarantine.json',{'corrupt':bad,'conflicting_labels':quarantined,'exact_duplicates':duplicates})
    save('near_pairs_review.json',pairs)
    review_by_class=defaultdict(list)
    for pair in pairs:review_by_class[str(Path(pair['b']).parent)].append(pair)
    review_pairs=[items[i] for i in range(8) for _,items in sorted(review_by_class.items()) if i<len(items)]
    summary={'original_images':len(all_records),'corrupt_images':len(bad),'conflicting_pixel_hashes':len(conflicts),
             'byte_duplicate_images_before_quarantine':byte_duplicates,'generic_serial_filenames':renamed,
             'conflicting_label_images_quarantined':len(quarantined),'exact_duplicates_removed':len(duplicates),
             'retained_images':len(kept),'image_groups':len(grouped),'non_singleton_groups':sum(len(g)>1 for g in grouped.values()),
             'verified_near_links':links,'phash_radius':radius,'d4_transformations':8,
             'candidates_rejected_cross_source':rejected_source,'candidates_rejected_correlation':rejected_similarity,
             'verification':{'same_source_family':True,'global_correlation':.98,'foreground_correlation':.95},
             'largest_groups':[{'group':g,'size':len(rows),'labels':dict(Counter(r['label'] for r in rows))}
                               for g,rows in sorted(grouped.items(),key=lambda x:len(x[1]),reverse=True)[:30]],
             'dimensions':dict(Counter(f'{r["width"]}x{r["height"]}' for r in records)),
             'modes':dict(Counter(r['mode'] for r in records)),
             'patient_metadata_available':False,'patient_leakage_excluded':False,
             'limitations':['pHash can miss arbitrary affine/crop/brightness augmentation derivatives.',
                            'Renamed filenames do not preserve original image or patient IDs.',
                            'Image-derived groups are similarity candidates, not verified biological identities.',
                            'Correlation verification reduces false matches but can miss more transformed derivatives.'],
             'classes':counts}
    save('audit_summary.json',summary)
    with (out/'class_distribution.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(counts[0]));w.writeheader();w.writerows(counts)
    fig,ax=plt.subplots(figsize=(13,9));y=np.arange(len(labels))
    ax.barh(y-.2,[r['original'] for r in counts],height=.4,label='Original')
    ax.barh(y+.2,[r['kept'] for r in counts],height=.4,label='After audit')
    ax.set(yticks=y,yticklabels=[Path(l).name for l in labels],xlabel='Images',title='Full dataset distribution');ax.legend()
    fig.tight_layout();fig.savefig(out/'class_distribution.png',dpi=150);plt.close(fig)
    for page in range(min(3,(len(review_pairs)+11)//12)):
        fig,axes=plt.subplots(6,4,figsize=(12,16))
        for ax in axes.flat:ax.axis('off')
        for i,pair in enumerate(review_pairs[page*12:(page+1)*12]):
            for col,key in enumerate(['a','b']):
                ax=axes.flat[2*i+col]
                with Image.open(root/pair[key]) as image:ax.imshow(image.convert('RGB').resize((224,224)))
                ax.set_title(f'{Path(pair[key]).name}\ndistance={pair["distance"]}',fontsize=8)
        fig.tight_layout();fig.savefig(out/f'near_pairs_review_{page+1}.png',dpi=100);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['classes','largest_groups']}),flush=True)


def split(out,manifest_path,seed):
    if manifest_path.exists():raise ValueError('Manifest already exists')
    data=json.loads((out/'grouped_records.json').read_text());records=data['records'];classes=data['classes']
    if len(classes)!=26:raise ValueError('Expected 26 classes')
    for label in classes:
        if len({r['group'] for r in records if r['label']==label})<5:raise ValueError(f'Too few image groups: {label}')
    # Previously inspected smoke images and their connected groups belong only in training.
    smoke=json.loads(Path('data/sample_manifest.json').read_text())
    seen_hashes={r['sha256'] for r in smoke['records']}
    seen_pixels={r['pixel_hash'] for r in smoke['records']}
    seen_groups={r['group'] for r in records if r['sha256'] in seen_hashes or r['pixel_hash'] in seen_pixels}
    y=np.array([r['target'] for r in records]);groups=np.array([r['group'] for r in records])
    folds=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    for fold,(_,indices) in enumerate(folds.split(np.zeros(len(y)),y,groups)):
        for i in indices:records[i]['split']='test' if fold==0 else 'val' if fold==1 else 'train'
    forced=0
    for r in records:
        if r['group'] in seen_groups:
            forced+=r['split']!='train';r['split']='train'
    for s in ('train','val','test'):
        if len({r['target'] for r in records if r['split']==s})!=26:raise ValueError(f'{s} lacks classes')
    payload={'classes':classes,'seed':seed,'records':records,'phash_radius':data['phash_radius'],
             'grouping_method':data['method'],
             'source_groups_provided':False,'split_ratio':'60/20/20 group-stratified; smoke-connected groups forced to train',
             'audit_sha256':digest(out/'audit_summary.json'),'grouped_inventory_sha256':digest(out/'grouped_records.json'),
             'smoke_groups_train_only':len(seen_groups),'images_reassigned_to_train':forced,
             'limitation':'Image-derived groups only; original/patient leakage cannot be excluded.'}
    validate(payload)
    manifest_path.parent.mkdir(parents=True,exist_ok=True);manifest_path.write_text(json.dumps(payload,indent=2))
    counts={s:dict(Counter(r['label'] for r in records if r['split']==s)) for s in ('train','val','test')}
    summary={'manifest':str(manifest_path),'sha256':digest(manifest_path),'counts':counts,
             'totals':{s:sum(c.values()) for s,c in counts.items()},'groups_disjoint':True,
             'smoke_groups_train_only':len(seen_groups),'images_reassigned_to_train':forced,
             'patient_leakage_excluded':False}
    (out/'split_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['audit','split'])
    p.add_argument('--root',type=Path,default=Path('data/full'));p.add_argument('--out',type=Path,default=Path('reports/full'))
    p.add_argument('--radius',type=int,default=4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--manifest',type=Path,default=Path('data/full_manifest.json'));a=p.parse_args()
    if a.command=='audit':audit(a.root.resolve(),a.out,a.radius)
    else:split(a.out,a.manifest,a.seed)


if __name__=='__main__':main()
