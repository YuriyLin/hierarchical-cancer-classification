import copy
import json

import pytest
import torch
from PIL import Image
import numpy as np

from multicancer.data import BKTree, prepare, validate, load_manifest
from multicancer.train import build_model, device_for, set_training


def test_bktree_matches_exhaustive():
    rng=np.random.default_rng(42)
    values=[int(v) for v in rng.integers(0,65536,size=100)]
    tree=BKTree()
    for i,v in enumerate(values):tree.insert(v,i)
    for q in values[:10]:
        assert set(tree.query(q,4))=={i for i,v in enumerate(values) if (v^q).bit_count()<=4}


def test_frozen_backbone_including_batchnorm():
    torch.set_num_threads(2)
    model=build_model('A',pretrained=False)
    old={k:v.clone() for k,v in model.state_dict().items()}
    set_training(model,'A')
    optimizer=torch.optim.SGD(model.fc.parameters(),lr=.01)
    torch.nn.functional.cross_entropy(model(torch.randn(2,3,224,224)),torch.tensor([0,1])).backward()
    optimizer.step()
    assert any(not torch.equal(v,old[k]) for k,v in model.state_dict().items() if k.startswith('fc.'))
    assert all(torch.equal(v,old[k]) for k,v in model.state_dict().items() if not k.startswith('fc.'))
    assert model.fc.out_features==26


def test_group_split_dedup_and_integrity(tmp_path):
    rng=np.random.default_rng(9)
    for label in ('class_a','class_b'):
        folder=tmp_path/'images'/label;folder.mkdir(parents=True)
        for i in range(20):
            Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(folder/f'{i}.png')
        (folder/'duplicate.png').write_bytes((folder/'0.png').read_bytes())
    output=tmp_path/'manifest.json'
    m=prepare(tmp_path/'images',output,expected_classes=2)
    assert m['audit']['exact_duplicates_removed']==2
    assert len(m['records'])==40
    again=prepare(tmp_path/'images',tmp_path/'again.json',expected_classes=2)
    assert m==again
    load_manifest(output,tmp_path/'images')
    corrupted=copy.deepcopy(m)
    r=copy.deepcopy(corrupted['records'][0]);r['path']='other.png';r['split']='test' if r['split']=='train' else 'train'
    corrupted['records'].append(r)
    with pytest.raises(ValueError,match='Leakage'):validate(corrupted)
    first=tmp_path/'images'/m['records'][0]['path'];first.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):load_manifest(output,tmp_path/'images')


def test_conflicting_identical_labels_fail(tmp_path):
    for label in ('a','b'):
        (tmp_path/label).mkdir()
        Image.new('RGB',(20,20),'red').save(tmp_path/label/'x.png')
    with pytest.raises(ValueError,match='conflicting labels'):
        prepare(tmp_path,tmp_path/'out.json',expected_classes=2)


@pytest.mark.parametrize('cuda,mps,expected',[(True,True,'cuda'),(False,True,'mps')])
def test_auto_device_prefers_cuda_then_mps(monkeypatch,cuda,mps,expected):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:cuda)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:mps)
    assert device_for('auto').type==expected


def test_device_never_falls_back_to_cpu_silently(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:False)
    for name in ('auto','cuda','mps'):
        with pytest.raises(RuntimeError):device_for(name)
    assert device_for('cpu').type=='cpu'
