import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image


spec=importlib.util.spec_from_file_location('audit_full',Path(__file__).parents[1]/'scripts/audit_full.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def test_hamming_index_matches_brute_force():
    rng=np.random.default_rng(21)
    values=[int(v) for v in rng.integers(0,2**63,size=1000)]
    values.extend([values[0]^1,values[0]^15,values[0]^31])
    index=audit.HammingIndex(4)
    for i,value in enumerate(values):index.insert(value,i)
    for value in values[:10]:
        assert set(index.query(value,4))=={i for i,v in enumerate(values) if (v^value).bit_count()<=4}


def test_full_audit_quarantines_conflict_and_groups_flips(tmp_path):
    root=tmp_path/'images';out=tmp_path/'audit'
    for label in ['a','b']:(root/label).mkdir(parents=True)
    rng=np.random.default_rng(41)
    image=rng.integers(0,255,(64,64,3),dtype=np.uint8)
    Image.fromarray(image).save(root/'a'/'original.png')
    Image.fromarray(image[:,::-1]).save(root/'a'/'flipped.png')
    (root/'a'/'duplicate.png').write_bytes((root/'a'/'original.png').read_bytes())
    Image.new('RGB',(64,64),'blue').save(root/'a'/'conflict.png')
    Image.new('RGB',(64,64),'blue').save(root/'b'/'conflict.png')
    Image.new('RGB',(64,64),'red').save(root/'a'/'flat_red.png')
    Image.new('RGB',(64,64),'green').save(root/'a'/'flat_green.png')
    (root/'b'/'bad.jpg').write_text('not an image')
    audit.audit(root,out,4)
    import json
    summary=json.loads((out/'audit_summary.json').read_text())
    assert summary['corrupt_images']==1
    assert summary['conflicting_label_images_quarantined']==2
    assert summary['exact_duplicates_removed']==1
    kept=json.loads((out/'grouped_records.json').read_text())['records']
    assert len(kept)==4
    # Hash collisions on flat images must not be accepted as near duplicates.
    assert len({r['group'] for r in kept})==3
