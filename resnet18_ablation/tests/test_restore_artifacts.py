import hashlib,importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('restore_artifacts',Path(__file__).parents[1]/'scripts/restore_artifacts.py')
restore=importlib.util.module_from_spec(spec);spec.loader.exec_module(restore)

def test_restore_refuses_changed_file_and_path_escape(tmp_path):
    content=b'fixed experiment metadata';sha=hashlib.sha256(content).hexdigest()
    restore.write_checked(tmp_path,'data/fixed.json',content,sha)
    restore.write_checked(tmp_path,'data/fixed.json',content,sha)
    (tmp_path/'data/fixed.json').write_bytes(b'modified')
    with pytest.raises(ValueError,match='overwrite'):restore.write_checked(tmp_path,'data/fixed.json',content,sha)
    with pytest.raises(ValueError,match='Unsafe'):restore.write_checked(tmp_path,'../outside.json',content,sha)
    with pytest.raises(ValueError,match='Checksum'):restore.write_checked(tmp_path,'data/tampered.json',b'bad',sha)
