"""Build a teammate handoff with trained models and reports, without the dataset or local environment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'exports/MultiCancer_Handoff_2026-12-16')
    args = p.parse_args()
    out = args.out.resolve()
    archive = out.with_suffix('.zip')
    if out.exists() or archive.exists():
        raise ValueError('Handoff output exists. Choose a fresh --out.')
    if not out.is_relative_to(ROOT / 'exports'):
        raise ValueError('Keep handoff outputs under the project exports directory.')
    git = shutil.which('git')
    names = subprocess.check_output([git, 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    names = [n for n in names if n]
    names += ['scripts/predict_images.py', 'scripts/package_handoff.py']
    for label in 'ABC':
        for folder in [ROOT / f'runs/formal_{label}', ROOT / f'runs/final_test_{label}']:
            names += [str(f.relative_to(ROOT)) for f in folder.rglob('*') if f.is_file()]
    names += ['reports/full/formal_status.json', 'reports/final/evaluation_status.json']
    project = out
    obsolete_reports = {
        'reports/full/audit_summary_unverified.json',
        'reports/full/near_pairs_review_unverified.json',
        'reports/full/unverified_giant_group_review.png',
        'reports/full/training_plan.md',
        'reports/full/profiles_ab.json',
    }
    slide_files = {'Multi-Cancer_English_2026-12-17.pptx', 'speaker_notes.md', 'qa.md', 'outline.md'}
    for name in sorted(set(names)):
        source = ROOT / name
        if source.is_symlink() or any(x in source.parts for x in ['.DS_Store', '__pycache__']):
            continue
        if not source.is_file():
            raise FileNotFoundError(source)
        target_name = name
        if name == 'README.md' or name == 'scripts/package_handoff.py':
            continue
        if name.startswith('slides/'):
            if name.startswith('slides/en/') and Path(name).name in slide_files:
                target_name = 'slides/' + Path(name).name
            elif name == 'slides/asset_credits.json':
                pass
            elif name.startswith('slides/assets/') and not Path(name).name.startswith('near_'):
                pass
            else:
                continue
        if name.startswith('runs/') and source.suffix == '.png':
            continue
        if name.startswith('reports/smoke') or name in obsolete_reports:
            continue
        target = project / target_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    selection = json.loads((project / 'reports/final/selection_before_test.json').read_text())
    for item in selection['checkpoints']:
        if digest(project / item['checkpoint']) != item['checkpoint_sha256']:
            raise ValueError('Checkpoint hash differs from pre-test selection')

    readme = HANDOFF_README.replace('project/', '').replace('slides/en/', 'slides/')
    readme = readme.replace('權重路徑（相對 ）', '權重路徑（相對本資料夾）')
    readme = readme.replace('- 每頁預覽：`slides/previews/`\n', '')
    readme = readme.replace('先在 Terminal 切換到解壓後的 ``，所有後續指令都在那裡執行。',
                            '先在 Terminal 切換到本資料夾最外層（有 Makefile 的位置），所有後續指令都在那裡執行。')
    readme = readme.replace('依 README.md 執行', '依 docs/REPRODUCIBILITY.md 執行')
    readme += '\n## 7. 精簡後的檔案結構\n\n' + '''```text
README.md          唯一交接入口
slides/            一份英文簡報、講稿、Q&A 與必要影像
runs/              三組最佳模型、設定、紀錄與原始預測（不重複放圖片）
reports/final/     統一的成果報告、混淆矩陣與錯誤案例圖片
reports/full/      正式資料稽核與來源依據
artifacts/         固定切分及可重建報表的壓縮快照
src/ scripts/      程式與執行工具
docs/ tests/       方法文件、AI 使用草稿及測試
```

已移除中文舊簡報、所有投影片預覽圖、簡報建構暫存來源、smoke 成果及未採用的稽核版本。
模型紀錄中的 PNG 已移除，圖表與錯誤案例統一由 reports/final/ 提供。
artifacts/ 是不需下載資料集即可重算報表的壓縮快照，runs/ 則是可直接載入的模型與紀錄，兩者用途不同。
'''
    (out / 'README.md').write_text(readme, encoding='utf-8')
    (out / 'slides/README.md').write_text('''# Current English presentation

- [Editable PowerPoint](Multi-Cancer_English_2026-12-17.pptx)
- [English script](speaker_notes.md)
- [Q&A preparation](qa.md)
- [Timing outline](outline.md)
- [Image credits](asset_credits.json)

This folder contains one current deck: 14 main slides and five appendix slides.
The target is 12:30 of presentation and 2:30 of Q&A. Actual timing requires rehearsal.
The deck uses Noto Sans TC. Native PowerPoint application behavior has not been tested.
The other team member's name and student ID still need to be added.
''', encoding='utf-8')
    credits = out / 'slides/asset_credits.json'
    credits.write_text(json.dumps([r for r in json.loads(credits.read_text())
                                  if (out / r['asset']).is_file()], ensure_ascii=False, indent=2))
    for document in (out / 'docs').glob('*.md'):
        document.write_text(document.read_text().replace('../slides/en/', '../slides/')
                            .replace('presentation and previews', 'presentation and script'))
    audit = out / 'reports/full/audit_report.md'
    audit.write_text(audit.read_text().replace('已保存在 *_unverified.json，沒有用於正式切分。',
                      '沒有用於正式切分；未採用的歷史版本未納入精簡交接包。').replace(
                      'MPS 完整 C epoch 計時與三組正式實驗的計畫、執行狀態，分別寫入 experiment_plan.json、formal_status.json；此報告不代表正式訓練已結束。',
                      '三組正式訓練與固定測試均已完成；計時摘要見 benchmark_summary.json，訓練紀錄見 formal_status.json，結果見 ../final/comparison.md。'))
    (out / 'verify_bundle.py').write_text(VERIFY_SCRIPT, encoding='utf-8')
    records = [{'path': str(f.relative_to(out)), 'bytes': f.stat().st_size, 'sha256': digest(f)}
               for f in sorted(out.rglob('*')) if f.is_file()]
    manifest = {'created_date': '2026-12-16', 'dataset_included': False,
                'source_commit': subprocess.check_output([git, 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                'working_files_copied': True, 'files': records}
    (out / 'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                         allowZip64=True) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                z.write(f, str(f.relative_to(out.parent)))
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'Archive CRC failed: {bad}')
    archive_hash = digest(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{archive_hash}  {archive.name}\n')
    print(json.dumps({'folder': str(out), 'zip': str(archive), 'zip_bytes': archive.stat().st_size,
                      'files': len(records) + 1, 'dataset_included': False,
                      'zip_sha256': archive_hash}, ensure_ascii=False, indent=2))


VERIFY_SCRIPT = '''"""Verify copied handoff files using only the Python standard library."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
meta=json.loads((root/'BUNDLE_MANIFEST.json').read_text())
for r in meta['files']:
    p=root/r['path']
    if not p.is_file() or p.stat().st_size!=r['bytes']:
        raise SystemExit('Missing/changed file: '+r['path'])
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    if h.hexdigest()!=r['sha256']:raise SystemExit('Checksum mismatch: '+r['path'])
print('Verified',len(meta['files']),'files. Dataset is not included.')
'''

HANDOFF_README = '''# Multi-Cancer 兩人組專題交接包

整理日期：2026/12/16。這份資料夾包含實際訓練過的模型及目前報告成果，**不包含原始資料集**。請朋友自行下載相同的 Kaggle v3。

## 1. 先看成果，不用安裝 Python

- 英文簡報：`project/slides/en/Multi-Cancer_English_2026-12-17.pptx`
- 英文逐頁講稿：`project/slides/en/speaker_notes.md`
- Q&A：`project/slides/en/qa.md`
- 每頁預覽：`project/slides/en/previews/`
- 完整結果、混淆矩陣與錯誤案例：`project/reports/final/comparison.md`
- 目前研究問題：`project/docs/PROJECT_BRIEF.md`
- AI 使用紀錄草稿：`project/docs/AI_USAGE.md`

目前封面只有 115527006 劉棓嘉，另一位同學姓名與學號尚待補齊。主講時間按 12:30 規劃、另留 Q&A 2:30，實際需兩人演練。英文稿與 AI 使用說明也需要兩人核對。

## 2. 包含哪些模型及紀錄？

三組都實際以完整 77,672 張訓練圖片跑 5 epochs，均以第 4 epoch 的 validation Macro-F1 選定最佳權重。

| 模型 | 權重路徑（相對 project/） | 設定 | Test Accuracy / Macro-F1 |
|---|---|---|---|
| A | `runs/formal_A/best.pt` | 凍結骨幹，只訓練分類層 | 93.45% / 0.9336 |
| B | `runs/formal_B/best.pt` | 全模型微調，測試前由驗證選定 | 98.63% / 0.9859 |
| C | `runs/formal_C/best.pt` | 微調加小幅 affine 增強 | 98.47% / 0.9848 |

各組 config、history、validation 預測都在 `runs/formal_*/`，固定測試預測在 `runs/final_test_*/`。`best.pt` 內包含 state_dict、26 類名稱、設定與最佳 epoch；不需要重新下載 ImageNet 權重來載入這三個模型。

## 3. 安裝環境與試跑模型

先在 Terminal 切換到解壓後的 `project/`，所有後續指令都在那裡執行。

```bash
make setup                 # 需要先安裝 uv，建立自己的 .venv
make test
PYTHONPATH=src .venv/bin/python scripts/predict_images.py \\
  --checkpoint runs/formal_B/best.pt \\
  --images slides/assets --device cpu --limit 3 \\
  --out reports/demo_predictions.csv
```

範例使用原報告已有的少量影像資產，這些是示範預測，不是新的未見測試集。softmax 分數未校準，不代表臨床機率。可把 `--images` 改為單張圖片或自己下載的圖片目錄；`--checkpoint` 可換成 A／C。Apple Silicon 可明確選 `--device mps`。

原訓練環境是 macOS Apple Silicon、Python 3.11.18、torch 2.15.0、torchvision 0.29.2。沒有打包虛擬環境。其他平台需自行建立相容環境；尚未驗證 Windows/Linux 的安裝流程。

## 4. 資料集由朋友自行下載

資料來源：https://www.kaggle.com/datasets/obulisainaren/multi-cancer/data

本次使用 v3，壓縮檔 9,255,283,684 bytes，SHA256：
`522e8845539048d45b4ad8ed6d146ef889b14e3b9a66836af79a364d61f10fe7`

自動下載與解壓：

```bash
make restore               # 還原固定 manifest，只有檔名、標籤及分組等 metadata
make download              # 下載 v3 並解壓到 data/full/
```

若自行從 Kaggle 下載，將完整 ZIP 內容解壓至 `project/data/full/`。請保留 ZIP 原本的目錄階層，例如圖片完整位置是：
`project/data/full/Multi Cancer/Multi Cancer/Kidney Cancer/kidney_normal/kidney_normal_2195.jpg`

固定切分還原後 `data/full_manifest.json` 的 SHA256 必須是：
`9fdec42adb5492dc466d767adcd7075a0ea94c5acb50424eec2913935de40dbd`

請沿用既有 manifest，不要另做隨機切分後把數字當作同一實驗。

## 5. 重現數字、重新推論與重新訓練

不下載圖片即可核對既有結果：

```bash
make replay
```

這會使用封存的預測重新算指標，不會重新執行模型。既有的錯誤案例圖與三組完整模型已另外包含在此包。

如需在完整資料上重新評估 B，先完成下載和 make restore，再使用全新的輸出路徑：

```bash
PYTHONPATH=src .venv/bin/python -m multicancer.train evaluate \\
  --root data/full --manifest data/full_manifest.json \\
  --checkpoint runs/formal_B/best.pt --split test --device cpu \\
  --out runs/friend_test_B
```

MPS 可換成 `--device mps`。此包已有 formal_A/B/C 輸出，因此 `make train` 會拒絕覆寫。若要完整重訓，請建立一份不含既有 runs/ 的乾淨工作副本，依 project/README.md 執行，不要刪除這份交接包的原始權重與紀錄。

## 6. 檔案核對與範圍

在交接包最外層執行 `python3 verify_bundle.py` 可逐檔核對 SHA256。`BUNDLE_MANIFEST.json` 是本次打包清單；它也記錄來源 commit，但有額外複製的工作目錄檔案，並非純 Git archive。

未包含：原始資料集、下載 ZIP、.git、.venv、快取、token、上課教材。部分報告及簡報保留必要的影像範例，來源見 project/NOTICE.md 與 slides/asset_credits.json。

目前 GitHub 尚未推送。這是給組員接手、理解與演練的本機交接包，並非已完成線上繳交。評估仍受同源影像與缺少病人回映限制，不能直接宣稱新病人診斷能力。
'''


if __name__ == '__main__':
    main()
