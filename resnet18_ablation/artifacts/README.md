# 固定切分與結果快照

`manifest.json` 列出所有壓縮檔與成員的 SHA256、原始大小及還原路徑。

- `full_manifest.json.gz`：約 23 MB，解壓為原始正式 manifest 的完整 bytes，包含 128,647 個紀錄。不能為了縮小體積移除欄位，否則會改變 checkpoint 所記錄的 manifest SHA。
- `sample_manifest.json.gz`：保存先前 smoke 切分，供完整稽核將已看過群組放 train。
- `recorded_results.tar.gz`：約 1.4 MB，35 個 metadata／CSV 檔，含三組 Val/Test 預測、history、指標及原始訓練狀態；還原至 `recorded_runs/`。

不含資料影像、模型 checkpoint 二進位、密碼、虛擬環境。結果快照能重算表格與矩陣，不能代替模型重新推論。完整重訓則使用 src/ 與同一固定切分。

```bash
.venv/bin/python scripts/restore_artifacts.py
.venv/bin/python scripts/restore_artifacts.py --results
```

`scripts/freeze_artifacts.py` 用於從本機原始 run 建立快照，不是日常重現必要步驟。重訓後若要建立新版本快照，應另保存原始發布版本。
