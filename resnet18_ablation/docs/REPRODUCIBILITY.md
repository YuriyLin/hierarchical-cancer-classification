# 重現流程

## 核對既有數字

先 `make setup`、`make test`，再 `make replay`。約 23 MB 壓縮固定 manifest 保留原始 bytes，SHA256 必須等於 README；另約 1.4 MB 封存包保存三組 history、config、Val/Test 預測與指標，不含影像與權重。

`scripts/restore_artifacts.py` 驗證壓縮檔及每個成員的 SHA256，拒絕覆寫不同內容，也拒絕越出根目錄的路徑。相同內容可重複還原。`--results` 將 metadata 放在 `recorded_runs/`。

`scripts/summarize_formal.py --recorded --runs-root recorded_runs --skip-images` 核對 25,576 個 Val 及 25,399 個 Test paths、真實標籤、群組隔離、指標與矩陣。不重新執行模型，也不驗證不存在的權重二進位；錯誤圖沿用保存圖片。此路徑已在沒有原始資料、沒有權重的暫存 checkout 實測。

## 完整重訓

乾淨 checkout 的順序：

```bash
make setup
make restore
make download
make test
.venv/bin/python scripts/check_environment.py
caffeinate -i make train
make evaluate
make report
```

`make train` 固定 A/B/C 各 5 epochs，不依機器速度改變 epoch 數。原本 6 小時計時決策工具保留在 scripts/，但不作為正式數值重現入口。

權重與預測輸出至 `runs/`；新選模紀錄與報告放 `reports/reproduced/`，原報告 `reports/final/` 保留。各組獨立從 ImageNet 初始化，以 validation Macro-F1 選最佳 checkpoint；完整訓練結束後才評估固定 test。已有輸出目錄時拒絕覆寫。

`make evaluate` 需要三組新的 best.pt 與完整 history，會在測試前保存 selection_before_test.json。已查看的 test 成績不能繼續用於調參而仍宣稱未見資料；下一輪改設定需另保留評估資料或做外部驗證。

## 重新稽核原始資料

正式數字優先使用封存 manifest。若要重算稽核，在新路徑輸出：

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_full.py audit --out reports/re_audit
# 抽查候選圖與 summary 後另產生 manifest，不覆寫正式切分。
PYTHONPATH=src .venv/bin/python scripts/audit_full.py split \
  --out reports/re_audit --manifest data/re_audit_manifest.json
```

split 讀取已還原的 `data/sample_manifest.json`，將之前 smoke 看過的相似群組只放 train，其餘使用 seed=42 的 group-stratified 3/1/1 folds。

稽核包含解碼、byte／pixel hash、D4 pHash、同來源與相關性確認、跨標籤相同像素、群組大小、類別分布與候選圖。影像群組可能誤合併或漏掉變形衍生圖，不代表病人 ID。

## 少量 smoke

```bash
export PYTHONPATH="$PWD/src"
export TORCH_HOME="$PWD/.cache/torch"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
.venv/bin/python scripts/download_sample.py --per-class 12
# make restore 已提供 sample manifest，不要重新切分。
bash scripts/run_smoke.sh
```

每組只訓練 2 batches，僅作流程檢查，不作正式效能比較。已看過的 sample test 群組在正式資料只進 train。使用乾淨的 smoke 輸出目錄。

## 環境

實測 Python 3.11.18、torch 2.15.0、torchvision 0.29.2，arm64／MPS。以 requirements-lock.txt 固定依賴。訓練與評估預設 `--device auto`（CUDA 優先，其次 MPS），不自動退回 CPU。MPS 在無 GPU 權限的沙箱不可用時，改於一般本機 Terminal 執行。

`reports/full/code_snapshot.json` 記錄的是原始正式訓練當時的程式雜湊；之後 `train.py` 加入 CUDA 裝置選擇，因此雜湊不同，模型、資料處理與超參數沒有改變。

thread 排程、MPS kernel 與版本可能造成非逐位一致。重現應核對切分雜湊、設定、選模程序及數值差異，不以不同環境下 checkpoint 檔案 SHA 相同作為唯一條件。
