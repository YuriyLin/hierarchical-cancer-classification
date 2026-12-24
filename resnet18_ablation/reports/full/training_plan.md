# MPS 計時與正式 A/B/C 實驗計畫

此計畫已依使用者「三組估計在 6 小時內則直接接續」授權啟動。此處保留原啟動計畫；三組現已於 2026/12/14 15:58 全部完成，實際 wall time 約 3.33 小時。固定測試結果見 [最終比較報告](../final/comparison.md)；狀態以 formal_status.json / queue_status.json 為準。

## 實測與預算

- C 完整 epoch：train 77,672 張、val 25,576 張，未限制 batches。
- 訓練 14 分 40 秒，驗證 2 分 03 秒，合計 **16 分 43 秒**；訓練平均 88.22 張／秒。
- Epoch 計時不含啟動時完整性檢查、checkpoint 寫入、最佳 checkpoint 重載後的再次驗證與圖表輸出；正式預算另納入額外驗證、每組 90 秒啟動餘裕，再加整體 30%。
- 計時 C 的 validation Accuracy=96.98%、Macro-F1=0.9699；僅作計時流程紀錄，不是三組正式比較結論。

| 實驗 | 每 epoch 含驗證的時間 | 時間依據 |
|---|---:|---|
| A | 8 分 41 秒 | 200 training batches（3,200 張）吞吐量推估＋C 完整驗證時間 |
| B | 14 分 06 秒 | 200 training batches（3,200 張）吞吐量推估＋C 完整驗證時間 |
| C | 16 分 43 秒 | 完整 epoch 實測 |

| 三組共同 epochs | 含額外成本與 30% 餘裕的總估時 | 是否符合 6 小時 |
|---|---:|---|
| 10 | 8.79 小時 | 否 |
| 5 | 4.51 小時 | 是 |
| 3 | 2.80 小時 | 是 |

選用 **每組 5 epochs**，依序 A → B → C；總估時 **4.51 小時**，含餘裕預計 **2026/12/14 17:09（Asia/Taipei）**完成。A/B 是短測推估；熱降頻及其他應用程式負載可能影響實際耗時。正式佇列以 6 小時實際執行時間為上限，若超時會停止並記錄 failed。

## 共同設定與隔離

- ImageNet 預訓練 ResNet18 → 26 類，224×224、batch size 16、workers 0、MPS、seed 42。
- A：骨幹與 BatchNorm 統計凍結，只訓練分類層。B：全部層微調。C：微調＋訓練集小幅 affine 增強。
- AdamW weight_decay=1e-4，分類層 lr=1e-3；B/C backbone lr=1e-4。
- 三組各自從相同 ImageNet 初始化開始，沒有使用計時 C 或短測 A/B 的 checkpoint 接續訓練。
- 固定 manifest：`data/full_manifest.json`；SHA256 `9fdec42adb5492dc466d767adcd7075a0ea94c5acb50424eec2913935de40dbd`。
- 各組以 validation Macro-F1 最佳選 checkpoint；正式訓練／選模期間不評估 test。
- 來源資料已預先增強且重新命名，本次只有影像相似群組隔離，不能排除所有原始影像／病人層級洩漏。結果須以探索性比較解讀。

## 執行產物與狀態

- 目前佇列為本機獨立程序，關閉這段對話不會主動停止它；執行期間使用 caffeinate 防止閒置休眠。
- 執行狀態：`reports/full/formal_status.json`、`reports/full/queue_status.json`；各組 log：`reports/full/formal_A.log` 等。
- 各組產物：`runs/formal_A/`、`runs/formal_B/`、`runs/formal_C/`。完成後另寫 `reports/full/formal_results.json`。
- 查看狀態：`.venv/bin/python scripts/status_full.py`。不要重複啟動相同佇列。
- 正式完成後，先固定報告設定，再分別評估三組保留測試集；本佇列不會自動查看 test。
- 原始下載及完整稽核見 [audit_report.md](audit_report.md)，來源風險見 [source_provenance.md](source_provenance.md)。
