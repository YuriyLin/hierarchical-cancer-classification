# Multi-Cancer：CNN 分類表現與錯誤分析

CE6146 Introduction to Deep Learning 期末專題，2026/12/17 報告。組員：**115527006 劉棓嘉、115527001 林佑城**。

本專題研究 CNN 在 Multi-Cancer 的分類表現、哪些影像類別容易混淆，以及資料特性如何限制結果解讀。以 ImageNet 預訓練 ResNet18 的 A／B／C 實驗支持分析，並檢查重複與同源洩漏風險。正式實驗與固定測試評估已完成。

**研究問題：** CNN 分類得如何？哪些影像類別容易混淆？資料特性如何限制結果可信度？

題目已於 2026/12/15 確認，見 [專題範圍](../報告/專題說明.md)。[AI 使用紀錄](../報告/AI使用紀錄.md) 為待學生核對的草稿。

英文版共 22 頁，沒有附錄，預計主講 12:30、Q&A 2:30，實際需演練確認。[原中文版本](slides/README.md) 保留為歷史草稿。

## 執行前先確認位置

先在 Terminal 切換到 `研究專案/` 再執行指令。要讀報告，請從 [報告入口](../報告/README.md) 開始。

## 成果

| 實驗 | 設定 | 最佳 epoch | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| A | 凍結骨幹及 BatchNorm 統計 | 4 | 93.15% | 0.9306 | 93.45% | 0.9336 |
| B | 全模型微調 | 4 | 98.36% | 0.9835 | **98.63%** | **0.9859** |
| C | 微調＋額外 affine 增強 | 4 | 98.13% | 0.9811 | 98.47% | 0.9848 |

三組各 5 epochs，seed=42；測試前依驗證 Macro-F1 選定 B。Test 共 25,399 張，各組以選定 checkpoint 完整評估一次。本次增強未改善整體指標，這不代表增強普遍無效，也未證明模型差異具統計顯著性。

- [英文簡報](../報告/Multi-Cancer_English_2026-12-17.pptx)、[英文逐頁講稿](../報告/英文講稿.md)、[英文 Q&A](../報告/問答準備.md)、[投影片預覽](slides/en/README.md)
- [完整比較、混淆矩陣與錯誤案例](reports/final/comparison.md)、[比較 CSV](reports/final/comparison.csv)
- [完整稽核報告](reports/full/audit_report.md)、[資料卡與來源](docs/DATA_CARD.md)、[重現說明](docs/REPRODUCIBILITY.md)

**解讀範圍：資料集內的探索性比較。** 資料發布前已增強並重新命名，缺少病人／原圖回映。去重與相似群組隔離仍可能漏掉同原圖衍生影像、同病人切片或細胞。高分及 Val/Test 接近都不能證明沒有洩漏，不能直接代表新病人或臨床泛化。

## 資料與切分

來源：[Kaggle Multi Cancer v3](https://www.kaggle.com/datasets/obulisainaren/multi-cancer/data)。8 個來源大類、26 個子類別，混合血液細胞、MRI、CT 及組織病理影像，亦包含正常與良性類別。

| 稽核項目 | 數量 |
|---|---:|
| 原始圖片 | 130,002 |
| 無法解碼／相同像素標籤衝突 | 0／0 |
| 完全重複移除 | 1,355 |
| 保留圖片 | 128,647 |
| 確認相似群組 | 120,638 |
| Train／Val／Test | 77,672／25,576／25,399 |

使用像素 SHA256 去重。近似候選採 D4 pHash（Hamming ≤4），限定同來源大類，再要求全圖相關性 ≥0.98、前景 ≥0.95，最後以連通群組整組切分。固定 seed=42，5-fold 分組分層使用 3/1/1 folds；先前 smoke 看過的 309 個群組只進 train。這些群組沒有經過病人身分驗證。

固定 manifest SHA256：

```text
9fdec42adb5492dc466d767adcd7075a0ea94c5acb50424eec2913935de40dbd
```

## 環境與安裝

實測平台為 Apple Silicon MacBook M1 Pro、arm64 Python **3.11.18**、PyTorch **2.15.0**、torchvision **0.29.2**，使用 MPS。完整版本鎖定於 requirements-lock.txt。以專案 `.venv` 執行，無需修改系統 Python。

以下指令皆在 repository 根目錄執行，需先備妥 `uv`：

```bash
make setup
source .venv/bin/activate
make test
python scripts/check_environment.py
```

若獨立 Python 出現 HTTPS 憑證錯誤，此 Mac 可用 `export SSL_CERT_FILE=/etc/ssl/cert.pem`。MPS 不可用時訓練會明確失敗；CPU 僅用於單元測試或明確指定 `--device cpu` 的實驗。

## 快速重建既有報表

這條路徑不下載原始資料、不載入模型、不重新推論，適合核對報告數字：

```bash
make replay
```

驗證快照雜湊後，還原固定切分至 `data/`，還原六組 Val/Test 預測與訓練紀錄至 `recorded_runs/`，再重算指標與矩陣。錯誤案例圖沿用已保存圖片，報表會註明封存模式。這不等同重新驗證 checkpoint 二進位；`recorded_runs/` 與重訓的 `runs/` 分開。

## 從固定切分完整重訓

以乾淨 checkout 執行。資料約 9.26 GB 壓縮下載，解壓後約 9 GB，另需環境與輸出空間：

```bash
make restore       # byte-for-byte 相同 manifest，不還原 run 輸出
make download      # Kaggle v3 下載、解壓與 CRC 檢查
make train         # A/B/C 各 5 epochs，MPS、batch size 16
make evaluate      # 各組最佳 validation Macro-F1 checkpoint 評估 test
make report        # 新報告輸出至 reports/reproduced/
```

權重及逐圖結果在 `runs/formal_A/`、`runs/final_test_A/` 等；新選模紀錄與報告放在 `reports/reproduced/`，不覆寫原始 `reports/final/`。已有 run 目錄時程式拒絕覆寫，請用乾淨 checkout。MPS 不保證跨版本逐位一致；應保留版本、切分雜湊、seed、初始化與設定。

本機原始三組訓練 wall time 約 **3 小時 20 分**。C 完整 epoch 含驗證實測 **16 分 43 秒**；耗時受機型、負載與資料快取影響。`make status` 可查看新訓練狀態；長時間執行可用 `caffeinate -i make train`。

## 共同訓練設定

- ImageNet ResNet18，分類層 512→26，224×224，ImageNet normalization。
- AdamW，weight decay=1e-4，分類層 lr=1e-3；B/C 骨幹 lr=1e-4。
- Batch size=16、workers=0、seed=42、每組 5 epochs，各自從 ImageNet 初始化。
- C 只在 train 加入旋轉 ±10°、平移 ±5%、縮放 0.95–1.05；Val/Test 無隨機增強。A/B 無額外線上增強，但發布資料本身已增強。
- 完整 Val Macro-F1 決定最佳 checkpoint；Macro-F1 固定對全部 26 類平均，未預測到的類別 F1=0。

## 檔案結構

```text
src/multicancer/       資料檢查、ResNet18 訓練與評估
scripts/              下載、完整稽核、重訓、測試與報表工具
tests/                凍結骨幹、分組、完整性與還原保護測試
artifacts/            固定 manifest、封存預測及 SHA256 索引
reports/full/         資料分布、來源、稽核及原始訓練摘要
reports/final/        已公布指標、矩陣與錯誤案例
slides/               PPTX、預覽、講稿、原始碼與影像來源
docs/                 重現流程與資料卡
data/ runs/           本機影像與模型輸出，不納入 Git
```

不包含 Kaggle token、完整影像資料集、模型權重、虛擬環境或大型稽核 cache。圖像及原始資料來源見 [NOTICE.md](NOTICE.md)，引用資訊見 [CITATION.cff](CITATION.cff)。
