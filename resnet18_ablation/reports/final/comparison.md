# Multi-Cancer 正式實驗：驗證與固定測試集結果

A／B／C 各 5 epochs，全部訓練成功；2026/12/14 15:58（Asia/Taipei）完成，整體佇列耗時約 3.33 小時。未發現訓練 traceback、非有限 loss 或 MPS 執行錯誤。

## 評估與選模

- ImageNet ResNet18 → 26 類，224×224，batch size 16，MPS；A 凍結骨幹、B 全部微調、C 微調＋小幅 affine 增強。
- 固定 train 77,672／val 25,576／test 25,399；26 類皆涵蓋。三組各自從 ImageNet 初始化，使用相同 seed=42、切分與 5 epochs 預算。
- 每組以 validation Macro-F1 最佳選 checkpoint，三組皆為 epoch 4；**測試前已依驗證結果選 B**，見 selection_before_test.json。測試結果不拿來改選 epoch、調參或重切資料。
- 三組均使用各自 best.pt 完整評估固定 test，一張一次、無隨機增強；Macro-F1 固定對全部 26 類平均。下表 Accuracy 為百分比，F1 為 0–1。

| 實驗 | 最佳 epoch | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test 錯誤張數 | 五 epochs 訓練＋驗證 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 4 | 93.15% | 0.9306 | 93.45% | 0.9336 | 1,664 | 42.5 分 |
| B | 4 | 98.36% | 0.9835 | 98.63% | 0.9859 | 348 | 73.0 分 |
| C | 4 | 98.13% | 0.9811 | 98.47% | 0.9848 | 388 | 75.9 分 |

時間欄是 history 中各 epoch 訓練＋驗證之和，不含啟動 hash 檢查、最佳 checkpoint 再驗證及匯出；整體 wall time 另見上文。

B 相對 A 的 test Accuracy 差 +5.18 個百分點、Macro-F1 差 +0.0523。
C 相對 B 的 test Accuracy 差 -0.16 個百分點、Macro-F1 差 -0.0010。這只是單一 seed、固定切分與指定增強設定的觀察，不能宣稱額外增強普遍有效或無效，也不宣稱差異具統計顯著性。

![Validation and test comparison](comparison.png)

## 混淆矩陣與錯誤案例

每組提供驗證／測試 26×26 原始計數與按真實類別列正規化的 PNG／CSV。圖的 row=true、column=predicted；正規化圖格內數字為百分比，色條為比例。分類名稱對照在 classes.json。驗證結果直接核對既有最佳 checkpoint 的逐圖預測，沒有重跑選模。

錯誤案例依 softmax confidence 排序，優先顯示不同影像群組、每個真實類別最多 2 張，共最多 12 張；用來展示錯誤型態，並非隨機或具代表性的錯誤比例抽樣。Softmax 分數未校準，不應視為臨床機率，也不能僅憑縮圖斷言標籤錯誤。完整錯誤列表與逐圖預測仍可核對。

### A

錯誤共 1,664 張：來源大類內混淆 1,631 張，跨來源大類混淆 33 張。這裡的來源大類取資料夾定義，不等於病人或唯一器官。

| 真實 → 預測 | 張數 | 占該真實類別 |
|---|---:|---:|
| oral_scc → oral_normal | 481 | 48.15% |
| lymph_mcl → lymph_cll | 155 | 15.53% |
| lymph_fl → lymph_cll | 94 | 9.44% |
| lymph_mcl → lymph_fl | 92 | 9.22% |
| kidney_normal → kidney_tumor | 78 | 10.94% |

測試：[計數矩陣](confusion_A_counts.png) · [列正規化矩陣](confusion_A_normalized.png) · [完整錯誤 CSV](all_errors_A.csv) · [案例路徑與群組](error_examples_A.csv)

驗證：[計數矩陣](validation_confusion_A_counts.png) · [列正規化矩陣](validation_confusion_A_normalized.png) · [既有高信心錯誤圖](validation_errors_A.png)（此驗證圖為原始 top-12，未套用測試案例的群組／類別限額）

![A diverse high-confidence errors](error_examples_A.png)

### B

錯誤共 348 張：來源大類內混淆 333 張，跨來源大類混淆 15 張。這裡的來源大類取資料夾定義，不等於病人或唯一器官。

| 真實 → 預測 | 張數 | 占該真實類別 |
|---|---:|---:|
| kidney_normal → kidney_tumor | 76 | 10.66% |
| oral_normal → oral_scc | 67 | 6.71% |
| oral_scc → oral_normal | 52 | 5.21% |
| cervix_mep → cervix_koc | 25 | 2.50% |
| lung_aca → lung_scc | 25 | 2.65% |

測試：[計數矩陣](confusion_B_counts.png) · [列正規化矩陣](confusion_B_normalized.png) · [完整錯誤 CSV](all_errors_B.csv) · [案例路徑與群組](error_examples_B.csv)

驗證：[計數矩陣](validation_confusion_B_counts.png) · [列正規化矩陣](validation_confusion_B_normalized.png) · [既有高信心錯誤圖](validation_errors_B.png)（此驗證圖為原始 top-12，未套用測試案例的群組／類別限額）

![B diverse high-confidence errors](error_examples_B.png)

### C

錯誤共 388 張：來源大類內混淆 377 張，跨來源大類混淆 11 張。這裡的來源大類取資料夾定義，不等於病人或唯一器官。

| 真實 → 預測 | 張數 | 占該真實類別 |
|---|---:|---:|
| oral_scc → oral_normal | 96 | 9.61% |
| brain_menin → brain_glioma | 95 | 9.53% |
| brain_menin → brain_tumor | 58 | 5.82% |
| lymph_cll → lymph_mcl | 41 | 4.10% |
| lung_aca → lung_scc | 35 | 3.71% |

測試：[計數矩陣](confusion_C_counts.png) · [列正規化矩陣](confusion_C_normalized.png) · [完整錯誤 CSV](all_errors_C.csv) · [案例路徑與群組](error_examples_C.csv)

驗證：[計數矩陣](validation_confusion_C_counts.png) · [列正規化矩陣](validation_confusion_C_normalized.png) · [既有高信心錯誤圖](validation_errors_C.png)（此驗證圖為原始 top-12，未套用測試案例的群組／類別限額）

![C diverse high-confidence errors](error_examples_C.png)

B／C 同圖配對描述：兩者皆正確 24,766 張、僅 B 正確 285 張、僅 C 正確 245 張、兩者皆錯 103 張。這是描述性計數，沒有把高度相關的圖片當獨立病人進行顯著性檢定。

## 同源洩漏與結果解讀限制

1. 發布資料在切分前已用 Keras ImageDataGenerator 旋轉、位移、shear、zoom、水平翻轉及亮度變化，再統一改名。LC25000 來源本身也已從 1,250 張原圖增強為 25,000 張。因此檔案／像素不相同，仍可能源於同一張原圖。
2. 本次移除 1,355 張完全重複；D4 pHash 候選須同來源大類，且通過全圖與前景相關性門檻，之後整個連通群組只屬於一個 split。128,647 張形成 120,638 個影像相似群組；前次 smoke 相關群組只放 train。這降低已偵測的重複／近似洩漏，**不能證明所有衍生圖片都已隔離**。驗證與測試分數接近也不是沒有洩漏的證據，兩者可能同時受同源關聯影響。
3. pHash／相關性會漏掉任意角度旋轉、裁切與變形；較嚴格確認也可能漏判，連通元件仍可能誤合併。影像相似群組不是經驗證的原圖 ID，更不是病人 ID。
4. 聚合集沒有原圖／病人／切片回映；腦 MRI 原始 MAT 有 PID，但聚合 JPEG 不保留映射；腎臟來源移除了 metadata；Cervical 多細胞可來自同一 cluster image，Oral 多圖可來自同一病人。即使完全相同或相近影像不跨 split，同病人的其他切片／細胞仍可能跨集合。
5. 高分可能受預先增強衍生影像、來源染色／背景／邊界痕跡及 CT／MRI／顯微模態差異影響；26 類跨來源分類不能等同於單一模態下的癌症診斷能力。目前無法估計分數中有多少來自同源洩漏，也不能給出任意的扣分校正。沒有外部資料集、病人層級隔離或多 seed 重複，不能推論臨床泛化，也不能從這三組數字推定演算法的普遍優劣。
6. 可支持的結論是「此聚合集、固定切分與單一 seed 下，控制已偵測影像相似群組後的探索性比較」。若要宣稱病人層級效能，需回到原始資料建立可驗證的 patient/slide/source-image mapping，先分組切分再只增強 train，並用獨立來源做外部驗證。

來源、原始說明與分組條件見 [來源稽核](../full/source_provenance.md) 及 [完整稽核報告](../full/audit_report.md)。

## 產物與核對

- `comparison.csv`／`results.json`：完整比較及配對統計；`per_class_test.csv`：逐類 precision/recall/F1/support；`source_family_test.csv`：逐來源大類 accuracy。
- `runs/final_test_A/` 等保留完整 predictions.csv、原始評估 metrics.json 與 classification_report.json；報告目錄另整理各組矩陣、案例及完整錯誤 CSV。
- 每組均核對 test 的 25,399 個 path 完整一致、無重複預測，真實標籤等於 manifest；從逐圖預測重算 Accuracy、Macro-F1 與矩陣，與評估輸出一致。
- checkpoint SHA256 與測試前選模紀錄一致；manifest SHA256：`9fdec42adb5492dc466d767adcd7075a0ea94c5acb50424eec2913935de40dbd`。
- 重建報表：`PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python scripts/summarize_formal.py`。此指令只讀既有預測，不會重新訓練或重跑測試。
