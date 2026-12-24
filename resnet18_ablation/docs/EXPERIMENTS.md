# 實驗紀錄

A：凍結 ResNet18 骨幹及 BatchNorm running statistics，只訓練 13,338 個分類層參數。

B：全部層微調，11,189,850 個可訓練參數。

C：與 B 相同，僅 train 額外使用 ±10° 旋轉、±5% 平移、0.95–1.05 縮放。資料發布前的既有增強不受這個開關控制。

三組皆 ImageNet 預訓練、224×224、batch size=16、workers=0、seed=42、AdamW（weight_decay=1e-4），分類層 lr=1e-3，B/C 骨幹 lr=1e-4，各 5 epochs。各自從相同初始化重新開始，以 validation Macro-F1 選最佳，均為 epoch 4。

測試前選定 B，選模紀錄見 `reports/final/selection_before_test.json`；測試只評估固定模型，沒有以 test 改 epoch 或超參數。正式佇列 2026/12/14 12:38 至 15:58，約 3.33 小時；各 epoch train+val 加總 A 42.5 分、B 73.0 分、C 75.9 分，不含其餘完整性檢查與匯出成本。

原始正式結果見 [比較 CSV](../reports/final/comparison.csv)。只有一個 seed、固定切分與資料集內測試；沒有病人 ID 回映、外部測試或統計顯著性結論。C 比 B 的差異只能代表這組線上增強、預算與 seed。
