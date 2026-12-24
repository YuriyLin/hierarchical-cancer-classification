# 資料卡

[Multi Cancer Dataset, Kaggle v3](https://www.kaggle.com/datasets/obulisainaren/multi-cancer/data)，作者 Obuli Sai Naren，DOI [10.34740/KAGGLE/DSV/3415848](https://doi.org/10.34740/KAGGLE/DSV/3415848)。

壓縮檔 9,255,283,684 bytes，SHA256 `522e8845539048d45b4ad8ed6d146ef889b14e3b9a66836af79a364d61f10fe7`。含 130,002 張影像及 README；24 類各 5,000 張，Oral 兩類各 5,001 張，額外 2 張 `.bak.jpg` 與原圖同組且在 train。

全部可解碼；129,999 張 512×512，3 張 640×640，全部 RGB。去除 1,355 張完全重複，無相同像素跨標籤衝突。固定切分 77,672／25,576／25,399 張，均涵蓋 26 類。

資料混合不同器官、模態與正常／良性／異常類別，不能把 26 類全稱為 26 種癌症。來源大類不是病人群組，也未必等於單一器官。

| 大類 | 子類數 | 原始來源 |
|---|---:|---|
| ALL | 4 | [Mehrad Aria ALL](https://www.kaggle.com/datasets/mehradaria/leukemia) |
| Brain | 3 | [Figshare Brain Tumor](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) |
| Breast | 2 | [Anas Elmasry Breast](https://www.kaggle.com/datasets/anaselmasry/breast-cancer-dataset) |
| Cervical | 5 | [SIPaKMeD](https://www.kaggle.com/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed) |
| Kidney | 2 | [CT Kidney](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) |
| Lung/Colon | 5 | [LC25000](https://www.kaggle.com/datasets/biplobdey/lung-and-colon-cancer) |
| Lymphoma | 3 | [Malignant Lymphoma](https://www.kaggle.com/datasets/andrewmvd/malignant-lymphoma-classification) |
| Oral | 2 | [Ashenafi Fasil Kebede Oral](https://www.kaggle.com/datasets/ashenafifasilkebede/dataset) |

聚合 README 記錄先做 rotation、shift、shear、zoom、horizontal flip、brightness augmentation，再 resize 與重新命名。LC25000 來源也已先增強。原始 MRI MAT 雖有 PID，本聚合集缺少回映；Kidney 來源移除 metadata；多個細胞或切片可能來自同病人／原圖。

相似群組隔離降低已偵測洩漏，但不能保證病人、切片或原圖層級隔離，也不能估計分數中有多少來自洩漏。結果僅供此資料集內探索性比較。完整來源說明見 [source_provenance.md](../reports/full/source_provenance.md)。
