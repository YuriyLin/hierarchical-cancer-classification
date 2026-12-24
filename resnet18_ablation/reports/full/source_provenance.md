# 資料來源與洩漏風險稽核

本次依壓縮檔內原始 README 與各來源公開 API 說明核對；原始回應保存於此目錄的 `source_*.json`。原 README 明確記載 Keras ImageDataGenerator：rotation=10°、width/height shift=10%、shear=0.1、zoom=0.1、horizontal_flip=True、brightness=[0.2,1.2]、fill_mode=nearest，之後 resize 512×512 並改名為 subclass_serial.jpg。發布資料已經增強；C 是在此之上額外做訓練集增強。

| 大類 | README 指定來源 | 可核對的來源資訊與風險 |
|---|---|---|
| ALL | [Mehrad Aria](https://www.kaggle.com/datasets/mehradaria/leukemia) | 原來源 3,256 張、89 名疑似 ALL 病人；一人可能多張。聚合集改名後缺少病人映射。 |
| Brain | [Figshare 1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) | 原始 README 確認 233 名病人、3,064 張 T1 contrast-enhanced MRI；原始 MAT 有 cjdata.PID，但此聚合集 JPEG 未附回映，不能直接套用原始分組。 |
| Breast | [Anas Elmasry](https://www.kaggle.com/datasets/anaselmasry/breast-cancer-dataset) | 來源 API description 空白，不能根據類名推測病人或切片分組。 |
| Cervical | [SIPaKMeD](https://www.kaggle.com/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed) | 原來源 4,049 isolated cells，由 966 cluster cell images 裁切；不同 cell 可同源。這些類別也包含正常／良性細胞，不能將全部類名解讀為癌症確診。 |
| Kidney | [CT Kidney](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) | 來源明確寫出 DICOM 病人資訊及 metadata 被刪除，包含 axial/coronal、contrast/non-contrast。相鄰切片可能高度同源；相似圖片隔離不等於病人隔離。 |
| Lung/Colon | [LC25000](https://www.kaggle.com/datasets/biplobdey/lung-and-colon-cancer) | 來源從 750 張肺與 500 張大腸原圖（每類 250 張），經 Augmentor 增強至 25,000；聚合集又做上述增強與改名，可能有兩層衍生關係。 |
| Lymphoma | [Malignant lymphoma](https://www.kaggle.com/datasets/andrewmvd/malignant-lymphoma-classification) | 來源說明不同醫師／地點製備、染色差異大；聚合圖片缺少切片及病人群組。 |
| Oral | [Ashenafi Fasil Kebede](https://www.kaggle.com/datasets/ashenafifasilkebede/dataset) | 原來源 1,224 張，100×／400×，來自 230 名病人；病人可能多圖，聚合集沒有回映。 |

本次使用 RGB pixel SHA256 去重，對標籤衝突的完全相同像素全部隔離（保留原檔及清單）。近似影像先用 D4 旋轉／翻轉不變的 pHash 距離 ≤4 找候選，限定在同一來源大類內，再要求 32×32 灰階影像的亮度不變相關性 ≥0.98、前景相關性 ≥0.95，確認後取連通群組，不跨切分。前景採兩圖亮度 > 各自最大亮度 10% 的聯集。原始僅 pHash 的候選結果保留在 `*_unverified.json`，不作正式切分依據；人工檢查發現該方法會誤連不同解剖平面的 MRI／CT，因此加入上述確認。

近似群組仍可有誤判，也會漏掉任意角度旋轉、平移、裁切、shear、zoom 的衍生圖片，較嚴格的相關性確認亦可能增加漏判。不能從流水號推測原圖或病人分組，亦不能把整個器官資料夾當成病人群組。此處的「確認」指影像相似條件，不代表已驗證原始影像或病人身份。

**正式 A/B/C 的可支持結論：此聚合資料內、控制已偵測影像相似群組後的探索性比較。無法支持嚴格病人層級泛化，亦未能完全排除預先增強造成的同原圖洩漏。** 若需要這類結論，必須回到原始資料建立可驗證的 patient/slide/source-image mapping，或改用有明確群組的資料重新設計實驗。

此限制會與正式結果一併保留，不因高 Accuracy 而省略。原始下載影像不修改；稽核排除只影響 manifest。
