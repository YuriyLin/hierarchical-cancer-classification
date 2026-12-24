"""Verify per-image test predictions and produce the final comparison artifacts."""
from collections import Counter
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageOps
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score

from multicancer.data import digest,validate

OUT=Path('reports/final')
RUNS=Path('runs')
RECORDED=False
SKIP_IMAGES=False


def write_csv(path,rows,fields):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def matrix_plot(matrix,names,exp,normalized,split='test'):
    values=matrix/matrix.sum(1,keepdims=True) if normalized else matrix
    fig,ax=plt.subplots(figsize=(15,13))
    im=ax.imshow(values,cmap='Blues',vmin=0,vmax=1 if normalized else None)
    ax.set(xticks=range(26),yticks=range(26),xticklabels=names,yticklabels=names,
           xlabel='Predicted',ylabel='True',title=f'{split.title()} confusion matrix: {exp} | n={matrix.sum():,} | '+('row-normalized' if normalized else 'counts'))
    plt.setp(ax.get_xticklabels(),rotation=90,fontsize=9)
    plt.setp(ax.get_yticklabels(),fontsize=9)
    for i in range(26):
        for j in range(26):
            if (normalized and (i==j or values[i,j]>=.03)) or (not normalized and matrix[i,j]>0):
                label=f'{values[i,j]*100:.1f}' if normalized else str(matrix[i,j])
                limit=.5 if normalized else matrix.max()/2
                ax.text(j,i,label,ha='center',va='center',fontsize=6,color='white' if values[i,j]>limit else 'black')
    fig.colorbar(im,ax=ax,label='Fraction of true class' if normalized else 'Images')
    prefix='confusion' if split=='test' else 'validation_confusion'
    fig.tight_layout();fig.savefig(OUT/f'{prefix}_{exp}_{"normalized" if normalized else "counts"}.png',dpi=150);plt.close(fig)
    with (OUT/f'{prefix}_{exp}_{"normalized" if normalized else "counts"}.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['true / predicted']+names)
        for name,row in zip(names,values):w.writerow([name]+row.tolist())


def diverse_errors(exp,predictions,records):
    errors=sorted((r for r in predictions if r['true']!=r['predicted']),key=lambda r:float(r['confidence']),reverse=True)
    used_groups=set();classes=Counter();selected=[]
    for r in errors:
        group=records[r['path']]['group']
        if group in used_groups or classes[r['true']]>=2:continue
        used_groups.add(group);classes[r['true']]+=1
        selected.append({'path':r['path'],'group':group,'true':Path(r['true']).name,
                         'predicted':Path(r['predicted']).name,'confidence':float(r['confidence'])})
        if len(selected)==12:break
    write_csv(OUT/f'error_examples_{exp}.csv',selected,['path','group','true','predicted','confidence'])
    write_csv(OUT/f'all_errors_{exp}.csv',errors,['path','true','predicted','confidence','correct'])
    if SKIP_IMAGES:
        if not (OUT/f'error_examples_{exp}.png').exists():raise ValueError('Saved error gallery missing; provide data/full images or restore the tracked gallery')
        return errors,selected
    fig,axes=plt.subplots(3,4,figsize=(14,11))
    for ax in axes.flat:ax.axis('off')
    for ax,r in zip(axes.flat,selected):
        with Image.open(Path('data/full')/r['path']) as im:ax.imshow(ImageOps.exif_transpose(im).convert('RGB'))
        ax.set_title(f'T: {r["true"]}\nP: {r["predicted"]} ({r["confidence"]:.3f})',fontsize=9)
    fig.suptitle(f'{exp}: high-confidence test errors | distinct image groups, max 2 per true class',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(OUT/f'error_examples_{exp}.png',dpi=140);plt.close(fig)
    return errors,selected


def main():
    selection=json.loads((OUT/'selection_before_test.json').read_text())
    status_path=RUNS/'evaluation_status.json' if RECORDED else OUT/'evaluation_status.json'
    status=json.loads(status_path.read_text())
    if status['state']!='completed':raise ValueError('Test evaluation incomplete')
    manifest=json.loads(Path('data/full_manifest.json').read_text());validate(manifest)
    if digest('data/full_manifest.json')!=selection['manifest_sha256']:raise ValueError('Manifest changed')
    classes=manifest['classes'];names=[Path(c).name for c in classes];indices={c:i for i,c in enumerate(classes)}
    expected={r['path']:r for r in manifest['records'] if r['split']=='test'}
    val_expected={r['path']:r for r in manifest['records'] if r['split']=='val'}
    summaries=[];all_predictions={};details={};per_class=[];organ_rows=[]
    for selected in selection['checkpoints']:
        exp=selected['experiment'];run=RUNS/f'final_test_{exp}'
        training=RUNS/f'formal_{exp}'
        with (training/'predictions.csv').open(newline='') as f:val_predictions=list(csv.DictReader(f))
        if len(val_predictions)!=len(val_expected) or {r['path'] for r in val_predictions}!=set(val_expected):
            raise ValueError('Validation coverage mismatch')
        if any(r['true']!=val_expected[r['path']]['label'] for r in val_predictions):raise ValueError('Validation label mismatch')
        vy=[indices[r['true']] for r in val_predictions];vp=[indices[r['predicted']] for r in val_predictions]
        if abs(accuracy_score(vy,vp)-selected['validation']['accuracy'])>1e-10 or abs(f1_score(vy,vp,labels=list(range(26)),average='macro',zero_division=0)-selected['validation']['macro_f1'])>1e-10:
            raise ValueError('Validation metric mismatch')
        vm=confusion_matrix(vy,vp,labels=list(range(26)))
        if not np.array_equal(vm,np.loadtxt(training/'confusion_matrix.csv',delimiter=',',dtype=int)):raise ValueError('Validation confusion mismatch')
        for normalized in [False,True]:matrix_plot(vm,names,exp,normalized,split='validation')
        if (training/'errors.png').exists():shutil.copyfile(training/'errors.png',OUT/f'validation_errors_{exp}.png')
        metrics=json.loads((run/'metrics.json').read_text())
        if metrics['checkpoint_sha256']!=selected['checkpoint_sha256'] or (not RECORDED and digest(selected['checkpoint'])!=selected['checkpoint_sha256']):
            raise ValueError('Checkpoint changed')
        if metrics['manifest_sha256']!=selection['manifest_sha256'] or metrics['split']!='test':raise ValueError('Wrong test provenance')
        with (run/'predictions.csv').open(newline='') as f:predictions=list(csv.DictReader(f))
        if metrics['samples']!=len(expected):raise ValueError('Test sample count mismatch')
        if len(predictions)!=len(expected) or {r['path'] for r in predictions}!=set(expected):raise ValueError('Test coverage mismatch')
        for r in predictions:
            if r['true']!=expected[r['path']]['label']:raise ValueError('True label mismatch')
        truth=[indices[r['true']] for r in predictions];pred=[indices[r['predicted']] for r in predictions]
        accuracy=accuracy_score(truth,pred);f1=f1_score(truth,pred,labels=list(range(26)),average='macro',zero_division=0)
        if abs(accuracy-metrics['accuracy'])>1e-10 or abs(f1-metrics['macro_f1'])>1e-10:raise ValueError('Metric recomputation mismatch')
        matrix=confusion_matrix(truth,pred,labels=list(range(26)))
        if not np.array_equal(matrix,np.loadtxt(run/'confusion_matrix.csv',delimiter=',',dtype=int)):raise ValueError('Confusion matrix mismatch')
        for normalized in [False,True]:matrix_plot(matrix,names,exp,normalized)
        errors,examples=diverse_errors(exp,predictions,expected)
        mistakes=[{'true':names[i],'predicted':names[j],'count':int(matrix[i,j]),'true_class_fraction':float(matrix[i,j]/matrix[i].sum())}
                  for i in range(26) for j in range(26) if i!=j and matrix[i,j]>0]
        mistakes.sort(key=lambda r:r['count'],reverse=True)
        write_csv(OUT/f'confusion_pairs_{exp}.csv',mistakes,['true','predicted','count','true_class_fraction'])
        report=json.loads((run/'classification_report.json').read_text())
        for c in classes:
            r=report[c];per_class.append({'experiment':exp,'class':Path(c).name,**{k:r[k] for k in ['precision','recall','f1-score','support']}})
        organs=sorted({str(Path(c).parent) for c in classes})
        cross_organ=sum(Path(r['true']).parent!=Path(r['predicted']).parent for r in errors)
        for organ in organs:
            rows=[r for r in predictions if str(Path(r['true']).parent)==organ]
            organ_rows.append({'experiment':exp,'source_family':Path(organ).name,'images':len(rows),
                               'accuracy':sum(r['true']==r['predicted'] for r in rows)/len(rows)})
        summaries.append({'experiment':exp,'best_epoch':selected['best_epoch'],
                          'val_accuracy':selected['validation']['accuracy'],'val_macro_f1':selected['validation']['macro_f1'],
                          'test_accuracy':float(accuracy),'test_macro_f1':float(f1),'test_images':len(predictions),'test_errors':len(errors),
                          'train_val_seconds_5_epochs':selected['epoch_train_val_seconds']})
        details[exp]={'top_confusions':mistakes[:10],'cross_source_family_errors':cross_organ,
                      'within_source_family_errors':len(errors)-cross_organ,'examples':examples}
        all_predictions[exp]={r['path']:r for r in predictions}
        shutil.copyfile(run/'classification_report.json',OUT/f'classification_report_{exp}.json')
    write_csv(OUT/'comparison.csv',summaries,list(summaries[0]))
    write_csv(OUT/'per_class_test.csv',per_class,['experiment','class','precision','recall','f1-score','support'])
    write_csv(OUT/'source_family_test.csv',organ_rows,['experiment','source_family','images','accuracy'])
    bc=Counter()
    for path in expected:
        b=all_predictions['B'][path];c=all_predictions['C'][path]
        bc[(b['true']==b['predicted'],c['true']==c['predicted'])]+=1
    summary={'created_at':datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),'manifest_sha256':selection['manifest_sha256'],
             'selected_before_test':selection['selected_experiment_before_test'],'comparison':summaries,'errors':details,
             'B_C_paired_counts':{'both_correct':bc[(True,True)],'only_B_correct':bc[(True,False)],
                                  'only_C_correct':bc[(False,True)],'both_wrong':bc[(False,False)]},
             'checks':['complete same 25399 test paths, no duplicate predictions','complete same 25576 validation paths', 'truth matches manifest',
                       'checkpoint and manifest SHA256 match pre-test selection','metrics recomputed from predictions',
                       'confusion counts match predictions','manifest image groups do not cross splits'],
             'patient_leakage_excluded':False}
    summary['report_mode']='recorded predictions; checkpoint binaries not reverified' if RECORDED else 'fresh evaluation outputs; checkpoint binaries verified'
    summary['error_gallery_mode']='reuse saved figures' if SKIP_IMAGES else 'render from raw dataset images'
    (OUT/'results.json').write_text(json.dumps(summary,indent=2))
    plot_comparison(summaries)
    make_report(summary,selection,organ_rows)
    print(json.dumps(summaries,indent=2),flush=True)


def plot_comparison(rows):
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));x=np.arange(3)
    for ax,metric,title in zip(axes,['accuracy','macro_f1'],['Accuracy (%)','Macro-F1']):
        scale=100 if metric=='accuracy' else 1
        for offset,split,color in [(-.18,'val','#497ba8'),(.18,'test','#df9750')]:
            values=[r[f'{split}_{metric}']*scale for r in rows]
            bars=ax.bar(x+offset,values,width=.34,label=split,color=color)
            ax.bar_label(bars,labels=[f'{v:.2f}' if scale==100 else f'{v:.4f}' for v in values],fontsize=8,padding=3)
        ax.set(xticks=x,xticklabels=['A','B','C'],ylim=(0,106 if scale==100 else 1.06),title=title)
        ax.legend(loc='lower right')
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,exp in zip(axes,['A','B','C']):
        h=json.loads((RUNS/f'formal_{exp}/history.json').read_text())
        for split in ['train','val']:
            ax.plot([r['epoch'] for r in h],[r[split]['macro_f1'] for r in h],marker='o',label=split)
        ax.set(title=f'{exp}: learning curves',xlabel='Epoch',ylabel='Macro-F1',xticks=range(1,6));ax.legend()
    fig.tight_layout();fig.savefig(OUT/'learning_curves.png',dpi=160);plt.close(fig)


def make_report(summary,selection,organs):
    rows=summary['comparison'];by={r['experiment']:r for r in rows}
    status_path=RUNS/'training_status.json' if (RUNS/'training_status.json').exists() else Path('reports/full/formal_status.json')
    status=json.loads(status_path.read_text())
    finished=datetime.fromisoformat(status['finished_at']).astimezone(ZoneInfo('Asia/Taipei')).strftime('%Y/%m/%d %H:%M')
    lines=['# Multi-Cancer 正式實驗：驗證與固定測試集結果','',
           f'A／B／C 各 5 epochs，全部訓練成功；{finished}（Asia/Taipei）完成，整體佇列耗時約 '+f'{status["elapsed_seconds"]/3600:.2f} 小時。','',
           '## 評估與選模','',
           '- ImageNet ResNet18 → 26 類，224×224，batch size 16，MPS；A 凍結骨幹、B 全部微調、C 微調＋小幅 affine 增強。',
           '- 固定 train 77,672／val 25,576／test 25,399；26 類皆涵蓋。三組各自從 ImageNet 初始化，使用相同 seed=42、切分與 5 epochs 預算。',
           '- 每組以 validation Macro-F1 最佳選 checkpoint，三組皆為 epoch 4；**測試前已依驗證結果選 B**，見 selection_before_test.json。測試結果不拿來改選 epoch、調參或重切資料。',
           '- 三組均使用各自 best.pt 完整評估固定 test，一張一次、無隨機增強；Macro-F1 固定對全部 26 類平均。下表 Accuracy 為百分比，F1 為 0–1。','',
           '| 實驗 | 最佳 epoch | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test 錯誤張數 | 五 epochs 訓練＋驗證 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["experiment"]} | {r["best_epoch"]} | {r["val_accuracy"]*100:.2f}% | {r["val_macro_f1"]:.4f} | {r["test_accuracy"]*100:.2f}% | {r["test_macro_f1"]:.4f} | {r["test_errors"]:,} | {r["train_val_seconds_5_epochs"]/60:.1f} 分 |')
    lines+=['','時間欄是 history 中各 epoch 訓練＋驗證之和，不含啟動 hash 檢查、最佳 checkpoint 再驗證及匯出；整體 wall time 另見上文。',
            '',f'B 相對 A 的 test Accuracy 差 {(by["B"]["test_accuracy"]-by["A"]["test_accuracy"])*100:+.2f} 個百分點、Macro-F1 差 {by["B"]["test_macro_f1"]-by["A"]["test_macro_f1"]:+.4f}。',
            f'C 相對 B 的 test Accuracy 差 {(by["C"]["test_accuracy"]-by["B"]["test_accuracy"])*100:+.2f} 個百分點、Macro-F1 差 {by["C"]["test_macro_f1"]-by["B"]["test_macro_f1"]:+.4f}。這只是單一 seed、固定切分與指定增強設定的觀察，不能宣稱額外增強普遍有效或無效，也不宣稱差異具統計顯著性。','',
            '![Validation and test comparison](comparison.png)','',
            '## 混淆矩陣與錯誤案例','',
            '每組提供驗證／測試 26×26 原始計數與按真實類別列正規化的 PNG／CSV。圖的 row=true、column=predicted；正規化圖格內數字為百分比，色條為比例。分類名稱對照在 classes.json。驗證結果直接核對既有最佳 checkpoint 的逐圖預測，沒有重跑選模。','',
            '錯誤案例依 softmax confidence 排序，優先顯示不同影像群組、每個真實類別最多 2 張，共最多 12 張；用來展示錯誤型態，並非隨機或具代表性的錯誤比例抽樣。Softmax 分數未校準，不應視為臨床機率，也不能僅憑縮圖斷言標籤錯誤。完整錯誤列表與逐圖預測仍可核對。']
    for exp in ['A','B','C']:
        d=summary['errors'][exp]
        lines+=['',f'### {exp}','',f'錯誤共 {by[exp]["test_errors"]:,} 張：來源大類內混淆 {d["within_source_family_errors"]:,} 張，跨來源大類混淆 {d["cross_source_family_errors"]:,} 張。這裡的來源大類取資料夾定義，不等於病人或唯一器官。','',
                '| 真實 → 預測 | 張數 | 占該真實類別 |','|---|---:|---:|']
        for pair in d['top_confusions'][:5]:
            lines.append(f'| {pair["true"]} → {pair["predicted"]} | {pair["count"]} | {pair["true_class_fraction"]*100:.2f}% |')
        lines+=['',f'測試：[計數矩陣](confusion_{exp}_counts.png) · [列正規化矩陣](confusion_{exp}_normalized.png) · [完整錯誤 CSV](all_errors_{exp}.csv) · [案例路徑與群組](error_examples_{exp}.csv)',
                '',f'驗證：[計數矩陣](validation_confusion_{exp}_counts.png) · [列正規化矩陣](validation_confusion_{exp}_normalized.png) · [既有高信心錯誤圖](validation_errors_{exp}.png)（此驗證圖為原始 top-12，未套用測試案例的群組／類別限額）','',f'![{exp} diverse high-confidence errors](error_examples_{exp}.png)']
    bc=summary['B_C_paired_counts']
    lines+=['','B／C 同圖配對描述：兩者皆正確 '+f'{bc["both_correct"]:,} 張、僅 B 正確 {bc["only_B_correct"]:,} 張、僅 C 正確 {bc["only_C_correct"]:,} 張、兩者皆錯 {bc["both_wrong"]:,} 張。這是描述性計數，沒有把高度相關的圖片當獨立病人進行顯著性檢定。','',
            '## 同源洩漏與結果解讀限制','',
            '1. 發布資料在切分前已用 Keras ImageDataGenerator 旋轉、位移、shear、zoom、水平翻轉及亮度變化，再統一改名。LC25000 來源本身也已從 1,250 張原圖增強為 25,000 張。因此檔案／像素不相同，仍可能源於同一張原圖。',
            '2. 本次移除 1,355 張完全重複；D4 pHash 候選須同來源大類，且通過全圖與前景相關性門檻，之後整個連通群組只屬於一個 split。128,647 張形成 120,638 個影像相似群組；前次 smoke 相關群組只放 train。這降低已偵測的重複／近似洩漏，**不能證明所有衍生圖片都已隔離**。驗證與測試分數接近也不是沒有洩漏的證據，兩者可能同時受同源關聯影響。',
            '3. pHash／相關性會漏掉任意角度旋轉、裁切與變形；較嚴格確認也可能漏判，連通元件仍可能誤合併。影像相似群組不是經驗證的原圖 ID，更不是病人 ID。',
            '4. 聚合集沒有原圖／病人／切片回映；腦 MRI 原始 MAT 有 PID，但聚合 JPEG 不保留映射；腎臟來源移除了 metadata；Cervical 多細胞可來自同一 cluster image，Oral 多圖可來自同一病人。即使完全相同或相近影像不跨 split，同病人的其他切片／細胞仍可能跨集合。',
            '5. 高分可能受預先增強衍生影像、來源染色／背景／邊界痕跡及 CT／MRI／顯微模態差異影響；26 類跨來源分類不能等同於單一模態下的癌症診斷能力。目前無法估計分數中有多少來自同源洩漏，也不能給出任意的扣分校正。沒有外部資料集、病人層級隔離或多 seed 重複，不能推論臨床泛化，也不能從這三組數字推定演算法的普遍優劣。',
            '6. 可支持的結論是「此聚合集、固定切分與單一 seed 下，控制已偵測影像相似群組後的探索性比較」。若要宣稱病人層級效能，需回到原始資料建立可驗證的 patient/slide/source-image mapping，先分組切分再只增強 train，並用獨立來源做外部驗證。',
            '', '來源、原始說明與分組條件見 [來源稽核](../full/source_provenance.md) 及 [完整稽核報告](../full/audit_report.md)。','',
            '## 產物與核對','',
            '- `comparison.csv`／`results.json`：完整比較及配對統計；`per_class_test.csv`：逐類 precision/recall/F1/support；`source_family_test.csv`：逐來源大類 accuracy。',
            '- `runs/final_test_A/` 等保留完整 predictions.csv、原始評估 metrics.json 與 classification_report.json；報告目錄另整理各組矩陣、案例及完整錯誤 CSV。',
            '- 每組均核對 test 的 25,399 個 path 完整一致、無重複預測，真實標籤等於 manifest；從逐圖預測重算 Accuracy、Macro-F1 與矩陣，與評估輸出一致。',
            '- checkpoint SHA256 與測試前選模紀錄一致；manifest SHA256：`'+selection['manifest_sha256']+'`。',
            '- 重建報表：`PYTHONPATH=src MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python scripts/summarize_formal.py`。此指令只讀既有預測，不會重新訓練或重跑測試。']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')
    if RECORDED:
        with (OUT/'comparison.md').open('a') as f:f.write('\n報表重建模式：使用封存的逐圖預測與指標，未重新執行模型推論或驗證 checkpoint 二進位。'+('錯誤圖沿用保存圖片，未重新讀取資料集原圖。' if SKIP_IMAGES else '')+'\n')
    (OUT/'classes.json').write_text(json.dumps(json.loads(Path('data/full_manifest.json').read_text())['classes'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recorded',action='store_true');p.add_argument('--runs-root',type=Path,default=Path('runs'));p.add_argument('--skip-images',action='store_true');p.add_argument('--out',type=Path,default=OUT);a=p.parse_args()
    RUNS=a.runs_root;RECORDED=a.recorded;SKIP_IMAGES=a.skip_images;OUT=a.out
    if SKIP_IMAGES and not RECORDED:raise ValueError('--skip-images requires explicit --recorded mode')
    main()
