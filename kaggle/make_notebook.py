"""Build kaggle/twostage_kaggle.ipynb from the repo sources (no nbformat needed)."""
import json, os
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src}
cells = [md("# CE6146 Multi-Cancer: flat 26-class vs. organ-first hierarchical classification\nGroup (near-duplicate-aware) split; ResNet-18 and Swin-T; flat, multi-task, two-stage (hard/soft), oracle routing."),
         code("!pip -q install timm --upgrade 2>/dev/null\nimport torch, timm; print(torch.__version__, timm.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU!')"),
         code("%mkdir -p src")]
for f in ["src/__init__.py", "src/data.py", "src/models.py", "src/train.py", "src/leakage.py", "src/explain.py", "run_twostage.py"]:
    cells.append(code(f"%%writefile {f}\n" + (open(os.path.join(root, f), encoding="utf-8").read() or "\n")))
cells += [code("import glob, os\ncands = [d for d in glob.glob('/kaggle/input/**/', recursive=True) if os.path.basename(d.rstrip('/')).lower() in ('multi cancer','multi-cancer')]\nROOT = sorted(cands, key=len)[-1] if cands else '/kaggle/input'\nprint(ROOT)"),
          code('!python run_twostage.py --root "{ROOT}" --archs swin_tiny_patch4_window7_224 --out /kaggle/working/outputs --workers 4'),
          code("import pandas as pd\ndisplay(pd.read_csv('/kaggle/working/outputs/results/twostage_summary.csv').round(4))"),
          code("# keep the download small: drop checkpoints, keep results and figures\n!cd /kaggle/working && rm -rf outputs/checkpoints && zip -qr outputs.zip outputs && ls -lh outputs.zip")]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(here, "twostage_kaggle.ipynb"), "w", encoding="utf-8"), indent=1)
print("wrote", len(cells), "cells")
