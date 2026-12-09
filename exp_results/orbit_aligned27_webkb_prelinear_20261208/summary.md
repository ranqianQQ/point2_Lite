# WebKB 首层预投影与 Aligned27

三个数据集均使用 64 维、1 层、1 跳的 IGNN 配置。只在本次训练进程中把 pre_linear 改为 True。复用 False 下的主干和轨道结果，补跑 True 下的主干和轨道结果。每组 10 个固定划分，种子 42–51，最多 2,000 轮，早停耐心值为 60。按验证准确率选取检查点，报告测试集均值 ± 样本标准差。

关闭预投影时，主干先从原属性构造各跳输入，轨道分支直接读取 X。开启时，主干先做 Dropout、线性映射、LayerNorm 和 ReLU，主干传播和 27 个轨道算子共用这份 64 维表示。分支仍在首层融合后加入。

所有差值均按相同划分、种子和划分指纹配对，以百分点计。修正范数比是首层结构增量与首层主干输出的全图 Frobenius 范数比。每个划分测试节点数为 Cornell、Texas 各 37 个，Wisconsin 51 个。

## Cornell

|设置|Accuracy %|Macro-F1 %|修正范数比 %|
|---|---:|---:|---:|
|[False 主干](../c4_small_20261202/cornell/final_base_0.2_0.json)|73.24 ± 4.84|54.72 ± 8.51|—|
|[False + 27](../orbit_aligned27_webkb_20261208/cornell_plainNodefuse_channel_OrbitOperatorAligned27/backbone10-38-27.json)|73.78 ± 6.38|54.59 ± 10.70|45.53|
|[True 主干](cornell_plainNodefuse_channel/backbone10-42-29.json)|67.84 ± 4.12|48.95 ± 7.26|—|
|[True + 27](cornell_plainNodefuse_channel_OrbitOperatorAligned27/backbone10-42-55.json)|68.65 ± 4.45|51.62 ± 8.14|38.50|

|对比|ΔAcc|胜/平/负|ΔF1|胜/平/负|
|---|---:|---:|---:|---:|
|开启后加轨道|+0.81|4/4/2|+2.67|5/0/5|
|关闭时加轨道|+0.54|5/2/3|-0.13|3/0/7|
|主干开启预投影|-5.41|1/0/9|-5.77|2/0/8|
|带轨道模型开启预投影|-5.14|2/2/6|-2.97|3/1/6|
|开启且加轨道相对最初主干|-4.59|1/0/9|-3.10|3/0/7|

### 开启预投影后逐划分结果（%）

|划分|种子|主干 Acc|+27 Acc|ΔAcc|主干 F1|+27 F1|ΔF1|
|---:|---:|---:|---:|---:|---:|---:|---:|
|0|42|70.27|70.27|+0.00|50.67|48.29|-2.38|
|1|43|67.57|72.97|+5.41|46.77|61.28|+14.51|
|2|44|70.27|72.97|+2.70|60.60|54.64|-5.96|
|3|45|75.68|75.68|+0.00|56.57|56.04|-0.52|
|4|46|67.57|70.27|+2.70|53.46|56.22|+2.76|
|5|47|67.57|64.86|-2.70|38.68|37.28|-1.41|
|6|48|67.57|67.57|+0.00|50.96|52.85|+1.89|
|7|49|64.86|64.86|+0.00|49.07|39.96|-9.12|
|8|50|67.57|62.16|-5.41|45.11|61.09|+15.98|
|9|51|59.46|64.86|+5.41|37.63|48.53|+10.91|

## Texas

|设置|Accuracy %|Macro-F1 %|修正范数比 %|
|---|---:|---:|---:|
|[False 主干](../c4_small_20261202/texas/final_base_0.2_0.json)|81.35 ± 6.04|53.82 ± 10.13|—|
|[False + 27](../orbit_aligned27_webkb_20261208/texas_plainNodefuse_channel_OrbitOperatorAligned27/backbone10-38-58.json)|80.81 ± 5.62|54.26 ± 9.39|37.12|
|[True 主干](texas_plainNodefuse_channel/backbone10-43-27.json)|75.68 ± 7.75|47.21 ± 6.75|—|
|[True + 27](texas_plainNodefuse_channel_OrbitOperatorAligned27/backbone10-43-45.json)|76.22 ± 6.84|49.42 ± 7.63|47.71|

|对比|ΔAcc|胜/平/负|ΔF1|胜/平/负|
|---|---:|---:|---:|---:|
|开启后加轨道|+0.54|4/3/3|+2.21|5/0/5|
|关闭时加轨道|-0.54|4/3/3|+0.44|6/0/4|
|主干开启预投影|-5.68|2/1/7|-6.61|3/0/7|
|带轨道模型开启预投影|-4.59|3/0/7|-4.84|3/0/7|
|开启且加轨道相对最初主干|-5.14|3/1/6|-4.40|4/0/6|

### 开启预投影后逐划分结果（%）

|划分|种子|主干 Acc|+27 Acc|ΔAcc|主干 F1|+27 F1|ΔF1|
|---:|---:|---:|---:|---:|---:|---:|---:|
|0|42|78.38|78.38|+0.00|44.69|54.83|+10.14|
|1|43|86.49|81.08|-5.41|53.00|47.96|-5.04|
|2|44|67.57|72.97|+5.41|41.36|48.46|+7.09|
|3|45|83.78|78.38|-5.41|59.29|59.20|-0.10|
|4|46|72.97|72.97|+0.00|41.86|40.97|-0.88|
|5|47|67.57|70.27|+2.70|41.09|53.61|+12.52|
|6|48|67.57|62.16|-5.41|38.98|33.58|-5.40|
|7|49|70.27|81.08|+10.81|47.34|55.74|+8.40|
|8|50|75.68|78.38|+2.70|53.95|47.08|-6.87|
|9|51|86.49|86.49|+0.00|50.57|52.79|+2.22|

## Wisconsin

|设置|Accuracy %|Macro-F1 %|修正范数比 %|
|---|---:|---:|---:|
|[False 主干](../c4_small_20261202/wisconsin/final_base_0.2_0.json)|86.08 ± 5.43|71.95 ± 11.67|—|
|[False + 27](../orbit_aligned27_webkb_20261208/wisconsin_plainNodefuse_channel_OrbitOperatorAligned27/backbone10-39-33.json)|84.71 ± 5.45|66.65 ± 10.76|42.94|
|[True 主干](wisconsin_plainNodefuse_channel/backbone10-44-22.json)|83.92 ± 4.87|63.93 ± 12.73|—|
|[True + 27](wisconsin_plainNodefuse_channel_OrbitOperatorAligned27/backbone10-44-39.json)|82.75 ± 5.37|61.68 ± 12.43|37.66|

|对比|ΔAcc|胜/平/负|ΔF1|胜/平/负|
|---|---:|---:|---:|---:|
|开启后加轨道|-1.18|1/3/6|-2.25|2/1/7|
|关闭时加轨道|-1.37|3/2/5|-5.31|3/0/7|
|主干开启预投影|-2.16|2/2/6|-8.03|2/0/8|
|带轨道模型开启预投影|-1.96|1/2/7|-4.97|3/0/7|
|开启且加轨道相对最初主干|-3.33|2/0/8|-10.28|2/0/8|

### 开启预投影后逐划分结果（%）

|划分|种子|主干 Acc|+27 Acc|ΔAcc|主干 F1|+27 F1|ΔF1|
|---:|---:|---:|---:|---:|---:|---:|---:|
|0|42|76.47|74.51|-1.96|52.70|51.27|-1.42|
|1|43|78.43|78.43|+0.00|52.98|52.98|+0.00|
|2|44|90.20|84.31|-5.88|80.93|71.13|-9.80|
|3|45|90.20|90.20|+0.00|82.01|85.17|+3.17|
|4|46|80.39|90.20|+9.80|47.48|69.38|+21.90|
|5|47|84.31|80.39|-3.92|65.86|51.58|-14.28|
|6|48|86.27|80.39|-5.88|69.75|50.67|-19.08|
|7|49|84.31|82.35|-1.96|73.19|71.96|-1.23|
|8|50|80.39|78.43|-1.96|49.66|48.57|-1.09|
|9|51|88.24|88.24|+0.00|64.71|64.04|-0.66|

## 复现

以下 PowerShell 命令从仓库根目录启动，使用单独的输出目录。

```powershell
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONUTF8='1'
python -B -u -c @'
from dataclasses import replace
from pathlib import Path
import sys
import torch
import train_backbone as tb
from config import WEBKB, MODEL_SETTINGS
torch.set_num_threads(1)
root = Path("exp_results/orbit_aligned27_webkb_prelinear_20261208_rerun")
for name in WEBKB:
    MODEL_SETTINGS[name] = replace(MODEL_SETTINGS[name], pre_linear=True)
    for variant in ("plainNodefuse_channel","plainNodefuse_channel_OrbitOperatorAligned27"):
        print("START", name, variant, flush=True)
        if list((root / f"{name}_{variant}").glob("backbone*.json")):
            raise RuntimeError(f"Existing records for {name} {variant}")
        sys.argv = ["train_backbone.py", "--datasets", name, "--variant", variant,
                    "--device", "cuda:0", "--max-epochs", "2000", "--final-test-only",
                    "--output", str(root / "backbone.json")]
        tb.main()
    print("FINISHED", name, flush=True)
'@
```
