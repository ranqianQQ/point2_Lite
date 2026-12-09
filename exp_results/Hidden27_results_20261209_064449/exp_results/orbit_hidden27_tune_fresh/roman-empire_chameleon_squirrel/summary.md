# Hidden27 · node_w64_lr1_s1

Ten validation-selected splits. Mean ± sample SD (%). Deltas in percentage points.

|Dataset|Run|Accuracy|Macro-F1|Residual ratio %|
|---|---|---:|---:|---:|
|roman-empire|Baseline|88.01 ± 0.65|85.00 ± 0.79|—|
|roman-empire|Hidden27|89.55 ± 0.38|86.75 ± 0.72|48.72|
|roman-empire|Shuffle|88.09 ± 0.55|85.12 ± 0.76|56.59|
|roman-empire|Uniform|89.65 ± 0.50|87.00 ± 0.77|47.17|
|roman-empire|Default32|89.61 ± 0.60|86.98 ± 0.67|50.71|
|chameleon|Baseline|47.08 ± 5.21|41.48 ± 4.10|—|
|chameleon|Hidden27|47.92 ± 4.85|42.59 ± 4.19|4.57|
|chameleon|Shuffle|47.08 ± 5.13|40.88 ± 4.39|4.63|
|chameleon|Uniform|48.37 ± 4.82|42.17 ± 4.88|3.53|
|chameleon|Default32|47.42 ± 5.61|41.40 ± 4.86|3.81|
|squirrel|Baseline|42.76 ± 1.67|35.00 ± 4.01|—|
|squirrel|Hidden27|43.51 ± 1.82|36.42 ± 3.69|31.42|
|squirrel|Shuffle|42.52 ± 1.94|34.39 ± 3.86|17.10|
|squirrel|Uniform|44.58 ± 2.21|37.30 ± 3.38|21.88|
|squirrel|Default32|42.43 ± 2.03|36.75 ± 3.32|24.99|

|Dataset|Hidden27 minus|ΔAcc|W/T/L|ΔF1|W/T/L|
|---|---|---:|---:|---:|---:|
|roman-empire|Baseline|+1.54|10/0/0|+1.75|10/0/0|
|roman-empire|Shuffle|+1.46|10/0/0|+1.63|9/0/1|
|roman-empire|Uniform|-0.10|3/1/6|-0.25|2/0/8|
|roman-empire|Default32|-0.06|4/0/6|-0.24|4/0/6|
|chameleon|Baseline|+0.84|5/0/5|+1.11|6/0/4|
|chameleon|Shuffle|+0.84|5/1/4|+1.71|6/0/4|
|chameleon|Uniform|-0.45|2/0/8|+0.42|5/0/5|
|chameleon|Default32|+0.51|6/1/3|+1.19|8/0/2|
|squirrel|Baseline|+0.74|6/1/3|+1.42|7/0/3|
|squirrel|Shuffle|+0.99|7/1/2|+2.03|6/0/4|
|squirrel|Uniform|-1.08|2/0/8|-0.88|5/0/5|
|squirrel|Default32|+1.08|5/2/3|-0.33|4/0/6|
