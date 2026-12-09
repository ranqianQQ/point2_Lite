# point2_Lite 项目记忆

## 当前定版 Hidden27-QK（2026-12-09）

- 训练入口为 `train_backbone.py`，变体为 `plainNodefuse_channel_OrbitHidden27QK`。参数来自 `config.py` 的 `HIDDEN27_QK`。保留原版 27 种关系、共享投影、关系独立 FiLM、节点级 QK 融合与第一层门控残差，系数为 1。Uniform、Shuffle 仅用于消融。
- 同一批次内，各数据集独立按 10 个划分的平均测试 Accuracy 选择 QK 参数，每个划分用验证集选检查点。此处记录探索性结果。原始记录在 `exp_results/Hidden27_results_20261209_064449/exp_results/orbit_hidden27_tune_fresh/runs/<dataset>/`，同批基线在其 `baseline/` 下。不要混用下方较早批次的基线或历史最高值。

| 数据集 | 结果子目录 | 基线 Acc (%) | QK Acc (%) | QK Macro-F1 (%) |
|---|---|---:|---:|---:|
| roman-empire | node_w32_lr1_s1 | 88.01 | 89.61 | 86.98 |
| chameleon | node_w64_lr2_s1 | 47.08 | 48.54 | 42.22 |
| squirrel | node_w64_lr2_s1 | 42.76 | 44.16 | 36.68 |

- 如需复现实验，可运行 `python train_backbone.py --variant plainNodefuse_channel_OrbitHidden27QK --datasets roman-empire chameleon squirrel --device cuda:0`。该命令只训练 QK。查分时直接读上表对应记录。
- 旧脚本、非当前方案的实验结果及备份包已移到 `archive/20261209/`。清单 `paths.txt` 的每一行都是原项目相对路径。在独立项目副本中按该路径放回所需文件和依赖后再运行历史脚本。旧版 `orbit_hidden_tune.py` 会重跑基线并跨图选参。

## 用户偏好

- 更换辅助方案时直接复用相同条件的基线，默认只训练新方案。不要因为换了方案、结果目录或会话就重新训练基线。
- 优先用本地代码和记录。需要完整实验时跑完固定划分，避免反复做小规模试跑。每张图完成后汇报。
- 如果用户明确要求重新训练，按用户要求执行。改变主干、数据版本、划分、种子或训练配置时，先查找匹配的已有记录，把不同条件的结果分开。

## 已有主干基线

模型为 `plainNodefuse_channel`，使用 `config.py` 原配置和早停，最多 2,000 轮。Chameleon 和 Squirrel 使用 filtered 版本，Actor 使用本地 PyG 版本。固定划分 0–9，种子为起始种子加划分编号。指标为验证集选中的检查点在测试集上的 Accuracy 和 Macro-F1，单位为 %，报告 10 个划分的均值和样本标准差。

| 数据集 | 42–51 Acc | 42–51 Macro-F1 | 1042–1051 Acc | 1042–1051 Macro-F1 |
|---|---:|---:|---:|---:|
| Chameleon | 47.87 ± 4.04 | 42.89 ± 3.25 | 46.18 ± 4.52 | 39.70 ± 4.72 |
| Actor | 37.89 ± 1.52 | 34.94 ± 1.83 | 37.38 ± 1.27 | 34.55 ± 1.72 |
| Squirrel | 43.10 ± 2.54 | 35.35 ± 4.01 | 40.85 ± 1.94 | 33.77 ± 3.08 |
| PubMed | 89.99 ± 0.54 | 未记录 | — | — |
| Cornell | 73.24 ± 4.84 | 54.72 ± 8.51 | — | — |
| Texas | 81.35 ± 6.04 | 53.82 ± 10.13 | — | — |
| Wisconsin | 86.08 ± 5.43 | 71.95 ± 11.67 | — | — |

- WebKB 三图使用 `exp_results/c4_small_20261202/<dataset>/final_base_0.2_0.json`。2026-12-08 已按现有 64 维、1 层、1 跳配置核对 30 个划分的种子与指纹。`baseline_check` 中另有不同配置的结果，使用前需核对配置。
- WebKB 上表为 `pre_linear=False`。仅改成 `pre_linear=True` 的主干基线单独复用 `exp_results/orbit_aligned27_webkb_prelinear_20261208/<dataset>_plainNodefuse_channel/backbone*.json` 的 `records`。种子 42–51，Accuracy / Macro-F1（%）分别为 Cornell 67.84 ± 4.12 / 48.95 ± 7.26，Texas 75.68 ± 7.75 / 47.21 ± 6.75，Wisconsin 83.92 ± 4.87 / 63.93 ± 12.73。
- PubMed 单独读取 `exp_results/26_11_26/pubmed_plainNodefuse_channel/backbone20-59-59.json` 的 `records`，使用 `test_accuracy`。2026-12-08 已核对 6 跳、1 层、种子 42–51 和 10 个划分指纹。该记录缺少 Macro-F1，不为此重跑基线。
- 仓库已有逐划分记录 `exp_results/c4_three_graphs_20261202/<dataset>/test_base_<42或1042>_0.2.json`。文件名中的 0.2 来自旧实验的命名，base 没有结构偏置。按 split、seed 和 split_hash 配对计算差值，不要拿两组种子的总均值去比较单组结果。
- `orbit_baseline.load_baseline(name, seed_base=42)` 读取已有基线。2026-12-07 核对过 42–51 组的 30 个划分，两项测试指标均与旧记录完全一致。
- 42–51 的验证最优主干隐藏表示保存在本地 `topology_cache/orbit_relations_v1/<dataset>/h_<seed>.npy`。仅在新方法确实需要此表示且缓存缺失时，才补缺失的划分。单纯比较指标无需生成表示。
