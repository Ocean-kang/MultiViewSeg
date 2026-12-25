# Step29 | Frozen Mapping Re-evaluation

针对 Ocean-kang/MultiViewSeg 主分支 9380a21ed25edf2da63f2bbbb8ba6a46cf1f815c。
只新增 src/ovss/attention_consensus/mapping_reeval/。复用 Step23、Step18、Step15 和原版 E2-T3。
不训练、不执行 image-level alignment、不读取 COCO 特征、不改历史结果。
需要仓库原环境、已有的验证集和配置、类别缓存、DINOv2 权重。双编码器另需 Step15 的 DINOv3 环境。

## 首次执行

把压缩包放在服务器的 ~/code/oymk/ConsensusAlign/，在 Bash 中执行。

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n step29_mapping_reeval_fast.zip
D=src/ovss/attention_consensus/mapping_reeval
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1 DEVICE=cuda:0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export SEED_INDEX=0 CROP_BATCH_SIZE=4 CLASS_CHUNK=30
export METHODS="e2_t3 hisd_max hisd_min independent_ensemble joint"
export BENCHMARKS="voc20 context59 coco_stuff171 ade150"
export MAX_IMAGES=0 SKIP_EXISTING=1
export STEP29_ROOT=outputs/mapping_reeval
bash "$D/run.sh" test
```

继续使用 Step15 的 DINOV3_REPO 和 DINOV3_WEIGHTS。若没设置，run.sh 会检查 ../dinov3 和几个常用权重目录。
找不到时可用以下命令查找，将实际结果分别赋给这两个环境变量。权重必须和训练时相同。

```bash
find "$HOME/code/oymk" "$HOME/.cache/torch" -type f \( -path '*/dinov3/hub/backbones.py' -o -name 'dinov3_vitb16*.pth' \) -print 2>/dev/null
```

DINOV3_REPO 是包含 dinov3/hub/backbones.py 的官方 Git 仓库根目录。沿用原版对源码版本、已跟踪文件和权重哈希的核验。
如果原有变量可用，无需重设。

```bash
bash "$D/run.sh" check
BENCHMARKS=voc20 bash "$D/run.sh" smoke --max-images 32
cat "$STEP29_ROOT/smoke_32/summary.csv"
```

check 检查映射、训练记录、V3 身份、图片和掩码路径、类别顺序与缓存，不加载视觉模型。smoke 才实际运行视觉前向。
默认四个数据集共 20 行，正式运行和续跑用同一命令。

```bash
mkdir -p "$STEP29_ROOT/logs"
set -o pipefail
bash "$D/run.sh" all --max-images 0 2>&1 | tee -a "$STEP29_ROOT/logs/full.log"
cat "$STEP29_ROOT/full/summary.csv"
cat "$STEP29_ROOT/full/macro_avg.csv"
cat "$STEP29_ROOT/full/delta_vs_e2_t3.csv"
```

## 可选执行方式

```bash
# 不依赖 DINOv3 的三组
METHODS="e2_t3 hisd_max hisd_min" bash "$D/run.sh" all --max-images 0
# 随后恢复默认五组，只补齐缺失组，并汇总本次指定的所有组
bash "$D/run.sh" all --max-images 0
# 七个数据集
BENCHMARKS="voc20 context59 coco_stuff171 ade150 cityscapes voc21 context60" bash "$D/run.sh" all --max-images 0
# 仅重建当前选择的汇总，要求相应 JSON 均已存在
bash "$D/run.sh" summary --max-images 0
```

Python 等价入口为 PYTHONPATH="$PWD/src" python -u -B -m ovss.attention_consensus.mapping_reeval all。
自测入口为同包的 mapping_reeval.selftest。直接调用 Python 需自行设置 V3 路径。
显存不足可设 CROP_BATCH_SIZE=1 CLASS_CHUNK=10。每次只处理一个 SEED_INDEX（0 至 4），多个 seed 建议分别指定 STEP29_ROOT。
二次解压时 unzip -n 保留已有文件，更新前核对同名模块。不要并发写同一结果根目录。

## 读取哪些数据

以下表格按 seed 0 展示。每个训练目录读取 run.json、native_mappings/index.json 以及对应的全部 .pt。
按 vision__text.pt 在当前目录查找，避免旧绝对路径失效。无需 model.pt。
比对实际 seed、训练图像索引哈希和两侧训练 ID 集合哈希，这些来自 run.json，不逐行重读 model.pt。
HISD 若保留 selection.json 还会验证选择模式。V3 优先读取 run.json 指向的训练 manifest，失效时尝试 configs/attention_consensus_e2_v2_t3/train/。

| 方法 | 训练目录 | 映射 |
|---|---|---:|
| e2_t3 | outputs/ah_consensusalign_multiview/e2_t3/seed_0 | 36 |
| hisd_max | outputs/ovss/e2_t3_hisd/instance_k5/seed_0/max/seed_0 | 15 |
| hisd_min | outputs/ovss/e2_t3_hisd/instance_k5/seed_0/min/seed_0 | 15 |
| independent_ensemble | e2_t3 加 outputs/ah_consensusalign_multiview/e2_v2_t3/v3/seed_0 | 36+36 |
| joint | outputs/ah_consensusalign_multiview/e2_v2_t3/joint/seed_0 | 72 |

可覆盖 BASE_OUT_ROOT、HISD_ROOT（到 instance_k5）、DUAL_ROOT（到 e2_v2_t3）、DATA_ROOT（默认 data）。
CLASS_ROOT 默认 BASE_OUT_ROOT/text。每个数据集的子目录需要 mpnet.pt、clip_vitl14.pt、distilroberta.pt 及其 .meta.json。
只有缺缓存时才需单独生成。为避免改写原有数据，可在新的空目录重建后统一指定 CLASS_ROOT。

```bash
export CLASS_ROOT=outputs/mapping_reeval/class_cache
bash src/ovss/attention_consensus/e2_v2_t3/run.sh classes
```

## 评测与结果

- 所有实验共享每批冻结的原始 patch 特征。HISD 使用 rank00 至 rank04，不再选择注意力头。12 视角调用现有 Fast Scorer，5 视角复用 HISD 原始打分器并按相同原理预投影三个文本空间。正交性或首批数值检查超过 1e-4 时回退。每个 JSON 的 scorers 记录实际模式及误差。
- 固定 PAMR 关闭、无额外注意力、无手动背景阈值，窗口 448、步长 224、最大宽度 2048。两分支各自上采样到 448，再等权平均，复用 Fast 滑窗与类别分块。全数据集混淆矩阵计算 mIoU（百分制）。未使用 patch 纯度过滤像素。
- metrics.py 是 Step28 本地版本的逐字节副本，避免服务器未安装 Step28 时引入依赖。Dense 统一用 32×32 网格。双分支对 28×28 的 V3 类别分数做双线性插值后和 V2 等权平均，align_corners=False。报告的是融合网格指标，不是 V3 原生 patch 指标。
- GT 同步最近邻变换，重叠区域按窗口中点分配，中心在图内且同类覆盖至少 157/196 像素。P2T 在全部类别上按有效 patch 平均，Within-P2T 只在多类图片的有效类别中比较，T2P 为图内排序错误率并按有效图像类别对等权。并列计半，分母为零记 null。三项在 0 到 1 之间，越小越好。
- full 和 smoke_N 分开保存。每个 方法/seed_0/数据集.json 保存类别 IoU、混淆矩阵、分母和来源。summary.csv 为逐组长表，macro_avg.csv 对所选数据集等权，缺值不强行平均。delta_vs_e2_t3.csv 使用方法减基线，mIoU 正值和排序误差负值代表改善。summary.json 汇总三张表。没有选择 e2_t3 时差值表仅有表头。
- 重跑时按方法和数据集跳过已完成 JSON，核对映射、文本、配置、样本路径及文件大小和修改时间。中断时未完成的数据集从头执行。汇总会检查各组分母。每次仅汇总本次选择，其他逐项 JSON 保留。输入变化时优先换 STEP29_ROOT。--redo 或 SKIP_EXISTING=0 只重算本次选择的 Step29 结果。
- 比较 Step28 时先核对类别、有效 patch 数和样本数。Step28 Global 使用不同视觉模型与文本接口，作为外部参照，未自动并入五组结果。
