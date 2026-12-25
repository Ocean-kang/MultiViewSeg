# Step26 | E2-T3 Temperature Pooling

只新增 src/ovss/attention_consensus/e2_t3_temperature/。适用于已跑过 E2-T3 并包含 e2_t3_fast 的 Ocean-kang/MultiViewSeg。沿用仓库环境，所有命令从仓库根目录执行。

## 安装与首轮

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n step26_e2_t3_temperature.zip
D=src/ovss/attention_consensus/e2_t3_temperature
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export ARMS="raw double t05 t075 t2" SEED_INDICES="0"
export BENCHMARKS="voc20 context59 coco_stuff171 ade150"
export STEP26_ROOT=outputs/ah_consensusalign_multiview/e2_t3_temperature
bash "$D/run.sh" selftest
bash "$D/run.sh" check
```

selftest 运行七组权重、统计量及原仓库 Fast Eval 合成自测。check 读取原版 train 和 val 清单及三个文本缓存，检查图像路径、FP16 预处理、首对分割图像和标签，并用训练集前两张图与原版 encode_views 对照。服务器需可加载 DINOv2 ViT-B/14-Reg。check 通过后执行

```bash
mkdir -p "$STEP26_ROOT"
set -o pipefail
SKIP_EXISTING=1 bash "$D/run.sh" all 2>&1 | tee -a "$STEP26_ROOT/run.log"
```

all 依次准备各组特征和类别原型，再按组训练并运行 Fast Alignment、Fast OVSS、原版 summary 和跨组汇总。可中断后重跑。仅在配置与数据不变时使用 SKIP_EXISTING=1。它只跳过已有非空评测文件。完整特征和模型默认复用。若训练中断后仅剩不完整 checkpoint，先核对该组 models/seed_k 下的文件，改用新的 STEP26_ROOT 可保留旧记录再完整重跑。

## 逐步执行与核验

以下命令是 all 的替代流程。在同一终端保留上述变量。

```bash
bash "$D/run.sh" prepare
bash "$D/run.sh" train
ARMS="raw t05" SEED_INDICES=0 BENCHMARKS=voc20 VERIFY_ROWS=128 VERIFY_IMAGES=4 bash "$D/run.sh" verify
bash "$D/run.sh" alignment
bash "$D/run.sh" ovss
bash "$D/run.sh" summary
```

verify 需要已训练的模型。它会调用 Fast Eval 的 check 及 verify，使用原版 CPU 检索与原版分割作参照，结果写入 eval/fast/verify。ovss、verify 与 all 自动准备类别原型，必要时也可单独运行 classes。受限于显存时可设置 BATCH_SIZE=8、CROP_BATCH_SIZE=2、IMAGE_BLOCK=512、CAPTION_BLOCK=2048、CLASS_CHUNK=15。仅抽样可在单次 alignment 前设置 MAX_ROWS=256 或 ovss 前设置 MAX_IMAGES=10，抽样结果不进入 summary。summary 要求指定的全部组、seed、数据集均有完整的两项评测。

## 数据位置

- BASE_MANIFEST 默认 configs/attention_consensus_e2_t3，需有 train/e2_t3.json、val/e2_t3.json。复用其 row_index 和三路文本 .pt 与 .meta.json。若尚未生成，在已有原版 E2 视觉缓存的前提下运行 bash src/ovss/attention_consensus/e2_t3/run.sh prepare。
- 自动依次尝试 DATA_ROOT（默认 data）下的 train2014、coco2014/train2014、coco2014/images/train2014、coco/train2014、coco/images/train2014、images/train2014。验证集对应 val2014。实际目录不同可指定 TRAIN_IMAGES 和 VAL_IMAGES。DATA_ROOT 也供分割评测使用。
- BASE_CLASSES 默认 outputs/ah_consensusalign_multiview/e2_t3/text。优先复用已有三路类别原型。缺失时调用 e2_t3.encode_classes 一次，在新目录准备各组共享原型。换提示词、索引、模型或复用路径时设置新的 STEP26_ROOT。
- 82,783 + 40,504 张图时，每组 FP16 最终视觉缓存约 2.12 GiB。五组约 10.6 GiB，另需临时文件、模型、36 个映射和日志空间。每 1024 行左右同步一次提取进度。同一组不能同时运行两个写入进程。

```bash
# 只在实际路径符合时使用
export TRAIN_IMAGES="$PWD/data/coco2014/train2014"
export VAL_IMAGES="$PWD/data/coco2014/val2014"
bash "$D/run.sh" check
```

## 实验定义

| ARMS | 每张图中每个 head 在 1024 个 patch 上的权重 |
|---|---|
| raw | softmax(S) |
| double | softmax(softmax(S)) |
| t025 | softmax(S / 0.25) |
| t05 | softmax(S / 0.5) |
| t075 | softmax(S / 0.75) |
| t15 | softmax(S / 1.5) |
| t2 | softmax(S / 2.0) |

S 为最后一层缩放后的 CLS 对 patch 的点积，排除 CLS 和 register keys。相同批次各组共享一次冻结的 DINOv2 前向和 QK 计算，检查阶段单独做原版对照。按权重加和 x_norm_patchtokens 后 L2 归一化并存 FP16。raw 同批重提并独立拟合，以获得同口径统计。只有 prepare 会改变视觉视角。已池化的旧 head*.pt 无法恢复 patch 权重。

沿用 training.train_consensus 的 num_pairs=0、anchors=None、同 seed 互斥两半、uniform、latent 768、30 clusters、30 restarts、batch 10000、100 iterations。比较时核验同一 seed 的划分记录一致。训练每组每个 seed 拟合一次。Fast Eval 固定 MODE=fast、PAMR=0、无额外背景阈值。遇到非正交或评分误差时保留仓库回退 exact 的机制，详见 scoring_mode。推理保持 raw patch 与 36 路等权融合。不同组逐组评测，同组多个 seed 共享分割前向。

## 扩展全部七组和五个 seed

```bash
export ARMS="raw double t025 t05 t075 t15 t2"
export SEED_INDICES="0 1 2 3 4"
SKIP_EXISTING=1 bash "$D/run.sh" all
```

可选七个 benchmark 为 voc20 context59 coco_stuff171 cityscapes ade150 voc21 context60。先核对各数据集配置。扩展后 comparison.csv 和 comparison.json 更新为最近一次汇总的选择，原始各组文件保留。

## 输出与解释

在 STEP26_ROOT 中查看下列文件。

- comparison.csv、comparison.json 汇总指定组。每个 seed 内对 36 个 head × text 映射的检索指标做算术平均。Avg 为当前 BENCHMARKS 的 mIoU 等权平均。各列跨 seed 平均，_std 为样本标准差，单 seed 留空。mIoU 用百分数，Recall 沿用仓库的比例单位。
- 组名/cache/{train,val}/stats.json 按图像平均。entropy 为各头平均归一化熵，effective_patches 为各头的 1/sum(w²) 的均值，head_diversity 为同图不同头的平均余弦距离。汇总使用完整 val 的特征统计，所有 seed 共享，未用 GT 标签或图文对应信息选择温度。
- 组名/models/seed_0/run.json 记录训练划分。组名/eval/fast/seed_0/ 下包含 alignment.json 和各数据集的 *_dense.json，组名/eval/fast/summary.json 为仓库原有汇总。
- 只回传分析所需的小文件可使用以下命令。结果包位于 STEP26_ROOT 的上一级。

```bash
(cd "$STEP26_ROOT" && zip -q ../step26_results.zip comparison.csv comparison.json */cache/*/stats.json */models/seed_*/run.json */eval/fast/summary.json */eval/fast/seed_*/*.json)
```
