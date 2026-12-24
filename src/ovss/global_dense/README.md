# 原论文 ConsensusAlign 的下游评测

本目录对应 Ocean-kang/MultiViewSeg 的 e199d25f。仅增加评测代码。使用已有的原版 COCO 7×3 全局训练结果，冻结参数。原论文的图像级评测由 consensusalign-reproduce 负责。此处的 Dense Alignment 和分割属于新增迁移实验。

## 1. 服务器准备

从仓库根目录执行。首次运行需要仓库的 DINOv2 Hub 代码、非 Reg 的 dinov2_vitb14 权重、MPNet 类别缓存或可加载的 MPNet，以及待测数据集。

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n ~/global_consensus_dense.zip
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -B -m ovss.global_dense.selftest -v
find outputs -path '*/seed_??/anchors_0000/model.pt' -print
ROOT=outputs/coco
python -B -m ovss.global_dense --root "$ROOT" --seeds 0 --check
```

若实际 checkpoint 在其他目录，ROOT 指到 seed_00 的父目录。--check 只检查权重和 run.json，包括 seed、两个模态的原始训练行号、7×3 成员、WP 参数、零锚点及 checkpoint 哈希。单独的 summary.json 不含权重。

## 2. 缺少原版权重时

已通过检查可跳过。先检查官方特征。若缺失，按仓库 README 的固定 revision 下载。下列命令将五个 seed 训到独立目录。若之前的任务只是普通中断，可用原目录续跑。若旧记录为 complete 但文件丢失，请使用新目录，保留旧记录。

```bash
consensusalign-data check --manifest configs/coco_train.json
consensusalign-data check --manifest configs/coco_val.json
ROOT=outputs/coco_global_repro
consensusalign-reproduce --plan configs/reproduce_coco.json --dry-run
consensusalign-reproduce --plan configs/reproduce_coco.json --output "$ROOT"
cat "$ROOT/summary.json"
```

原版对 82,783 个 COCO 项做一次随机排列，图像取前 41,391 项，文本取其余 41,392 项。每次拟合一个共享 bridge。21 个原生接口分别做全局验证。下游选用 dinov2_b 和 mpnet 一个接口，不平均不同维度的视觉特征。

## 3. 先验证，再全量评测

```bash
python -B -m ovss.global_dense --root "$ROOT" --seeds 0 --benchmarks voc20 --max-images 32
cat outputs/global_dense/dinov2_b_l2/smoke_32/summary.csv

set -o pipefail
mkdir -p outputs/global_dense
python -u -B -m ovss.global_dense --root "$ROOT" --seeds 0 1 2 3 4 \
  --benchmarks voc20 context59 coco_stuff171 ade150 --device cuda:0 \
  2>&1 | tee outputs/global_dense/official_4.log
cat outputs/global_dense/dinov2_b_l2/full/summary.csv
```

只测一个 seed 时传 --seeds 0。七项评测可在 --benchmarks 后的列表中追加 cityscapes voc21 context60。VOC20、VOC21 使用 src/ovss/configs 下同名 .json，其他数据集使用 .local.json。--data 默认为 data。显存不足可设 --batch 1 --chunk 10。MPNet 依次查找 outputs/global_dense/text 和 outputs/ah_consensusalign_multiview/e2_t3/text 下的 <数据集>/mpnet.pt 与 .meta.json。仅复用类别文本，使用原版映射。缓存缺失时自动编码到前者。缓存不兼容可指定新的 --text outputs/global_dense/text_new。

每次命令写入该次范围的 summary.csv，多 seed 按数据集计算均值和样本标准差。再次运行同一目录会更新汇总和所选 seed 的 JSON。每个 seed 的 JSON 还包含类别 IoU、混淆矩阵、有效计数、配置与权重摘要。正式实验用 --max-images 0，默认已启用。

## 4. 评测口径

- 原版全局 dinov2_b 使用 224 分辨率的 token mean 特征。为对齐项目的分割几何，推理使用 dinov2_vitb14 在 448 窗口中提取 32×32 个 patch，stride 224，最大宽 2048。默认在减去训练均值前做 L2 归一化，对齐原仓库 load_features 的输入尺度。--norm raw 可单独检查去掉此步的影响。每张图共享各 seed 的前向特征。首张图检查原生打分与 NativeMap.similarity 一致性。
- GT 使用最近邻同步缩放，ignore 和 padding 不贡献类别票数。重叠窗按相邻窗口中心的中点划分，归属区只用于 Dense 指标。仅计入中心在有效图像内、单类覆盖至少 157/196 像素的 patch。
- p2t_foscttm 对所有有效 patch 平均全词表错误类别超越 GT 的比例。within_image_p2t_foscttm 只用同图有效 patch 涉及的类别，排除单类图。t2p_ranking_error 对有正负样本的图像类别组合等权平均负样本胜过正样本的比例。并列算半错，分母为空写 null。三项均在 0 到 1 之间，越低越好。
- mIoU 使用 Fast OVSS 的窗口合并与混淆矩阵。在全词表上先双线性上采样，重叠区平均，恢复原图尺寸取 argmax。只按数据集规则忽略无效像素，独立于 patch 纯度筛选。按数据集累计交并，平均并集非空类别的 IoU，再乘 100。关闭 PAMR、注意力修正和手工背景阈值。
- 主实验视觉编码器为非 Reg，原版 E2-T3 常用 Reg。结果包含视觉骨干与文本接口差异，不能单独归因于 head 训练。

## 5. 可选复查旧 Stage A

```bash
python -B -m ovss.global_dense --attached outputs/ovss/consensusalign_dino448_mpnet.pt \
  --seeds 0 --benchmarks voc20
cat outputs/global_dense/dinov2_b448_reg_raw/full/summary.csv
```

此命令假定旧文件来自 seed index 0。若 seed 不匹配请核对原始记录。旧版附加视觉因子需要和原训练特征逐行对应，当前检查无法证明旧特征源图像的顺序正确。旧版使用 448 Reg 和原始 patch 输入。两条结果分开报告。
