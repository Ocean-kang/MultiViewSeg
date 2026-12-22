# E2-T3 Fast Evaluation

针对 Ocean-kang/MultiViewSeg 的 e209d3a85fca7e5914233224a8e656b1bfaaec6f。补丁仅新增 src/ovss/attention_consensus/e2_t3_fast/。保留原版训练、原评测入口、36 路 native mapping 的指标和每个 seed 的独立分割结果。需要仓库原有 Python 环境，无新增第三方依赖。

## 安装与首次运行

在服务器上把 ZIP 放在仓库根目录。以下命令都在仓库根目录执行。如果已有同名模块，请先核对版本，unzip -n 会保留已有文件。

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n e2_t3_fast.zip
D=src/ovss/attention_consensus/e2_t3_fast
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
bash "$D/run.sh" selftest
BENCHMARKS=voc20 SEED_INDICES=0 bash "$D/run.sh" check
SEED_INDICES=0 BENCHMARKS=voc20 VERIFY_ROWS=128 VERIFY_IMAGES=4 bash "$D/run.sh" verify
```

selftest 只用合成数据，覆盖分块检索、并列名次、缺失 caption、正交与非正交矩阵、滑窗、背景阈值。check 检查 checkpoint、manifest 路径、文本原型、各数据集第一对图像与标签。完整索引与 sidecar 校验在 alignment 加载时执行。verify 对真实验证集的前 N 行与前 M 张图做原版对照，任一误差超限会以非零状态结束。单独运行可用 verify_alignment 或 verify_ovss。前 N 行仅在该子集内部检索，不可与全量 R@K 比较。若要特意测多个分块，可将 IMAGE_BLOCK=37 CAPTION_BLOCK=113 设在 verify 前。

默认读 outputs/ah_consensusalign_multiview/e2_t3/seed_0/model.pt 及 text/<ds>/*.pt 与其 meta，另需 configs/attention_consensus_e2_t3/val/e2_t3.json 和原来的数据与 DINOv2 缓存。缺少类别原型时只需调用原版 classes，例如

```bash
BENCHMARKS="voc20 context59 coco_stuff171 ade150" bash src/ovss/attention_consensus/e2_t3/run.sh classes
```

## 正式运行

```bash
export SEED_INDICES="0 1 2 3 4"   # 单 seed 改成 0
export BENCHMARKS="voc20 context59 coco_stuff171 cityscapes ade150 voc21 context60"
export MODE=fast PAMR=0
bash "$D/run.sh" alignment
bash "$D/run.sh" ovss
bash "$D/run.sh" summary
```

只评测分割可直接执行 ovss。多个 seed 放在同一条命令中，分割时同一批 crop 只编码一次。Alignment 仍独立评测每个 seed 的 36 组 head × text，逐组复用投影，避免堆叠 36 份全库分数。每个文本编码器共享归一化后的 pooled 与 flat 两套文本。报告的汇总是 36 个指标的算术平均，未新增图像级融合指标。

## 输出和可调参数

默认 OUT_ROOT 为 outputs/ah_consensusalign_multiview/e2_t3_fast，下一层按 MODE 分目录。正式文件为 fast/seed_0/alignment.json、fast/seed_0/voc20_dense.json 等，汇总在 fast/summary.json。verify 写到 fast/verify/。MAX_IMAGES 或 MAX_ROWS 大于 0 时生成带 smoke 后缀的抽样结果，原版汇总脚本会忽略这些文件。每张卡并行评测时请分配不同 seed 的 alignment 或不同 BENCHMARKS 的 ovss，同一目标不可并发写入。汇总等全部完成后再运行。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| SOURCE_ROOT | outputs/ah_consensusalign_multiview/e2_t3 | 已训练的 seed 目录和 text 目录所在位置 |
| MANIFEST_ROOT | configs/attention_consensus_e2_t3 | 读取其下 val/e2_t3.json |
| DATA_ROOT | data | 原分割数据根目录 |
| DEVICE | cuda:0 | 使用 CUDA 可见设备的逻辑编号 |
| MODE | fast | fast、exact、reference |
| IMAGE_BLOCK / CAPTION_BLOCK | 2048 / 8192 | fast 的 GPU 检索分块。显存不足可用 512 / 2048 |
| CROP_BATCH_SIZE / CLASS_CHUNK | 4 / 30 | DINO 编码批量与 GPU 滑窗类别块。PAMR=0 时可改为 2 / 15 节省显存 |
| PAMR / BG_THRESHOLD | 0 / 未设置 | PAMR 保留每 crop 融合后再细化的顺序，类别块需为 30 的倍数。阈值仅用于 voc21、context60 |
| PREFETCH / PROFILE | 1 / 0 | 提前解码一张图和标签。PROFILE=1 记录分阶段同步计时，会影响吞吐 |
| MAX_ROWS / MAX_IMAGES | 0 / 0 | 分别限制 alignment、ovss 样本数，0 表示全量 |
| SKIP_EXISTING | 0 | 1 跳过已存在的非空正式 JSON。换权重、数据或协议后请用新 OUT_ROOT 或关闭跳过 |

## 一致性和性能

fast 使用 FP32 投影，关闭 TF32。DINOv2 保留上游原本的 autocast。FOSCTTM 保留原随机排列与 midrank。双向分块检索合并前 11 名，遇到跨越 1、5、10 截断线的并列时重建对应行并在 CPU 上完整 argsort。浮点矩阵乘法可能导致极接近的分数换序。exact 对 Alignment 缓存 GPU 投影，两个方向独立计算并使用完整 CPU argsort。reference 调用仓库的 CPU 指标函数和原分割 predictor。exact 并不保证 CPU 与 GPU 逐比特一致。

fast 的 OVSS 先检查 36 个方阵的 ||WWᵀ−I||F / √768，最大值超过 1e-4 就用 exact。正交情况下将三组文本原型反投影后按 head 求均值，保持 12 个中心化均值，不对融合后的原型二次归一化。首批检查原版评分，最大误差超过 1e-4 切换为 exact，再失败则终止。exact 按每个 head 的三路映射批量执行完整投影与归一化。查看 scoring_mode 了解实际路径。verify 每批都比对 patch 分数，并要求像素一致率至少 99.99%、mIoU 绝对差不超过 0.01 个百分点、FOSCTTM 差不超过 1e-5、Mean Rank 差不超过 0.1、Recall 比例差不超过 1e-4。若失败，先用 MODE=exact 重试对应 verify 阶段，再用 reference 排查。抽样通过无法保证全量严格相同。

同一 seed 和相同图片上进行实际计时。比较 elapsed_seconds 和 images_per_second。计时不含加载模型和建立原型，包含首批对照和图像读取。多 seed 计时表示整组共享耗时。verify 会额外执行原版，耗时不能用于测速。

```bash
for mode in reference fast; do
  MODE=$mode SEED_INDICES=0 BENCHMARKS=voc20 MAX_IMAGES=50 SKIP_EXISTING=0 bash "$D/run.sh" ovss
done
PROFILE=1 BENCHMARKS=voc20 MAX_IMAGES=50 SEED_INDICES=0 bash "$D/run.sh" ovss
PYTHONPATH="$PWD/src" python -B -m ovss.attention_consensus.e2_t3_fast.benchmark
```

最后一条只测合成 Patch Token 的评分模块，使用 4×1024×768、3 次预热、12 次中位数，排除模型加载、DINOv2、滑窗和数据读取。直接调用 Python 模块也可运行各阶段，例如 PYTHONPATH="$PWD/src" python -B -m ovss.attention_consensus.e2_t3_fast selftest。切回原版可直接运行原先的 e2_t3/run.sh。
