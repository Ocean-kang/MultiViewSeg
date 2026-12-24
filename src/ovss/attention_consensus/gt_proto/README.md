# Step25 · GT Mask 语义原型对齐

从 MultiViewSeg 根目录解压，只新增 src/ovss/attention_consensus/gt_proto/。依赖原仓库的 consensusalign、e2_t3、e2_t3_fast、现有 Python 环境和模型缓存。请在含 e2_t3_fast 的版本上运行。未修改训练器、原评测器、配置或现有输出。无需 COCO caption、head 缓存或 E2-T3 权重。

## 实验边界

使用 COCO-Stuff 训练掩码和已知的 171 类词表。B1 使用真实配对。P1–P3 在 CPU 上分别用 seed+101 和 seed+202 打乱两侧，模态内部保持对应，传入 ConsensusAlign.fit 的行仅含特征，anchors=None，不再用 fitting_data 拆半。训练是原型对应未知的受控实验。GT 分类监督、共享词表和 CLIP 文本预训练仍然存在。原型恢复在拟合类别上测量，跨数据集也可能有同义词或类别重叠，不等于未见类评测。

|组|视觉侧|文本侧|拟合|
|---|---|---|---|
|B1|全量均值|MPNet|配对 T→V 中心化 Ridge，λ=0.01，仅 seed_0|
|P1|全量均值|MPNet|单对 ConsensusAlign|
|P2|全量均值|MPNet、CLIP-L/14、DistilRoBERTa|1×3|
|P3|12 个采样均值|同 P2|12×3|

图像 RGB 与掩码同步缩放至 448×448，图像双三次插值，掩码最近邻。每个 14×14 网格保留单类覆盖率 ≥0.90 的 patch，255 计入分母但不参与投票。每个 patch 归一化后累加，最终单位化。另按类用随机优先级蓄水池保存最多 4096 个 FP16 patch，默认占约 1 GiB 主存及磁盘。每个 seed 从该池独立生成 12 组每类 256 个样本，类内不足才有放回。视角在一次拟合内固定。类别缺失时查看 counts.json，禁止用验证集补齐。文本使用 Global to Dense 的 14 个模板，训练和评测相同，逐条单位化后平均再归一化。视觉原型直接按 GT 汇总，WP 内部仍有原仓库的几何初始化聚类。

## 1. 环境和数据

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
D=src/ovss/attention_consensus/gt_proto
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0
export RUN=coco171 PAMR=0
export METHODS="B1 P1 P2 P3" SEED_INDICES="0" BENCHMARKS="voc20"
bash "$D/run.sh" selftest
```

训练默认从 data/coco_stuff164k/images/train2017/*.jpg 和 data/coco_stuff164k/annotations/train2017/*_labelTrainIds.png 读取同名训练对。实际默认取仓库 coco_stuff171.local.json 的 val2017 同级目录。需要全套训练标注，仅有 val2017 不够。训练和评测类别顺序以该配置引用的 classes 文件为准。评测使用原仓库各数据集配置。

根据实际情况在 check 前选择设置，后续命令沿用同一环境。

```bash
# 仅当默认目录不正确时，路径指向含文件的 train2017 文件夹
# export TRAIN_IMAGES=/path/to/images/train2017 TRAIN_MASKS=/path/to/annotations/train2017
# 已转成连续 0..170 + 255 的同名 .png（无 _labelTrainIds 后缀）
# export MASK_SUFFIX=.png MASK_FORMAT=train171
# 原始 COCO-Stuff 0..181，11 个空缺 ID，255 为 ignore 的同名索引 PNG
# export MASK_SUFFIX=.png MASK_FORMAT=raw182
```

仅支持上述零基语义索引图。不能直接使用 RGB panoptic、实例 ID 或一基标签。不要仅根据最大 ID 猜测编码方式。raw182 选项只影响训练，验证集仍须符合原 Fast Eval 配置。

```bash
bash "$D/run.sh" check
bash "$D/run.sh" probe
```

selftest 使用合成数据和真实 WP 求解器，检查采样、掩码阈值、两侧独立置换、三种映射形状、快速与逐路分数、分块合并等。check 检查训练对、可用的 COCO 验证 ID 交集及各评测集首个样本。probe 另加载真实 DINOv2 和文本模型。模型缓存不足时需让服务器能访问对应权重。

## 2. 单个 seed、VOC20

```bash
bash "$D/run.sh" prepare
bash "$D/run.sh" train
bash "$D/run.sh" alignment
MAX_IMAGES=8 bash "$D/run.sh" ovss
bash "$D/run.sh" ovss
bash "$D/run.sh" summary
```

prepare = classes + visual。MAX_IMAGES 仅限制分割评测，不能缩小用于产生 171 类原型的训练集。只验证模型及小批数据请用 probe。首次 prepare 需要遍历全部训练图像。预处理途中中断需要重新跑未完成的 visual 阶段，成功的权重和缓存会复用。

## 3. 全量执行

```bash
export SEED_INDICES="0 1 2 3 4"
export BENCHMARKS="voc20 context59 coco_stuff171 cityscapes ade150 voc21 context60"
bash "$D/run.sh" check
bash "$D/run.sh" all
```

all 按顺序运行 prepare、train、alignment、ovss、summary。可从单 seed 的 VOC20 扩展，自动补齐文本、权重和结果。仅运行 P3 可设置 METHODS=P3。单独增加数据集时先跑 classes。默认 SKIP_EXISTING=1 跳过已完成分割，设为 0 重新评测。不同任务不要同时写同一 RUN 的相同文件。

## Fast Eval 与结果

复用 e2_t3_fast 的 ranks、retrieve、windows、samples、merge_logits、metrics 及数据集路径解析。跨方法和 seed 共享 DINOv2 前向，按类别分块上采样。P1–P3 利用原生映射 W=Fv·B·Ftᵀ 中 Ft 的列正交性，先算归一化视觉低维投影，再与平均的低维文本向量点积。不会误用 768 维满秩正交近似。每个模型在对齐时检查全部类别，分割时检查首批至多 64 个 patch，与逐路原生计分最大误差须 ≤1e-4。B1 直接与 Ridge 转换并归一化的文本向量点积。

默认根目录为 outputs/ah_consensusalign_multiview/gt_proto/coco171/。

- experiment.json、counts.json、visual.pt、pool.pt、text/ 为配置、统计与缓存。
- P3/seed_0/model.pt 包含原仓库的因子，可用 ConsensusAlign.load 和 interface 取得原生矩阵。B1 为单独的 Ridge 权重字典。
- 每组每种子 alignment.json 保存 V2T/T2V 的 R@1/5/10、FOSCTTM、Mean Rank、MRR 和 Hungarian 准确率。检索率、准确率取 0 到 1。对齐均使用同一全量视觉均值作查询，P3 也一样。raw_geometry 是映射前按真实类别恢复的 linear CKA、k=10 邻居重叠率与 CKNNA，仅做诊断。
- 各数据集 *_dense.json 保存 mIoU、像素准确率（均为百分数）、逐类 IoU 和混淆矩阵。PAMR=1 另带 _pamr。抽样结果带 _smokeN，汇总排除。
- summary.csv 为每个所选方法、种子的记录，summary.json 为均值、总体标准差、样本数和缺失列表。仅对所选 benchmark 全部齐备的 seed 计算 avg_mIoU。再次汇总同一 RUN 将更新该组汇总，按当前环境变量选择范围。

## 参数与排错

- 默认 LATENT_DIM=64、CLUSTERS=10、RESTARTS=100、ITERATIONS=100、WP_WORKERS=4、WP_THREADS=4。拟合在 CPU 上进行。进程受限时在首次运行前设 WP_WORKERS=1。
- 默认 BATCH_IMAGES=16、WORKERS=4、CROP_BATCH_SIZE=4、CLASS_CHUNK=30。显存不足可先把两项 batch 降到 4 和 1。PAMR=1 要求 CLASS_CHUNK 为 30 的倍数。BG_THRESHOLD 只适用于 VOC21、Context60。
- TAU、VIEWS、DRAW、POOL_CAP、LATENT_DIM、求解器、数据路径或阈值改变时换新 RUN，避免旧缓存混入。相同路径文件内容如被替换也应换新 RUN。
- 传回分析只需 summary.csv、summary.json、counts.json、experiment.json 和各组 seed 目录的 JSON。无需发送权重与特征缓存。
