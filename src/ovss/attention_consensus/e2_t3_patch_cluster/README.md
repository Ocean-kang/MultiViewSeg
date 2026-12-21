# E2-T3 · Patch Token Clustering (K=12)

该补丁只新增 src/ovss/attention_consensus/e2_t3_patch_cluster/。已有训练、alignment、类别文本、Raw Patch OVSS 和汇总阶段仍由相邻 e2_t3/run.sh 执行。不会写回原脚本或原始 manifest。不包含模型、数据或新的训练器。

## 1. 放置与检查

先将 ZIP 上传到 ~/code/oymk/。使用原先跑通 E2-T3 的服务器环境。

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n ../e2_t3_patch_cluster_k12.zip
S=src/ovss/attention_consensus/e2_t3_patch_cluster/run.sh
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0
export SEED_INDICES=0 PAMR=0
export MODES="size random partition" TAG=k12
bash "$S" test
bash "$S" inspect
bash "$S" check
```

- test 只用合成数据，支持 CPU 和 CUDA。若未安装 SciPy，跳过可选的 HeadMatch。
- inspect 检查基线启动器、Bash 语法、两份 manifest、12 个视觉文件和文本缓存路径，不加载模型。
- check 在 train 和 val 各抽最多 8 张，加载真实 DINOv2 权重，核对图像顺序和 Head 0 余弦相似度，执行所选聚类方法。不会训练或生成完整缓存。静态检查无法证明基线内部遵守零配对协议。

## 2. 执行

```bash
# 所选方法共享一次 DINOv2 前向和 K-Means。显存不足可以减小 BATCH_SIZE。
BATCH_SIZE=16 WORKERS=4 bash "$S" prepare

# 先验证主方法，再跑其他两组。命令前设置的 MODES 只对该条命令生效。
MODES=size bash "$S" train
MODES=size bash "$S" alignment
MODES=size bash "$S" classes
MODES=size bash "$S" ovss
MODES=size bash "$S" summary

for stage in train alignment classes ovss summary; do
  MODES="random partition" bash "$S" "$stage" || break
done
```

也可在检查通过后用下面的单条命令替代以上分阶段运行，不要重复执行两套流程。

```bash
BATCH_SIZE=16 WORKERS=4 bash "$S" all
```

默认沿用原始 E2-T3 的 benchmark 列表、PCA 和 WP 参数。运行前请检查 shell 没有遗留其它实验的环境变量。SEED_INDICES 控制拟合，CLUSTER_SEED 默认 123，控制逐图初始化和对照组。只补做更多训练 seed 时复用已生成的缓存。

```bash
for stage in train alignment ovss summary; do
  MODES=size SEED_INDICES="1 2 3 4" bash "$S" "$stage" || break
done
```

用相同原始 split、seed 和评测设置比较 Raw。训练日志应显示默认 disjoint 训练划分为 41391 张视觉图、41392 组文本，交集和 anchors 都为 0。注意原始 train 缓存通常有 82783 行，val 有 40504 行。聚类保留原始缓存全部行及顺序，仍由原训练器切分，不能手工提前去掉一半行。确认 12×3 路映射、共享维度 768、WP clusters/restarts 30/30、batch 10000、iterations 100。若实际日志不同，停止并核对原始实验设置。该包无法在未知版本上强制改写训练器内部行为。

## 3. 方法和产物

每张图使用 DINOv2 ViT-B/14-Reg 的 x_norm_patchtokens，输入 448×448，排除 CLS 和 4 个 register。逐图对 1024 个 token 在单位球面上做 K-Means++ 初始化和 20 次迭代，余弦分配。空簇从有多余成员的簇移入拟合较差的 patch。最后用未做额外 L2 归一化的原始 patch 均值作为 token。输出 FP16，每路 [N,768]。

| MODES 名称 | 输入与编号 |
|---|---|
| size | 按区域大小降序，同面积保留簇号顺序 |
| random | 同一批中心按图像 ID 独立重排 |
| partition | 打乱每张图的 patch 归属，逐簇保留 size 的成员数，再做均值 |
| headmatch | 可选，最大化 CLS 对各簇的注意力质量，使用 SciPy Hungarian 一一匹配，仅排序 |

默认三组训练输入不使用 attention 做聚类。额外计算最后一层 CLS-to-patch attention 用于核对原特征行序和可选的 HeadMatch。若需要第 4 组，可在首次 prepare 前设置 export MODES="size random partition headmatch"，或另外执行下列独立实验。

```bash
TAG=k12_hm MODES=headmatch bash "$S" check
TAG=k12_hm MODES=headmatch bash "$S" all
```

结果位于 outputs/ah_consensusalign_multiview/e2_t3_patch_cluster/<TAG>/<mode>/。

- cache/{train,val}/head00.pt 至 head11.pt 沿用原有键名，每行是一个聚类视角。image_ids.npy 记录行序，metrics.npy 记录每张图的指标，diagnostics.json 提供列名、均值和最低参考余弦。
- manifests/{train,val}/e2_t3.json 保留原始文本路径和视角键。fit/ 对应基线 OUT_ROOT，通常含 seed_0/model.pt、alignment.json 和各 *_dense.json。
- pair_cosine_distance 是 12 个向量不同编号间 1−cos 的均值。boundary_fraction 是 4 邻域标签不同的边占比。它们不等同于已校验的历史 HISD 口径或连通区域数。另有簇内相似度、归一化面积熵、最小簇大小、最大簇占比和单点簇比例。
- 82783+40504 行时每组视觉缓存约 2.12 GiB。三组一起准备建议为特征及暂存预留 12 GiB 以上，另留模型与评测空间。每 64 批保存进度，重新执行同一条 prepare 可续跑。避免并发写同一个 TAG。更换模式集合、随机种子、数据、预处理或代码时换 TAG。不要手改 ready 文件。

## 4. 服务器接口与排错

按历史 E2-T3 接口开发，未在你的服务器检出版本上实际运行。若 inspect 或 check 失败，勿跳过核验。

- 期望已有 configs/attention_consensus_e2_t3/{train,val}/e2_t3.json，内含 12 条以 head00.pt 至 head11.pt 结尾的视觉路径和三路文本文件。支持仓库相对路径、manifest 相对路径和绝对路径。原始 head00.pt 应为普通 [N,768] tensor。BASE_MANIFEST_ROOT 可指定已有配置根。分割所需 prompt 与数据集仍按原 E2-T3 配置。
- 启动器按历史 OUT_ROOT、MANIFEST_ROOT 两个独立变量在内存里替换目录，再由 bash -c 执行原阶段。原文件不变。若本地变量不同，先检查下面的输出，再按实际含义设置 BASE_OUT_VAR 和 BASE_MANIFEST_VAR。仅支持通过上述两个变量管理目录的启动器。检查失败时不要把基线原始特征覆盖成聚类特征。

```bash
grep -nE 'OUT_ROOT|OUT_DIR|MANIFEST|CONFIG_ROOT|e2_t3.json|num.pairs' src/ovss/attention_consensus/e2_t3/run.sh
head -n 65 configs/attention_consensus_e2_t3/train/e2_t3.json
```

- COCO_ROOT 下默认查找 annotations/captions_{train,val}2014.json 与 train2014、val2014 或 images/ 下相应文件夹。也可独立设置 TRAIN_ANN、VAL_ANN、TRAIN_IMAGES、VAL_IMAGES。图片 ID 读取自 images 字段，不读取 caption 内容作为特征。DINO_REPO 可指向本地 torch hub 源码，默认优先检测缓存。
- 默认检测 ID 升序和 COCO JSON 原序。若原缓存顺序自定义，设置 TRAIN_IDS 和 VAL_IDS 为各自按特征行排列的整数 ID 文本文件或 JSON 数组。默认 RESIZE=square，若基线先等比缩放短边再中心裁剪，可设 RESIZE=crop。余弦阈值 0.95 是工程自检值，不能证明两个预处理完全相同。提取时每行都检查，未通过请先核对图像、权重、特征层和预处理。

```bash
export COCO_ROOT=../Talking2dino/Talk2DINO/data/coco2014
export DINO_REPO="$HOME/.cache/torch/hub/facebookresearch_dinov2_main"
bash "$S" check
```

本地已验证合成张量的 CPU/CUDA 主三组、空簇修复、模拟缓存读写、错序拒绝和阶段参数。测试使用模拟编码器和模拟的基线调用，尚未验证真实数据、原仓库 Bash 执行、可选 SciPy 匹配及实际 mIoU。
