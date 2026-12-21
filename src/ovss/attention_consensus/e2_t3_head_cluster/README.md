# Step20 · E2-T3 Head Feature Clustering

本包仅提供聚类模块、Step18 张量适配函数、离线缓存工具和测试。没有修改仓库中的训练、推理或配置文件。当前没有拿到服务器上的 Step18 源码，以下变量名是接入示例。检查脚本能定位候选代码行，不能自动确认接入成功。没有附带模型、数据或训练结果。

## 1. 解压与只读检查

将 ZIP 放入服务器 ~/code/oymk/。第一次解压使用 -n 防止覆盖已有文件。若目标目录已有同名旧版本，先另行保留旧版本，再解压到空目录。

~~~bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
unzip -n ../step20_e2_t3_head_cluster.zip
D=src/ovss/attention_consensus/e2_t3_head_cluster
python -B "$D/test_cluster.py"
python -B "$D/check.py"
~~~

check.py 包含测试和源码位置提示，只运行第二条 Python 命令也可以。找不到 Step18 时请检查原有 HISD 目录是否在当前分支。核心只依赖 NumPy，PyTorch 张量和 .pt 读取需要已有的 PyTorch。无需新增 sklearn、SciPy 或训练依赖。

## 2. 首选接入方式，在原 Step18 已完成划分之后替换一次选择操作

1. 沿用 Step18 的样本划分、图像顺序、文本编码器、seed index 和特征缓存。把下方分支放在已有的 12 头特征构造完成后、HISD 选择 5 个 head 和 PCA 之前。全局拟合不能吃到 82,783 行完整缓存、文本侧图像或验证集。
2. 将训练视觉张量整理为 [N,12,768]，H00 到 H11 固定顺序。若原来是 12 个 [N,768] 张量，用 torch.stack(head_list, dim=1) 或 np.stack(head_list, axis=1)。若已是 [12,N,768]，使用 transpose(0,1) 或 np.swapaxes(x,0,1)。不要 reshape 调换轴。
3. 使用原始图像 ID 核对划分。文本侧一个 ID 代表一个 caption group，不要传入各自从 0 开始的局部行号。每个 seed 单独拟合、单独存放缓存和结果。以下假定仓库根在 PYTHONPATH 中。
4. 保留原版分支，用环境变量 STEP20_MODE 选择实验。仅在聚类启用时跳过旧的 HISD 选择逻辑。原版输出目录及缓存命名必须随分支隔离，尤其注意旧的 skip_existing 逻辑。

~~~python
import os
from pathlib import Path
from src.ovss.attention_consensus.e2_t3_head_cluster.step18_adapter import make_views

mode = os.getenv("STEP20_MODE")
if mode:
    # 变量名必须映射到 Step18 对应对象。在仓库根启动。
    run_dir = Path("outputs/e2_t3_head_cluster") / mode / f"seed_{seed_index}"
    train5, val5 = make_views(
        train_heads12, val_heads12, train_visual_image_ids, train_caption_group_image_ids,
        mode=mode, output_dir=run_dir, seed=int(seed_index), batch=128,
    )
    # 若 Step18 使用视角列表，可转换为以下结构。若它直接使用三维张量则直接传 train5 / val5。
    train_views = [train5[:, j, :] for j in range(5)]
    val_views = [val5[:, j, :] for j in range(5)] if val5 is not None else None
    # 下游复用原 K=5 的五个槽位及同序的 train / val 键名。
    # 将原训练、缓存、评测和汇总的输出根都指向 run_dir。
else:
    # 在此保留原 Step18 选择代码
    ...
~~~

如果原训练和对齐验证分两个进程，训练阶段传 val_heads12=None。验证阶段加载同一 seed、同一模式的 step20.json。仅图像级验证需要下面的操作。OVSS 保留原版 raw patch 读出，无需重聚类测试图像。

~~~python
import json
from src.ovss.attention_consensus.e2_t3_head_cluster.head_cluster import transform
record = json.loads((run_dir / "step20.json").read_text())
assert record["mode"] == mode
val5 = transform(val_heads12, record["plan"], mode)
~~~

如果原 Step18 仅返回 5 个 head 编号，需把接入点后移到根据编号获取五份特征的位置。均值向量无法用原 head 编号代替。确认后面不再根据旧编号重取原始缓存。若后续代码需要固定的视角名，可保留原 Step18 的 5 个槽位名。聚类成员和中心记录在 step20.json。该文件由适配函数写入，其他实验输出依赖原有脚本的输出参数。已有记录和本次不一致时会拒绝覆盖。

## 3. 备选方式，先生成离线缓存

与上一节二选一。以下文件名是示例，需要替换为服务器已有划分的实际缓存路径。仅支持单一浮点 [N,12,768] 的 .npy、.pt、.pth，字典 .pt 增加 --key heads 并替换真实键名。ID 文件为一维 .npy 或每行一个整数的文本文件。

~~~bash
cd ~/code/oymk/ConsensusAlign
D=src/ovss/attention_consensus/e2_t3_head_cluster
S=outputs/e2_t3_head_cluster/cache/seed_0
python -B "$D/prepare.py" --help
python -B "$D/prepare.py" --train-visual-only --seed 0 \
  --heads /path/to/train_visual_heads.npy \
  --visual-ids /path/to/train_visual_ids.npy --text-ids /path/to/train_caption_group_ids.npy \
  --out "$S/train"
python -B "$D/prepare.py" --plan "$S/train/plan.json" \
  --heads /path/to/val_heads.npy --out "$S/val"
~~~

默认生成三种 Global 对照。逐图实验在两条命令后均添加以下参数，选择新的输出目录，或只读已有 plan.json 生成额外视角。

~~~bash
--modes instance_medoid instance_mean instance_mean_aligned
~~~

检查 DONE 标记和 audit.json。预期训练 n=41391、n_text=41392、overlap=0。未传 ID 时不会验证 overlap，此时不能以程序成功作为严格不配对证据。输出每个模式的 [N,5,768] float32 文件和同名诊断 JSON。41391 行时每种模式约 606 MiB。输出目录必须为新路径。每次使用匹配的划分、视角顺序和计划，不能在验证集重新 fit。

~~~python
import numpy as np
# S 为上面缓存目录的 pathlib.Path，mode 与文件名一致
train5 = np.load(S / "train" / f"{mode}.npy", mmap_mode="r")
val5 = np.load(S / "val" / f"{mode}.npy", mmap_mode="r")
~~~

上面读取结果按第 2 节交回 Step18。离线方式不再调用 make_views。原训练若要求 Tensor，请沿用原缓存加载流程做 dtype 和设备转换，避免原地修改只读映射。

## 4. 运行顺序和核对方法

完成第 2 节或第 3 节接入后再使用以下环境变量。STEP20_MODE 要由接入分支读取。单独 export 不会改变原始脚本。

~~~bash
cd ~/code/oymk/ConsensusAlign
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0 SEED_INDICES=0 PAMR=0
export STEP20_MODE=global_mean
# 在此执行服务器上已验证的 Step18 K=5 训练和评测命令，使用隔离后的输出目录。
# 其余两次分别设置为 global_medoid 和 random_mean，保持划分与超参数一致。
# 恢复 HISD 前执行 unset STEP20_MODE
~~~

先只跑一个模式一个 seed。确认训练使用 5 个 768 维视觉视角和原 3 个文本视角，拼接维度 3840 / 2304，共享维度 768，原对齐聚类数 30、restarts 30、WP 100、batch 10000、num_pairs 0。检查 15 个映射及原始 patch 等权读出，PAMR 关闭。验证只在评测阶段使用配对信息。优先核对 VOC20、Context59、COCO-Stuff171、ADE150 的 mIoU 和 FOSCTTM、Mean Rank，确认 COCO-Stuff 使用既有修正后的标签。完整训练命令及 CLI 名称应以当前 Step18 为准。

| 模式 | 每张图输出五个视角的规则 |
|---|---|
| global_medoid | 视觉训练集平均余弦距离，穷举 792 组候选中心，取原始中心向量 |
| global_mean | 相同全局分组，组内各向量 L2 归一化，求和后再 L2 归一化 |
| random_mean | 用独立 RNG 打乱全局分组标签，固定各槽位簇大小，按同样方式求均值 |
| instance_medoid | 逐图求解，按中心原始编号升序 |
| instance_mean | 逐图求解，按中心原始编号升序，对组内向量做归一化均值 |
| instance_mean_aligned | 逐图均值与训练集参考簇按成员 Jaccard 匹配，穷举 5! 种排列求最大总分 |

全局距离仅从视觉训练集估计。平局取字典序首组，中心保证归属自身，单元素簇的轮廓系数为 0。medoid 保留原向量模长，mean 为单位向量，保留原 E2-T3 的统一归一化。每批在 CPU 用 float32 计算，训练接口返回同设备同 dtype 的 Torch 张量或 NumPy float32。离线输入建议使用 .npy 以便按批读取。

诊断项包括所有原 head 到最近输出视角的平均余弦距离、按图统计的簇内成员对距离、输出视角两两距离、轮廓系数、逐图五个单位视角的奇异值熵指数、每槽平均簇大小与成员计数。它们不等同于像素覆盖率。global_mean 与 global_medoid 的分组相同，因此簇内距离和轮廓系数相同。逐图排序只改变槽位次序，排序前后的集合指标应相同。
