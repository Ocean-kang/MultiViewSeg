# Prototype Alignment

将 ZIP 从 ConsensusAlign 仓库根目录解压。仅新增 `src/prototype_alignment/`。Linux 下沿用现有 Fast OVSS 环境。
以下命令从仓库根目录运行。默认使用可见 GPU 的 cuda:0。可使用 CUDA_VISIBLE_DEVICES 选择物理 GPU。
不调用 fit、adapt、校准、PAMR、分割预测或后处理。

## 1. 指定已有权重

```bash
cd ~/code/oymk/ConsensusAlign
conda activate /home/master/software/oymk/consensusalign
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export DEVICE=cuda:0
ROOT=outputs/ah_consensusalign_multiview/e2_t3
M="$ROOT/seed_0/native_mappings"
python -B -m prototype_alignment.selftest -v
python -B -m prototype_alignment check-mapping --mapping "$M" --seed-indices 0
python -B -m prototype_alignment check --mapping "$M" --benchmarks voc20 --seed-indices 0
```

也可通过 `bash src/prototype_alignment/run.sh <stage> ...` 启动。check-mapping 只需要权重，用固定合成输入检查 Fast 对 DenseScorer 的误差。若同级存在 model.pt，额外检查两种加载方式的输出绝对误差不超过 1e-5。check 会额外检查文本缓存与第一张图片及掩码。

- --mapping 可传 native_mappings、seed_0、model.pt 或包含 seed_N 的父目录。传 seed 目录或多 Seed 根目录时优先加载 native_mappings，缺失时加载 model.pt。
- native_mappings 必须包含同一个训练 Seed 的 36 个 head__text.pt，含 mean_x、mean_y、weight、vision、text、seed。检查同一 head 的 mean_x 和同一 encoder 的 mean_y 完全一致。按 index.json 中的顺序读取，忽略其中过期的绝对地址。没有索引时使用文件名排序。
- --text-root 默认为实验根目录的 text/，不存在时尝试标准 E2-T3 的 text/。其下应有 voc20/mpnet.pt 等文件，且各文件含 .pt.meta.json 旁文件。复用原有文本张量，不更换提示词，也不重新编码。
- --data-root 默认为 data。按 Fast Eval 使用 src/ovss/configs/voc20.json，其余读取 <benchmark>.local.json。CPU 可传 --device cpu。
- 若之前设置了 SEED_INDICES、MAX_IMAGES 或 BENCHMARKS，可用对应命令行参数覆盖。

## 2. 小样本、正式评测、复用

```bash
python -B -m prototype_alignment all --mapping "$M" --seed-indices 0 --benchmarks voc20 --max-images 32
cat "$ROOT/smoke_32/prototype_summary.csv"

python -B -m prototype_alignment all --mapping "$ROOT" --seed-indices 0 1 2 3 4 \
  --benchmarks voc20 context59 coco_stuff171 ade150 --max-images 0
cat "$ROOT/prototype_summary.csv"
```

每个 seed_N 必须有权重。若只有 Seed 0，将上面的权重改为 "$M"，设置 --seed-indices 0。
小样本只用于验证流程，若有效类别不足两个请增加图片数。正式缓存与小样本分开。
all 先检查权重，随后 prepare 和 eval。仅制备时无需 Mapping。已有缓存时只需 eval，无需 DINO、原数据或旧文本目录。

```bash
python -B -m prototype_alignment prepare --text-root "$ROOT/text" --benchmarks voc20 --max-images 0
python -B -m prototype_alignment eval --mapping "$M" --seed-indices 0 --benchmarks voc20 \
  --max-images 0 --output-root outputs/prototype_reports/e2_t3_single
```

## 3. 数据与保存约定

- 视觉缓存位于 outputs/prototypes/<dataset>/visual/dinov2_vitb14_reg_448/，包含 visual_prototypes.pt 字典与 prototype_metadata.json。文本位于同一 benchmark 的 text/，类别表为 classes.json。指定 --max-images N 时视觉缓存另放 outputs/prototypes/smoke_N/，文本缓存共享。
- prepare 默认复用协议相同的缓存，检查类别顺序、配置、图片和掩码的路径/大小/修改时间、视觉权重标识、AMP 与缓存文件摘要。默认 Hub 权重文件可见时记录其摘要。若自行更换权重或修改预处理，使用独立 --cache-root outputs/prototypes_v2。--rebuild 会重建所选缓存。eval 只验证已保存文件，不回查原始数据。全量数据文件原地变更且大小、修改时间不变时需主动重建。
- Fast windows 与 samples 提供图像变换和原始 remapped GT。最近邻缩放、ignore padding。重叠像素归最近窗口中心，等距选左。按 14×14 整块分母计覆盖率。每张图所有窗口合成一次区域向量，先归一化，再按图等权平均归一化。mask_area 为缩放后去重面积，patch_weight 为面积 / 196。invalid_regions 另计，num_images 只统计有效区域。未使用 GT 拟合任何参数。
- 先构造类别原型，再把 [1,C,768] 送入 E2-T3 Fast Scorer。逐次 verify=True，并保留现有 exact 回退。分数矩阵行是视觉，列是文本。
- 默认按视觉和所选文本全部有效的类别计算。跨方法比较应取共同 ID 交集并向每种方法传入同一个 --class-ids 文件，例如 {"voc20":[0,1,3,4]}。ID 是 remap 后的原始类别下标。报告记录 class_ids、excluded_ids、缺失及无效原因、缓存与 Mapping 摘要。类别集合不一致时不要直接比较。
- 默认输出为 <run>/seed_N/prototype_alignment/<dataset>/{prototype_alignment.json,prototype_per_class.csv,prototype_similarity.npy}。汇总为 <run>/prototype_summary.csv，包含当次所选数据集、Seed 和 mean、std 行，标准差为样本标准差，单 Seed 省略 std。再次执行同输出位置会更新当前范围的汇总，单独比较建议指定 --output-root outputs/...。小样本输出在 <run>/smoke_N/。所有写入均限制在 outputs/。
- 所有指标使用 0–1 比例。mean_rank 用半权并列，retrieval_mean_rank 按分数降序及原 ID 升序。positive_ties 统计与真值同分的其他候选数，top_tied_queries 为最高分并列的查询数。R@K 只保留 K<C。MNN 要求双向唯一正确。

## 4. Python API

在仓库根目录设置 PYTHONPATH 后，三个指标各自可直接使用。

```python
import torch
from prototype_alignment import (
    prototype_foscttm, prototype_retrieval, mnn_accuracy,
    evaluate_similarity, evaluate_prototypes, FastMapping, load_prototypes,
    prepare_visual_prototypes, prepare_text_prototypes,
)

S = torch.eye(4)
ids = [2, 3, 7, 9]
print(prototype_foscttm(S, ids))
print(prototype_retrieval(S, ids, ks=(1, 5, 10)))
print(mnn_accuracy(S, ids))
metrics, rows = evaluate_similarity(S, ids)
# 文本类别顺序不同时显式给出 text_ids
assert evaluate_similarity(S.flip(1), ids, text_ids=ids[::-1]) == (metrics, rows)
```

缓存准备之后直接传入 Mapping。回调只接收 V 和 T，返回按相同顺序排列的 C×C 分数，分数越大表示越相似。

```python
root = "outputs/ah_consensusalign_multiview/e2_t3"
m = FastMapping(root + "/seed_0/native_mappings")
result = evaluate_prototypes("voc20", m, device="cuda:0")
print(result["metrics"])
V, T, metadata = load_prototypes("voc20", device="cuda:0")
```

其他方法只需要替换函数。下例通过外部提供的已训练 NativeMap 使用单文本空间。

```python
def evaluate_native(native):
    def mapping(V, T):
        return native.similarity(V, T["mpnet"])
    return evaluate_prototypes("voc20", mapping, text_encoders=["mpnet"],
                               device="cpu", output_dir="outputs/example_native/voc20")
```

自定义 Mapping 的中心化、投影、归一化和设备放置由调用方负责。冻结模型并显式设为 eval 模式。省略 output_dir 时只返回结果。支持自定义视觉和文本张量时直接用 evaluate_similarity。内置自动制备针对 DINOv2-B/14 Reg 和现有 E2-T3 文本缓存。
