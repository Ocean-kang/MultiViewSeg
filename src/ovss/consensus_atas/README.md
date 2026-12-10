# CA-ATAS / ConsensusAlign-ATAS (v1)

独立增量实验，适配 Ocean-kang/ConsensusAlign main 中的 `src/ovss` 和 `src/consensusalign`。不覆盖现有文件，不修改原训练逻辑，不新增强制依赖，不推送 GitHub。

## 0. 代码审查与科学边界

- README、`core.py`、`data.py`、`_wp/linalg.py`、`ovss/README.md`、`extract_dino448.py`、`attach_dino.py`、`dino_backend.py`、`inference.py`、`evaluate.py`、`encode_text.py`、`attention_consensus` 的提取/训练/评估入口均通过 GitHub 读取。根目录 AGENTS.md 返回 404。运行前仍应核对本地分支是否相同。
- `ConsensusAlign.interface(v,t)` 返回 `NativeMap(mean_x,mean_y,weight)`，其中 weight = visual factor @ bridge @ text factor.T。映射到 **MPNet native centered coordinates**，不是独立新 PCA 空间。`NativeMap.similarity` 使用 inference_mode，因此不可直接用于 Student；本模块调用原 `center_and_normalize` 并保留 autograd，三组张量为冻结 buffers。
- 原拟合 `load_features` 先 L2-normalize 每个向量，然后中心化再 normalize。原 OVSS DenseConsensusScorer 对原 patch 直接中心化。默认 `normalized` 是拟合一致口径，`legacy` 则复现旧 dense scorer 的输入口径。必须同口径比较 ATAS-00 与训练组；历史 E2 或 OVSS 数字不能直接混入不同口径。使用 `--preprocessing legacy --amp fp16` 可尽量贴合原 dense 推理精度。
- 现有 `dinov2_b448_reg` attachment 由 **mean(x_norm_patchtokens)** 拟合。默认 teacher pooling=mean，而非直接用 CLS 替代。CLS 需要专门的 CLS attachment，见后文。`dinov2_b` 原公开特征为 224 mean，不应当作 448 CLS 使用。
- 确认零 anchors、实际 encoder/pooling 与预训练来源。checkpoint 若明确记录配对训练或视文 fitting 行重合会拒绝；缺少 metadata 时，`--confirm-unpaired` 是人工 provenance 声明，不是证明。CA 的完整生命周期是否曾借助配对预训练仍须根据实际 encoder 逐个披露。训练阶段不读取 caption、类名、mask 或 bbox；val 标签只用于评价，不能调参。若强调原始 CA disjoint fitting corpus 严格边界，可另行提供只包含 vision fitting rows 的 image index（默认 image-only distill 使用 COCO train 全图像，未读取其 caption）。
- 默认不引入 mosaic、E2 或第二个跨模态 teacher，不伪装成原版 ATAS 的完整复现。所有训练臂默认独立从相同 backbone 与 identity adapter 初始化；可选 warm-start 另存实验。

## 1. 放置与环境

在 ConsensusAlign 根目录解压，ZIP 内路径为 `src/ovss/consensus_atas/`。

```bash
cd ~/code/oymk/ConsensusAlign
unzip -n /path/to/consensus_atas.zip -d .
conda activate /home/master/software/oymk/consensusalign
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -m unittest ovss.consensus_atas.tests.test_math -v
python -m ovss.consensus_atas.train --help
python -m ovss.consensus_atas.evaluate --help
```

使用现有 torch/torchvision/Pillow/tqdm/transformers；建议沿用仓库要求的 PyTorch 2.x 版本（`torch.amp.GradScaler` 需支持新版 API）。`matplotlib` 仅可选画图。不要盲目升级 CUDA/PyTorch。无需 mmseg 若 local configs 提供 classes_file。Hub 权重使用原有缓存；可设置 `HUB_REPO=/path/to/local/dinov2`。

## 2. 统一环境变量和 smoke

```bash
export CUDA_VISIBLE_DEVICES=2
export DEVICE=cuda:0
export CA_MODEL=outputs/ovss/consensusalign_dino448_mpnet.pt
export IMAGE_ROOT=data/coco2014/train2014
# 如有已验证 image index 可设置；否则仅 glob IMAGE_ROOT/*.jpg，不读 annotation。
export IMAGE_INDEX=data/ovss/coco_train2014_image_index.json
# 仅在自己确认 CA checkpoint 为 zero-anchor 且 backbone/pooling 正确后设置：
export CONFIRM_UNPAIRED=1
export PREPROCESSING=normalized POOLING=mean VISION_NAME=dinov2_b448_reg
export OUT_ROOT=outputs/consensus_atas_smoke
ARMS='00 01 02 04 09' LIMIT=32 EPOCHS=1 BATCH_SIZE=2 MAX_IMAGES=8 BENCHMARKS=voc20 bash src/ovss/consensus_atas/scripts/run.sh
```

`IMAGE_ROOT` / `CA_MODEL` 路径须以你服务器实际文件为准。如果 IMAGE_INDEX 不存在则 `unset IMAGE_INDEX`；不要为训练而读取 caption JSON。单 GPU 无需 torchrun 或 master port。物理卡 2 经 CUDA_VISIBLE_DEVICES 映射为 cuda:0。若 448 + 最后 blocks OOM，降低 BATCH_SIZE=2/4，`ACCUM=4`，`AMP=bf16`，`AFFINITY_SAMPLE=256`；改变 batch 会改变 GLD negatives，累积不等同于大 contrastive batch。LLD 默认完整 1024×1024 affinity，采样必须记录并做同协议对照。

## 3. Stage 0 诊断

```bash
python -m ovss.consensus_atas.diagnostics --ca-model "$CA_MODEL" --confirm-unpaired \
  --image-root "$IMAGE_ROOT" --device "$DEVICE" --limit 128 --batch-size 4 \
  --out outputs/consensus_atas/diagnostics/baseline.json \
  --maps-out outputs/consensus_atas/diagnostics/baseline_maps.pt
python src/ovss/consensus_atas/scripts/plot_maps.py --maps outputs/consensus_atas/diagnostics/baseline_maps.pt --out outputs/consensus_atas/diagnostics/figures
```

`--text-features` 可附加 MPNet class prototypes 计算无标签 top2 margin 与 patch-text heatmap（仅诊断，不是 GT separability）。输出 raw CLS/mean/patch、mapped CLS/mean/patch/crop CLS 的 norm、均值范数、方差、协方差谱、effective rank、CLS-patch mean distance、affinity MSE 与 pooling entropy。异分布 CLS 映射只是诊断，不是正确的 CLS Teacher。

## 4. Stage 1–2 训练与评估

```bash
export OUT_ROOT=outputs/consensus_atas
ARMS='00 01 02' LIMIT=5000 EPOCHS=5 BATCH_SIZE=8 STAGE=train bash src/ovss/consensus_atas/scripts/run.sh
ARMS='04 09' LIMIT=5000 EPOCHS=5 BATCH_SIZE=4 ACCUM=2 AMP=bf16 STAGE=train bash src/ovss/consensus_atas/scripts/run.sh
# 上面两命令仅为显存友好的启动示例；最终消融应统一 BATCH_SIZE/AMP/ACCUM。
ARMS='00 01 02 04 09' STAGE=eval PAMR=0 bash src/ovss/consensus_atas/scripts/run.sh
python src/ovss/consensus_atas/scripts/summarize.py --root "$OUT_ROOT" --out "$OUT_ROOT/summary.csv"
```

全部消融：`ARMS='00 01 02 03 04 05 06 07 08 09'`，`LAST_BLOCKS=2` 可另开目录测试最后两块。`RESUME=1` 恢复至最近已完成 epoch（配置除 epochs/workers/device 外必须一致）；不同设置使用不同 OUT_ROOT。输出 `model.pt`（只保存 adapter、解冻参数、optimizer/scaler 等，不复制 DINO/CA 权重）、`history.json`、`config.json`、train/eval.log、各 dataset JSON。`--init-from path/model.pt` 单独调用 train 可从同配置 adapter-only 结果初始化；默认不 warm-start。训练梯度每 epoch 第一 batch 记录加权各 loss 梯度范数，总梯度范数记录所有 optimizer steps。

| Arm | Adapter | Last blocks | GLD | LLD | GGD |
|---|---|---|---|---|---|---|
| 00 | - | - | - | - | - |
| 01 | yes | 0 | yes | - | - |
| 02 | yes | 0 | yes | mapped | - |
| 03 | no | 1/2 | yes | - | - |
| 04 | yes | 1/2 | yes | - | - |
| 05 | yes | 1/2 | yes | raw | - |
| 06 | yes | 1/2 | yes | mapped | - |
| 07 | yes | 1/2 | yes | - | yes |
| 08 | yes | 1/2 | yes | raw | yes |
| 09 | yes | 1/2 | yes | mapped | yes |

`GLD` selective weighted pool + image-level contrastive; `LLD` raw/mapped cosine affinity MSE; `GGD` same-image global contrastive. Default tau_pool=tau_con=1.0, lambda_gld=1, lambda_lld=.01, lambda_ggd=1.0, AdamW adapter LR=1e-4 / backbone LR=1e-5, residual MLP hidden=256, final linear zero init. Distillation uses same 448px center-cropped image. No random augment/mosaic. Student partial backbone remains eval mode (disable stochastic depth) while selected block parameters require grad.

## 5. Controls / cache / global eval

Controls for arm 01/02: `--control uniform` (uniform pooling); `shuffle` (cyclic mismatched teacher targets in batch); `visual` (DINO cosine-only distill, inference still uses true CA); `random` (random semi-orthogonal weight for distill only, true CA at inference). Run with separate `--out` dirs. **Random orthogonal map is an intrinsically weak negative control when square/full-rank since cosine geometry is preserved; do not interpret parity as proof of cross-modal semantics.** The most useful control is visual-only and comparing downstream text scores. Image-only objective can preserve or transfer geometry but does not directly observe text semantics.

```bash
python -m ovss.consensus_atas.train train --ca-model "$CA_MODEL" --confirm-unpaired \
  --image-root "$IMAGE_ROOT" --device "$DEVICE" --arm 02 --control uniform --limit 5000 \
  --out outputs/consensus_atas_controls/uniform --epochs 5 --batch-size 8
```

Optional frozen backbone feature cache (same data options/seed/limit/amp as training; exact index/root if supplied). fp32 default ~3.15 MB/image @448, ~15.7 GB/5k, fp16 half with possible quantization difference. Existing attention/global caches lack patch tokens and cannot substitute.

```bash
python -m ovss.consensus_atas.train cache --ca-model "$CA_MODEL" --confirm-unpaired \
  --image-root "$IMAGE_ROOT" --image-index "$IMAGE_INDEX" --device "$DEVICE" --seed 0 --limit 5000 \
  --batch-size 8 --out data/ca_atas_cache/seed0_5k
CACHE=data/ca_atas_cache/seed0_5k ARMS='01 02' LIMIT=5000 BATCH_SIZE=8 STAGE=train OUT_ROOT=outputs/consensus_atas_cached bash src/ovss/consensus_atas/scripts/run.sh
```

Cache uses one file per image and does not resume interrupted extraction; delete only the incomplete cache you own, or choose new path. Stage 2 requires online images.

Global val requires full, independently verified row-ordered COCO val index matching original `configs/coco_val.json` text rows. No eval text reads in train. Baseline versus fine-tuned *same attached mapping / same global pooling*, not other visual encoder's original score. Real multi-caption R@k if stored tensor retains per-caption axis; otherwise clearly labelled one aggregate text per image.

```bash
python -m ovss.consensus_atas.diagnostics --mode global --ca-model "$CA_MODEL" --confirm-unpaired \
 --model "$OUT_ROOT/normalized/mean/atas_09/seed_0/model.pt" --image-root data/coco2014/val2014 \
 --image-index data/ovss/coco_val2014_image_index.json --val-manifest configs/coco_val.json \
 --order-verified --limit 0 --device "$DEVICE" --out "$OUT_ROOT/atas09_global.json"
```

Repeat with ATAS-00, 04, 09 and same settings. `--model` omitted = original teacher. Adapter-only does not alter global branch, thus global scores should agree with baseline under same preprocessing, weights and precision.

## 6. CLS experiment (optional, after baseline)

Reuse existing attention extraction cache's `global_cls.pt` in original COCO full fitting-row order. If absent, run `ovss.attention_consensus.extraction.extract_dino_attention` with verified train index, image root and output dir. The extractor also emits other views; reuse if already present. Then:

```bash
python -m ovss.attach_dino --model outputs/coco/seed_00/anchors_0000/model.pt \
 --train-manifest configs/coco_train.json --features /actual/cache/global_cls.pt \
 --name dinov2_b448_reg_cls --out outputs/ovss/consensusalign_dino448_cls_mpnet.pt --order-verified
CA_MODEL=outputs/ovss/consensusalign_dino448_cls_mpnet.pt VISION_NAME=dinov2_b448_reg_cls POOLING=cls \
 ARMS='00 01 02' STAGE=all bash src/ovss/consensus_atas/scripts/run.sh
```

`--order-verified` is an explicit manual assertion, never use it before confirming actual image IDs/order. If comparing teacher pooling, note the native mapping changes as well. E2 teachers have distinct mappings and text coordinates; not merged in v1.

## 7. Evaluation and limitations

- Reuses original `OVSSPredictor.predict_image` geometry (448 crop, 224 stride, 2048 max width) and `ovss.evaluate` split/mask/confusion helpers. Adds mIoU, pixel/mean accuracy, class IoU, optional saved masks. Default no PAMR. `PAMR=1 PAMR_MODULE=your.existing.pamr` supports an external `PAMR(num_iter=10,dilations=[1,2,4,8,12,24])` taking (RGB BCHW, probability BCHW) and returning BCHW; not supplied by current CA repo and not verified in local CPU sandbox. Verify actual API/protocol and GPU memory before using. Main conclusions should be no-PAMR.
- `*.local.json` preferred to avoid mmseg class resolution issues. Verify local benchmark mask label mapping; VOC20 ignores background. Use identical masks/geometry/text prompts with previous methods; Talk2DINO paired reference is not equivalent strict-unpaired baseline.
- `diagnostics.py` provides feature geometry, affinity, weights, maps and original global metrics; `plot_maps.py` renders saved tensors; `summarize.py` produces per-run CSV. GT foreground/background coverage, actual labeled crop-to-text retrieval, intra/inter-class patch separability, full visualization comparisons and automated multi-seed aggregation remain follow-up, not claimed as implemented. Mosaic and E2 extension intentionally deferred. No claim of mIoU improvement without actual runs.
- Audit performed via GitHub connector; sandbox network unavailable for cloning. Local CPU tests used a temporary reference implementation of the inspected NativeMap formula, not installed full repository. Python syntax and bash syntax checked. Actual CA checkpoint parity and end-to-end COCO/DINO/PAMR GPU not run. On server run unittest against real repo, then smoke before large experiments. Suggested compare ATAS-00 legacy vs `ovss.evaluate` with same amp fp16 and 8 images; verify masks/logits and mIoU. Verify exact checkpoint provenance and DINO version from hub cache.
