# Step19 · E2-T3 SHA (A0–A3)
适配 Ocean-kang/MultiViewSeg main 87cbb8dd7234decd2dea2674e8303820adc384de。解压到仓库根目录。仅新增 e2_t3_sha。沿用原 E2-T3 disjoint split、文本缓存、manifest builder、trainer、alignment、classes 和 DenseScorer。extract/views 源自原 extract_dino_attention，evaluate/predict 源自 E2-T3 评测入口，保留原数据处理和插值。只研究 DIH-CLIP 式 KK 空间传播，使用最终 patch P，固定12头，不做熵筛选或中间层融合。PAMR 固定关闭。
 
|组|训练|读出|模型|
|---|---|---|---|
|A0|aP|P|baseline|
|A1|aP|WP|baseline|
|A2|aWP|P|fit|
|A3|aWP|WP|fit|

W=softmax(K Kᵀ/8)，仅 patch。训练为 normalize((aW)P)，推理在每个物理头内先计算 WP 再调用对应三个映射。按头计算，不缓存 W。保持原图像行序，训练和验证均需原图。alignment 仍是图像级。

## 运行
在仓库根目录执行。默认已做过原版 E2-T3 prepare，需保留 BASE=data/ovss/attention_consensus 下 train 和 val 的索引与 MPNet，以及 TEXT_ROOT=data/ovss/attention_consensus_e2_t3 下两个 split 的文本缓存。缺少文本时先用原 e2_t3/run.sh prepare。缺少原版模型时用相同 SEED_INDICES 跑原 e2_t3/run.sh train。只跑 A2 A3 可跳过原模型。
 
```bash
conda activate /home/master/software/oymk/consensusalign
cd ~/code/oymk/ConsensusAlign
S=src/ovss/attention_consensus/e2_t3_sha/run.sh
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0 SEED_INDICES=0
export BENCHMARKS="voc20 context59 coco_stuff171 ade150"
export BATCH_IMAGES=8 CROP_BATCH_SIZE=2 WORKERS=4
bash "$S" check
bash "$S" prepare
bash "$S" train
bash "$S" alignment
bash "$S" classes
BENCHMARKS=voc20 MAX_IMAGES=5 bash "$S" ovss
bash "$S" ovss
bash "$S" summary
```

check 检查依赖导入、合成计算、索引、文本路径及抽样原图。若无法定位图片，export TRAIN_IMAGES=/实际路径/train2014 和 VAL_IMAGES=/实际路径/val2014，要求目录拼接索引 file_name 后可读。可通过 BASELINE_ROOT 指定原版 seed_0/model.pt 的上两级目录，默认 outputs/ah_consensusalign_multiview/e2_t3。确认是同一索引和 disjoint 训练协议。先快速试 A0 A1 可以只跑 classes 后 ARMS="A0 A1" BENCHMARKS=voc20 MAX_IMAGES=5 bash "$S" ovss。

默认 SHA_ROOT=outputs/ah_consensusalign_multiview/step19_sha。cache 存分片及特征，manifests 存训练配置，fit/seed_N 存模型和 alignment.json，fit/text 存类原型，A0 至 A3 存独立分割结果。prepare 支持断点续跑，保持 batch size 不变。all 依次执行 prepare train alignment classes ovss summary。切换实验配置时使用新的 SHA_ROOT。SKIP_EXISTING=0 强制重评。显存不足先降低 CROP_BATCH_SIZE 或 BATCH_IMAGES。仅需 OVSS 时可 SPLITS=train bash "$S" prepare 后跳过 alignment。

扩展五种子用 export SEED_INDICES="0 1 2 3 4"，确保原版有对应模型，重复 train alignment ovss summary。支持追加 voc21 context60 cityscapes，变更数据集后重跑 classes。summary.csv 汇总该根目录所有完整评测文件，忽略 smoke。只有四组齐全的 seed 进入均值、样本标准差和配对差值统计，单位为 mIoU 百分点。interaction=A3-A2-A1+A0。

本地验证使用 CPU 合成张量和模拟 DINO，不包含真实模型、数据或实测分数。
