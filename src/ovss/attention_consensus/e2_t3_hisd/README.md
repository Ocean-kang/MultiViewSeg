# Step18 E2-T3 HISD

对应 Ocean-kang/MultiViewSeg 87cbb8dd7234decd2dea2674e8303820adc384de。解压到仓库根目录。沿用原环境。
原版 run.sh 负责 prepare、train、alignment、classes。ovss.sh 和两个分割模块源自该版本 e2_t3，
局部适配动态 head 数量和输出元数据，不改上游。所有命令在仓库根目录执行。

    cd ~/code/oymk/ConsensusAlign
    conda activate /home/master/software/oymk/consensusalign
    S=src/ovss/attention_consensus/e2_t3_hisd/run.sh
    bash "$S" test
    export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0 PAMR=0
    export MODES="min random max all" SEED_INDICES=0 SCOPE=global K=5
    export BENCHMARKS="voc20 context59 coco_stuff171 ade150"
    # 已有 configs/attention_consensus_e2_t3/{train,val}/e2_t3.json 可跳过 prepare
    bash "$S" prepare
    bash "$S" select
    bash "$S" train
    bash "$S" alignment
    bash "$S" classes
    BENCHMARKS=voc20 MAX_IMAGES=10 bash "$S" ovss
    MAX_IMAGES=0 bash "$S" ovss
    bash "$S" summary

prepare 依赖原版 data/ovss/attention_consensus/{train,val} 中的索引、12 个 head 缓存和元数据。
可设置 BASE、TEXT_ROOT、MANIFEST_ROOT。prepare 仍使用原版数据和配置目录。
all 依次执行 select train alignment classes ovss summary，不含 prepare。
仅需分割时可跳过 alignment。alignment 是原生接口的验证集检索，计算量较大。
MAX_IMAGES 只限制分割图片数。七套配置须先核对本机数据路径。
    
    export BENCHMARKS="voc20 voc21 context59 context60 coco_stuff171 ade150 cityscapes"
    SEED_INDICES="0 1 2 3 4" bash "$S" all
    SCOPE=instance MODES="min random max" bash "$S" all

可用 random1 random2 等增加随机对照，random 与 random0 相同。all 模式始终训练原版12头。
global 固定每个 seed 的组合。instance 逐图选头后按组内平均相似度降序，平局按原编号。
训练只对原版视觉半集计算统计，逐图模式训练缓存的其余行置零，仅限本 seed 和原版 split。
val 逐图独立选择用于检索，分割直接使用 raw patches。逐图模式会额外占用磁盘。
输出目录默认 outputs/ovss/e2_t3_hisd/{scope}_k{K}/seed_{i}/{mode}/seed_{i}/。
上一层 selection.json 记录视角、频率、划分、均值与总体标准差。subsets.csv 为全局组合分数。
summary/comparison.csv 包含该 scope 和 K 下所有已生成结果，检索先平均接口再跨 seed 统计样本标准差。
不同 smoke、PAMR 和背景阈值分别列出。单 seed 标准差留空。
select 跳过已生成的选择，train 跳过完整训练，ovss 默认跳过已有结果。改变数据、配置或代码后请用新的
OUT_ROOT=outputs/ovss/hisd_v2。不要移动生成的绝对路径 manifest 或并发写同一目录。
CPU test 使用合成张量和模拟映射，未测试真实 WP 训练和 GPU 推理。暂未包含 GT 区域检索或相关性分析。
