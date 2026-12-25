# 分阶段复现记录

[P0 五种子消融](P0.md) · [P1 共享代码与回归](P1.md) · [P2 动态与多节点实验](p2/README.md) · [P2 静态复核](P2.md)

根目录 bash reproduce.sh 运行独立 TDMA 扫描，bash fig5/reproduce.sh --jobs 10 执行 Fig. 5 新实验和回归，bash stages/p2/reproduce.sh 执行 Fig. 6 至 10。三个入口均在下述容器工作目录执行。

本目录的实验以 `fig5/runs` 中的原始 160 份记录为改前对照。训练、回归、出图均在 AquaSimdev 中执行。下列命令以 PowerShell 为例。

```powershell
$root = '/workspace/ns-3.38/scratch/dr-dlma'
docker exec -u ns3user -w $root AquaSimdev bash stages/p0.sh
docker exec -u ns3user -w $root AquaSimdev bash stages/regression.sh p0
```

第一条命令完成 180 次薄弱点训练、纯 one-hot 额外 115 次、周期辅助 160 次和回归（合计 455 次新训练）。命中相同版本号时复用已完成的文件，可传 --force 重新训练。第二条仅核验与汇总。环境用 ~/dqn-338 的 ns-3.38 构建、~/dqn-venv 中的 PyTorch CPU 版本。日志在 logs，结果在 results，权重在 runs/模式/变体/版本前缀/参数点。旧作者目录和两处静态 C++ 文件的 SHA-256 基准记录在同级 JSON。

## P0 口径

- archive 是改动前的五种子数据，保留旧控制器的行为。旧报告的 paper 标签只指此前的静态结果。
- strict-paper 的 strict 组是表 3 对照。保留 30 个标量对、每层 64 单元、RMSprop 0.01、折扣 0.95、回放 500、批 32、目标更新 200、探索 0.1 乘 0.996 到 0.001、窗口 2000 与阈值 5%。重训时清空旧历史并恢复探索至至少 0.1，这是控制器修复。保留按时隙衰减及暂停期探索。默认 PyTorch RMSprop，另可传 --optimizer keras-rmsprop 使用 sqrt(v + eps) 分母，精确比较这一差异。权重初始化和随机序列没有尝试复刻旧 TF 环境。
- improved 的 nimble 组仅改训练控制。首次至少完成 6000 次梯度更新，暂停期贪心，重启时恢复探索率到至少 0.05，重训后至少收集 2000 个新的窗口均值。跨过暂停边界时不把旧均值与新均值比较。持续训练可用 --continuous。
- improved 的 adam 组在 nimble 组上把探索改为 0.5 乘 0.9993 到 0.01，仅在梯度更新后衰减，预热 t=0..200 不衰减。回放池 4000，Adam 学习率 0.0007，梯度范数上限 5。此组同时改变多个因素，不能将全部增益单独归因于 Adam。
- improved 的 onehot 组在 adam 组上仅更换输入表示。每时隙用 4 个位置分别表示 Tx 成功、Tx 碰撞、Wait 成功、Wait 无 ACK，历史 30 步共 120 维。未填充位置为全零。当其他两个节点冲突时，等待的智能体也只能看到无 ACK。
- improved 的 period 组是额外的混合策略。以 onehot 为基础，对本地已对齐的（动作时隙、动作、是否成功）估计条件成功率，按 BIC 从周期 1 到 30 选择，周期 1 表示无周期信号。正式全量实验使用容量 12000，存量 4000 的预试单独列出。它改变了表示、记忆容量及决策规则，不应把全量组的改进归为 one-hot 单独效果。

## 周期辅助的限制

周期估计每 500 个有效动作时隙更新一次，对每个候选周期的各相位分别估计两个动作的 Bernoulli 平均奖励，使用 Jeffreys 平滑 (s+0.5)/(n+1)。最小化负二倍平滑对数似然加 2k log(n) 惩罚，k 是周期。估计器不读 X、q、帧长、其他节点动作、信道掩码或最优公式。其假设是已观测的相位规律在接下来仍有用，使用本地时隙计数器。在首次估计前由 Q 网络选择贪心动作。此后，贪心分数为估计的发送与等待成功率之差，加 0.06 tanh(Q_tx − Q_wait)。因此当经验优势绝对值超过 0.06 时，经验项决定贪心动作。探索按配置单独执行。暂停冻结两者，重训清空周期样本。重建策略时需要 policy.pt 和同一目录 summary.json 中的 phase_advantage 及本地时隙编号。

## 单点、消融和回归

```powershell
docker exec -u ns3user -w $root AquaSimdev bash run.sh --mode strict-paper --used 6 --optimizer keras-rmsprop
docker exec -u ns3user -w $root AquaSimdev bash run.sh --mode improved --variant onehot --used 6 --retrain-eps 0.05 --double --huber --weight-decay 0.0001
docker exec -u ns3user -w "$root/fig5" AquaSimdev bash run.sh --mode improved --variant period --capacity 12000 --jobs 10
docker exec -u ns3user -w "$root/fig5" AquaSimdev bash run.sh report --stages
```

- 可调整 --eps-start、--eps-min、--decay、--capacity、--optimizer、--lr、--weight-decay、--clip、--encoding、--min-updates、--retrain-eps、--pause-greedy / --no-pause-greedy、--after-update、--double、--huber。主实验未启用额外 L2、Huber 或 Double DQN。--suite ablate 固定使用四组预设，不附加自定义超参。--suite weak 可对单个自定义配置运行 9 点 45 次训练。
- 每个 case 使用 42 至 46 五个种子。五次分别从头训练，每次 50,000 个时隙。总吞吐量按末 2,000 个反馈统计，标准差使用样本标准差，updates 是实际梯度步数。所有实验使用相同的静态信道，动作到反馈相差 2D，回放采样只取完整、未过期的绝对序号配对。
- [验收与版本](results/acceptance.json)、[逐点统计](results/comparison.csv)、[薄弱点并排比较](results/ablation.csv)、[误差](results/errors.csv)、[逐次记录](results/runs.csv)。matched9 用于组间公平比较。full32 只有历史及全量改进组。主误差 mae_theory 对每点五次吞吐量均值与理论最优期望取绝对差，再在各点等权平均。5(c) 的 q=0.7、0.9 按表 2 的 0.62、0.74 判定。另设绝对偏差不超过 0.01 作为“贴合”的操作定义。原图 0.70、0.90 只计入次要指标 mae_paper。
- [全量曲线](results/throughput.png) 与 [消融图](results/ablation.png) 使用跨种子的 ±1 个样本标准差，非置信区间。图中的误差棒可能跨过吞吐量上界。不同参数点复用同种子随机流，有限样本中实测值可能略高于理论期望。
## 如何区分训练误差与随机波动

comparison.csv 的 same_trace_optimal_policy 是在同一批 ALOHA 发送记录下，使用理论最优固定决策的吞吐量。它只用于离线分析，训练和选动作都看不到掩码。样本有限，偶尔会低于实际吞吐量。q=0.5 时在无 TDMA 到达的时隙取等待，两个动作在期望上等价。

extra_tx_tdma 是末窗内与 TDMA 同时到达的发送次数。wrong_free_actions 是 TDMA 空闲时隙上偏离最优动作的次数（q=0.5 计零）。根据独立 ALOHA 的假设，每次此类偏离的期望代价分别为 1−q 和 |1−2q|。加权后除以 2000 即 policy_regret，便于识别恰巧靠随机流得到高分的策略。它是辅助指标，所有正式验收仍使用实测吞吐量的五种子均值。