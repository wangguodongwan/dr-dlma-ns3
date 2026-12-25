# Fig. 5 复现说明

本目录的 model.py 和 policy.py 同时供根目录入口使用。新版结果请看 [P0 消融](../stages/P0.md)、[P1 回归](../stages/P1.md) 和 [实验配置](../stages/README.md)。以下结果部分保留初版控制器的原始数据。这里的实验来自 Ye、Yu、Fu 的 *Deep Reinforcement Learning Based MAC Protocol for Underwater Acoustic Networks*，IEEE TMC 2022，第 6.1.1 节。作者 [GitHub 仓库](https://github.com/xwYe/DR-DLMA/tree/31baf05c5f5f35250bc0849ec42bb663d9f4ebe0) 公开了 TDMA 共存例子。本次扩展了 ALOHA 和混合场景，沿用之前按论文算法 1 实现的 PyTorch 训练流程。

## 本次实验结论

Docker 内完成 160 次独立初始化的训练。全部时隙记录通过到达时间与碰撞规则核对，160 个策略均能加载和推理。Fig. 5(a) 的种子 42 与上一级 11 份历史结果的动作、观测、分项奖励和训练更新标志在 550,000 个时隙上完全一致。

|场景|参数点|训练次数|相对图中 Total 的平均绝对误差|相对公式期望的平均绝对误差|
|---|---:|---:|---:|---:|
|5(a) TDMA|11|55|0.01962|0.02047|
|5(b) ALOHA|11|55|0.00632|0.00649|
|5(c) 上，固定 X=2|5|25|0.09400|0.04600|
|5(c) 下，固定 q=0.1|5|25|0.05090|0.05090|
|全部|32|160|0.03156|0.02441|

- **最接近原图的是 5(b)**。复现出 V 形关系。5(a) 的训练结果随种子变化明显，例如 X=9 时种子 42 得到 0.9990，五个种子的均值只有 0.9395，标准差为 0.0548。
- **5(c) 的两个高概率点需区分曲线和公式**。X=2 时，q=0.7 与 0.9 的训练均值为 0.6159 与 0.7361，分别低于表 2 公式期望 0.0041 和 0.0039。仅凭图和公式无法确定两者不一致的原因。
- **5(c) 还存在独立的策略偏差**。X=2、q=0.3 时，论文图和公式均为 0.7000，五次训练结果为 0.5510 至 0.5805，均值 0.5648。每次末窗有 400 个 TDMA 到达时隙，DR-DLMA 仍平均在其中 287 个时隙同时到达。若严格避让 TDMA、其余全部发送，同一批 ALOHA 到达记录下可达到 0.7032。说明该点未学会稳定避让。可从五份 c1_x02_q03 记录的最后 2,000 个 mask 复核，同时到达对应 (mask & 3) == 3，理想策略成功对应 (mask & 4) == 0。
- 这组结果支持基本趋势和部分参数点的复现，尚不能声称重现了论文所有近最优结果。所有误差单位均为包/时隙。重新训练后请以新生成的数据表为准。

## 阅读顺序

1. [论文原图（PDF 第 9 页，期刊页 1633）](reference/fig5-source.png)、[复现对比图](results/fig5-comparison.png)、[各随机种子结果](results/fig5-seeds.png)。两张对比图另有同名 SVG 矢量版。
2. [32 点均值与标准差](results/comparison.csv) 中 paper_total 和 paper_optimal 分别是论文红色 Total 和蓝色 Optimal 的近似读数。theory 是按文中公式独立计算的期望。diff_paper 与 diff_theory 均为本次均值减参照值。sd 使用样本标准差，分母为 4。seed_42 至 seed_46 是 5 次训练的单独结果。
3. [分场景误差](results/errors.csv) 的 MAE 是各参数点绝对误差的等权平均。c1 与 c2 分别对应 5(c) 上、下两图，c 汇总两图，all 汇总 32 个点。
4. [每次实验](results/runs.csv) 含三个节点的成功吞吐量、碰撞和空闲次数、训练更新次数、末窗吞吐量 total、最后 10,000 个时隙的平均值以及全程平均值。[分段记录](results/blocks.csv) 每 2,000 个时隙一行，分段互不重叠。可筛选同一个 panel、x、q、seed 观察策略是否长期稳定。
5. [核验记录](results/audit.json)、[运行日志](results/sweep.log)、[理论策略独立测试](results/oracle.csv)。本目录下的 runs 子目录保留了模型权重、配置摘要和压缩时隙记录。

## 配置与假设

|分组|发送节点|参数扫描|各节点到 AP 的时延（时隙）|
|---|---|---|---|
|a|DR-DLMA、TDMA|X 为 0 到 10 的整数|5、8|
|b|DR-DLMA、ALOHA|q 从 0 到 1，步长 0.1|5、8|
|c1|DR-DLMA、TDMA、ALOHA|X=2，q 取 0.1、0.3、0.5、0.7、0.9|5、8、6|
|c2|DR-DLMA、TDMA、ALOHA|q=0.1，X 取 1、3、5、7、9|5、8、6|

- 每个点从头训练 5 次，随机种子 42 至 46。每次 50,000 个时隙，共 800 万个时隙。统计索引 48,000 至 49,999 的 2,000 个反馈，网络总吞吐量等于成功包数除以 2,000，单位为包/时隙。图中误差棒表示跨种子的一个样本标准差。未将 5 个种子视为论文披露的运行次数。
- 每帧 10 个时隙。根据公开代码默认 X=9 的排程，扩展为占每帧末 X 个时隙。ALOHA 每个时隙独立按 q 发送，使用独立于学习过程的 NumPy 随机数流。不同参数点间复用同一组种子，便于成对比较。a 中 q 和 b 中 X 的占位数为 0。
- ns-3.38 创建对应的发送节点和 AP，AquaSimSimplePropagation::PDelay 确定链路时延，ns-3 事件调度分组到达和反馈。沿用理想时隙模型，同一时隙只有一个包到达才算成功。没有加入衰落、捕获效应、误码、ACK 丢失等完整物理层过程。发送节点只知道自己的动作与收到的反馈，无法读取竞争节点的随机数、排程、时延或到达掩码。
- 采用 30 对动作观测、两层全连接和两个残差块，隐藏层 64 个单元。RMSprop 学习率 0.01，折扣 0.95，探索率自 0.1 每时隙乘 0.996 到 0.001，回放池 500，批大小 32，目标网络每 200 次更新同步。按原复现代码预热 201 个时隙，两次完整窗口的均值按 5% 相对变化阈值判断是否暂停训练。暂停期间继续推理、探索和收集经验。动作与回报相隔 10 个时隙。等待且无成功反馈时观测为 -2，即使原因是两个其他节点发生碰撞。
- 图 5(c) 根据[表 2](reference/table2.png) 和作者补充材料第 2 页公式 (3)，设 p=X/10。TDMA 占用的时隙中，最优选择为等待，只有 ALOHA 不发送时网络才能成功。其余时隙根据 q 决定是否发送。最优期望为 `p*(1-q)+(1-p)*max(q,1-q)`。当 q 大于 0.5，最优策略始终等待。X=2，q 分别为 0.7 和 0.9 时公式期望为 0.62 和 0.74，论文图中两条线却分别约为 0.70 和 0.90。两种参照在此均予保留。oracle.py 用独立随机流在相同 C++ 环境中各检查 100 万次有效反馈，结果分别为 0.619797、0.739381。理论值针对期望，有限样本可能超过它。
- [论文读数](reference/paper.csv) 由 extract_reference.py 在用户提供的 PDF 中定位红色菱形中心与蓝色路径，用纵轴刻度换算后保留四位小数。读数精度受矢量坐标舍入影响，无法由图推断作者的随机种子、分布或每次训练轨迹。

## 复跑（PowerShell）

已有容器挂载 F 盘工作区到 /workspace。默认使用 ns3user 的 ~/dqn-338 默认构建和 ~/dqn-venv，run.sh 校验版本与传播模型源码。完整复现从本目录的 3 个脚本就能运行，无需修改原来的工程。容器已启动时可跳过第一行。

```powershell
docker start AquaSimdev
Set-Location 'F:\search\docker-AquaSimdev\ns-3.38\scratch\dr-dlma\fig5'
$work = '/workspace/ns-3.38/scratch/dr-dlma/fig5'
docker exec -u ns3user -w $work AquaSimdev bash reproduce.sh --jobs 10
python -B plot.py
```

一键命令复测 455 份新版训练及 160 份存档。默认跳过已完成的训练，--force 重算新版数据。单独运行 32 点严格对照用 bash run.sh --mode strict-paper，单独运行纯 one-hot 用 bash run.sh --mode improved --variant onehot。重算全部消融图表用 bash run.sh report --stages。只测信道时用 `bash run.sh --check`，只重算表格时用 `bash run.sh report`。plot.py 在 Windows 侧用 Matplotlib、NumPy 及微软雅黑字体生成中文图。PDF 原始读数已保存，更换 PDF 版本时需先检查坐标，当前脚本针对上述原文排版，依赖 pdfplumber。重提命令为 `python -B extract_reference.py "原论文.pdf"`。

### 时隙记录

以 `python -B export_trace.py c1_x02_q09_s42` 为例，可把 runs/c1_x02_q09_s42/trace.npz 解压为 [逐时隙 CSV](results/c1_x02_q09_s42_trace.csv)。目录名中的 q09 表示 q=0.9。每次训练一个 policy.pt，保存本目录 model.QNet 的 state_dict。

- slot、action、tdma_tx、aloha_tx 是当前时隙与发送动作，feedback_for 是反馈所对应的 DR-DLMA 历史动作时隙。
- arrival_mask 使用位 1、2、4 分别编码 DR-DLMA、TDMA、ALOHA 的到达。0 空闲，3、5、6、7 碰撞，-1 尚未收到反馈。碰撞按发生碰撞的时隙计数。
- obs 为智能体可见的观测。agent、tdma、aloha 是各自成功标志，throughput 是截至本时隙的滑动均值，updated 为是否进行了梯度更新。
- runs.csv 的 tail_mandatory_collisions 统计 TDMA 和 ALOHA 同时到达的时隙，即使 DR-DLMA 等待也无法避免。tail_avoidable_collisions 对应 DR-DLMA 与单个其他节点碰撞，表示事后若等待即可避免，并不意味着能提前预知 ALOHA 的随机选择。