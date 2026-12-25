# DR-DLMA 在 ns-3.38 中的复现

本仓库复现 Ye、Yu、Fu 的论文 *Deep Reinforcement Learning Based MAC Protocol for Underwater Acoustic Networks*（IEEE TMC，2022），覆盖 **Fig. 5 至 Fig. 10** 全部核心实验，基于 **ns-3.38 (`AquaSimSimplePropagation`) + PyTorch** 实现，并通过逐时隙因果对齐、Oracle 理论上限核验与多轮消融审计。

> **快速上手**：如果你是第一次阅读本项目，建议先看 **[协议机制与代码结构导读（GUIDE.md）](GUIDE.md)**，其中用流程图和对照表完整梳理了 DR-DLMA / DR-DQN / Nimble 原理、代码模块关系以及复现关键发现。

## 最终复现总览（Fig. 5 – Fig. 10）

详细数据与阶段报告见：[分阶段总索引](stages/README.md) · [P0 五种子消融](stages/P0.md) · [P1 代码重构与回归](stages/P1.md) · [P2 动态与多节点实验（Fig. 6–10）](stages/p2/README.md)。

| 论文图表 | 场景说明 | 理论最优 | 纯神经网络主基线（`improved/onehot`） | 严格论文超参（`strict-paper`） | 关键说明与链接 |
|---|---|---:|---:|---:|---|
| **Fig. 5(a)** | 1 DR + 1 TDMA（$X=0\dots10$，5 种子） | `1.000` | 全 11 点 **`1.0000 ± 0.0000`** | `X=1: 0.925`, `X=9: 0.940` | [P0 消融](stages/P0.md) · [对比图](stages/results/throughput.png) |
| **Fig. 5(b)** | 1 DR + 1 ALOHA（$q=0\dots1$，5 种子） | V 形 `1→0.5→1` | 理论 MAE **`0.0097`** | — | [Fig. 5 说明](fig5/README.md) |
| **Fig. 5(c)** | 1 DR + 1 TDMA + 1 ALOHA（5 种子） | `c1(2,0.3)=0.70`<br>`c2=0.90`<br>`c1(2,0.7/0.9)=0.62/0.74` | `c1(2,0.3)`: **`0.6742`**<br>`c2`: **`0.8970–0.8996`**<br>`q=0.7/0.9`: `0.6086/0.7356` | `c1(2,0.3): 0.5568`<br>`c2: 0.846–0.894` | 发现并验证原图 `q=0.7/0.9` 勘误（见 [oracle.csv](fig5/results/oracle.csv)）；另附 BIC 周期混合对照 `period` |
| **Fig. 6** | 5 DR + 2 TDMA + 2 ALOHA（分布式） | `0.480`（静默 `0.464`） | `0.0515`（IQL 非平稳互撞） | `0.1275` | 附静默反事实检验与公平性诊断，见 [P2 报告](stages/p2/README.md) |
| **Fig. 7** | 4 同构 DR vs Slotted FAMA / DOTS | `1.000` | `0.4680`（Jain `0.605`） | **`0.9980`**（单节点独占，Jain `0.25`） | SFAMA `0.0465` / DOTS `0.2035`（等长时隙简化模型），见 [fig7.png](stages/p2/results/fig7.png) |
| **Fig. 8** | 4 组传播时延组合鲁棒性 | `8a: 1.00`, `8b: 0.54` | `8a`: 全 **`1.0000`**<br>`8b`: `0.482–0.511` | `8a`: `0.899–1.000`<br>`8b`: `0.497–0.546` | [fig8.png](stages/p2/results/fig8.png) |
| **Fig. 9 & 10** | 动态移动/调度/增减 + Nimble 节能耗时 | `9a–9d`: `1.0/0.8/0.56/0.9` | 末段 `0.967 / 0.782 / 0.553 / 0.884`<br>更新节省 **`56.3%–80.0%`** | 末段 `1.000 / 0.666 / 0.563 / 0.845`<br>更新节省 `45.0%–66.4%` | [fig9-onehot.png](stages/p2/results/fig9-onehot.png) · [fig10.png](stages/p2/results/fig10.png) |

![Fig. 5 全量吞吐量对比](stages/results/throughput.png)

![Fig. 9 动态场景自适应曲线（improved / one-hot）](stages/p2/results/fig9-onehot.png)

---

[论文脚注 4 的原作者开源代码](https://github.com/xwYe/DR-DLMA/tree/31baf05c5f5f35250bc0849ec42bb663d9f4ebe0/SimulCode)（1 DR-DLMA + 1 TDMA + 1 AP）按 `upstream/` 目录组织，不在本仓库中重复提交（见文末克隆命令）。新版入口共用 `fig5/model.py` 和 `fig5/policy.py`，根目录 `model.py` 仅作兼容导出。下文保留初版存档记录与完整复跑命令。

## 初版存档结果（旧控制器）

每次运行 50,000 个时隙，最后 2,000 个时隙的成功包数除以 2,000 即总吞吐量。新实验种子为 42。默认 TDMA 每帧占最后 9 个时隙。

|实验|DR-DLMA|TDMA|合计|参数更新次数|
|---|---:|---:|---:|---:|
|作者仓库随附的历史样本|0.1000|0.8995|0.9995|未知|
|作者 Run.main 与 Brain.DQN，PyTorch 适配|0.1000|0.8990|0.9990|49,799|
|ns-3，GitHub 兼容模式|0.1000|0.8990|0.9990|49,799|
|ns-3，论文模式|0.1000|0.8990|0.9990|3,889|

同一 Docker 环境中，作者主循环经适配后与 ns-3 兼容模式的两路奖励在全部 50,000 个时隙完全一致。独立测试还覆盖了 X 从 0 到 10 的 55,000 个时隙，ns-3 和 Python 环境输出的观测、总奖励、两路分项奖励无差异。历史样本的初始权重和随机数序列未知，不能据此要求逐点重合。

![吞吐量与 TDMA 占用量](results/throughput.png)

[图 5(a) 全部数据](results/fig5a.csv)中 8 组末窗吞吐量至少为 0.9975。X 为 1、6、7 时分别为 0.9290、0.9000、0.9815。理论上限为 1，单随机种子的结果没有在每个点都达到上限。X=6 时在时隙 43831 恢复更新，下一时隙又暂停，说明稳定性判据并不保证最优。X=1 关闭暂停后得到 0.9435，仍低于 1。图中右侧纵轴放大了差异，左侧只展示前一万个时隙，窗口未满时用已收到的时隙数作分母。

## PowerShell 运行命令

使用现有 Docker Desktop Linux 容器 `AquaSimdev`，挂载目录为 `F:\search\docker-AquaSimdev` 到 `/workspace`。若容器已启动，可跳过第一行。

```powershell
docker start AquaSimdev
$work = '/workspace/ns-3.38/scratch/dr-dlma'
docker exec -u ns3user -w $work AquaSimdev bash run.sh test
docker exec -u ns3user -w $work AquaSimdev bash run.sh --mode github --slots 50000
docker exec -u ns3user -w $work AquaSimdev bash run.sh --mode strict-paper --used 9 --seed 42
```

下面的命令核验旧对照，运行新版 improved onehot、种子 42 的 11 点扫描并生成 [新表](stages/root/sweep.csv)。附加 --github 可以刷新原始适配和 GitHub 对照，默认保留原结果。只需快速检查时可用 `bash run.sh --slots 500`。

```powershell
docker exec -u ns3user -w $work AquaSimdev bash reproduce.sh
```

- `bash sweep.sh` 逐个补齐 X=0 到 10，已存在 summary.json 的组会跳过。加 `--force` 全部重算。
- `bash run.sh --mode strict-paper --used 1 --continuous` 关闭自适应暂停。新结果写入 stages/root 下按模式、变体和版本隔离的子目录。
- `bash run.sh --backend reference` 使用作者 env.py 替代 ns-3，继续使用移植后的训练代码。Windows 主机上也可用 `python -Bu train.py --backend reference`。
- 单独运行作者训练主循环用 `~/dqn-venv/bin/python -Bu original.py`，只重算图表用 `~/dqn-venv/bin/python -Bu report.py`。这两条命令在容器工作目录内执行。
- `results/` 内的每次 ns-3 实验均提供 summary.json、trace.csv、agent.txt、TDMA.txt 和 policy.pt。trace.csv 的 action 对应本时隙，obs、agent、tdma 对应 feedback_for 指向的历史动作。updated 表示本时隙是否执行参数更新。策略文件为 model.QNet 的 state_dict，不含优化器或回放池。
- [逐时隙测试](results/verification.json)与[训练对照](results/comparison.json)由 verify.py 和 report.py 生成。报告脚本重新读取奖励和逐时隙记录，并核对滑动均值、更新次数和最后窗口统计。

## 实现约定与差异

1. **ns-3 环境**。channel.cpp 由 run.sh 编译为独立动态库，environment.py 用 ctypes 驱动。三个 ns-3 Node 固定在 7500、-12000、0 米。以 1 秒为一个归一化时隙，AquaSimSimplePropagation::PDelay 得到单程 5 和 8 个时隙。Simulator 调度 Packet 到达、AP 同时隙碰撞和反馈返回。TDMA 提前启动，以匹配原代码中跨帧到达的在途分组。这里按论文使用理想时隙碰撞和可靠反馈，未经过完整 Aqua-Sim 设备、物理层、噪声、衰减或真实 ACK 包收发。
2. **作者入口**。original.py 加载原 Brain.py 中的 DQN 类并调用 Run.main，避开旧 TensorFlow 1.x 会话初始化，仅替换 Keras 模型工厂并减少控制台输出。输出重定向到 results/original-torch-s42。模型使用 PyTorch Xavier 正态初始化，未复用 Keras 各层随机数实现。原始 TensorFlow/Keras 软件栈没有安装或验证。
3. **兼容模式**。作者 env.step 在时隙结束时返回反馈。编号从 0 开始，动作 0 的反馈在第 10 次调用返回，即索引 9。保留 Run.py 从历史动作时刻的状态构造后继状态的写法，以及 Brain.py 在回放池中按物理下标加 9 采样的行为。该写法可能取到尚未填充的行或跨越环形写入点，保留它是为了核对作者结果。
4. **论文模式**。动作 0 的反馈标记在索引 10。按式 (8)、(9) 构造连续历史，按绝对时隙编号在环形池内配对 i 和 i+10，用后者的奖励与后继状态更新前者的动作价值。按算法 1 启停更新，窗口 2000，阈值 5%。为避免比较不完整的窗口，两个比较值均来自完整窗口，分母为零时继续学习。目标网络沿用原程序每 200 次梯度更新同步。时延固定，无动态测距。
5. **网络及训练**。状态含 30 个动作与观测对，输入维度 60。两层全连接加两个残差块，每层 64 个单元，ReLU，输出两个动作值。RMSprop 学习率 0.01，折扣 0.95，探索率 0.1 每时隙乘 0.996 至下限 0.001。回放池 500，批大小 32，首次更新为索引 201。输出中正观测为成功，1 代表本节点，2 代表 TDMA，-1 代表碰撞，-2 代表空闲，0 代表尚无反馈。

## 环境与文件

复用容器内 `/home/ns3user/dqn-338` 的 ns-3.38 默认构建与 `/home/ns3user/dqn-venv`。实际环境为 Ubuntu 24.04、Python 3.12.3、PyTorch 2.5.1+cpu、NumPy 1.26.4、Matplotlib 3.11.2。run.sh 会检查 ns-3 版本和指定源码中的 Aqua-Sim 传播模型与构建副本一致。可通过 NS338_ROOT、DR_PYTHON 指向同配置构建及解释器。C++ 入口只在本目录下的 build/ 编译，无需修改 ns-3 CMake 或旧 DQN。

若复制代码时未带 upstream，需在本目录恢复以下版本。当前本机已经包含该目录。

```bash
git clone https://github.com/xwYe/DR-DLMA.git upstream
git -C upstream checkout 31baf05c5f5f35250bc0849ec42bb663d9f4ebe0
```

上层 scratch/.gitignore 默认忽略新目录。如需版本管理，请单独选择本目录的源码和说明，避免把嵌套仓库、编译产物及训练记录一起提交。