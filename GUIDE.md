# DR-DLMA 协议机制与代码结构导读

本文档面向希望快速理解论文原理、代码架构与实验口径的读者，对应论文：

> Xiaowen Ye, Yiding Yu, and Liqun Fu, *"Deep Reinforcement Learning Based MAC Protocol for Underwater Acoustic Networks,"* **IEEE Transactions on Mobile Computing (TMC)**, vol. 21, no. 5, pp. 1625–1638, May 2022.

---

## 一、协议整体机制

### 1. 网络拓扑与通信模型（Section 3）

- **三维星型（多发单收）拓扑**：水下分布 $N$ 个发送节点（分别运行 DR-DLMA、TDMA 或 ALOHA），水面有 **1 个浮标作为唯一接入点（AP）**。
- **非 AP 节点之间互不通信**：DR-DLMA 采用纯分布式实现，水下节点之间不交换数据、也不交换任何控制或协作信令；每个节点只与 AP 交互（上行发包 + 下行听广播 ACK + 必要时与 AP 交换声学信标测量自身时延）。
- **时隙结构与传播时延**：
  - 水声传播速度 $c \approx 1500\text{ m/s}$，节点 $i$ 到 AP 的单程时延以时隙计为 $D_i = \lceil d_i / (c\tau) \rceil$。
  - 每个时隙分为前半段（节点发 DATA / AP 接收）和后半段（AP 广播 ACK / 节点监听）。
  - **碰撞规则**：碰撞只发生在 AP 侧。同一时隙内恰好有 **1** 个包到达 AP 才算成功，AP 随即广播 ACK；若 0 个包到达（空闲）或 $\ge 2$ 个包同时到达（碰撞），AP 不发 ACK。

```mermaid
flowchart LR
    subgraph Underwater["水下发送节点（互不通信）"]
        N1["DR-DLMA 节点<br/>只知道自身到 AP 的时延 D1"]
        N2["TDMA 节点<br/>周期占用固定时隙，时延 D2"]
        N3["ALOHA 节点<br/>每时隙以概率 q 发送，时延 D3"]
    end

    AP["水面浮标 AP（唯一接收端）<br/>单包到达 → 成功并广播 ACK<br/>多包同到 → 碰撞，无 ACK"]

    N1 -- "上行 DATA（滞后 D1）" --> AP
    N2 -- "上行 DATA（滞后 D2）" --> AP
    N3 -- "上行 DATA（滞后 D3）" --> AP
    AP -. "下行广播 ACK（滞后 D1）" .-> N1
```

### 2. 为什么传统 DQN 在水声网络失效 → DR-DQN 核心思想（Section 4.1）

在陆地无线网络中，传播时延可忽略，智能体在时隙 $t$ 执行动作 $a_t$ 后，下一时隙 $t+1$ 就能立刻获得该动作对应的奖励 $r_{t+1}$。但在水声网络中，节点发包需 $D$ 个时隙到 AP，ACK 回来又需 $D$ 个时隙，**反馈滞后整整 $2D$ 个时隙**。

如果像传统 DQN 一样“等收到上一个动作的反馈再做下一个动作”，信道会白白浪费 $2D$ 个时隙。DR-DQN 的解法分为两步：

1. **连续决策不等待**：智能体在每个时隙 $t$ 都立即根据当前状态 $s_t$ 采取动作 $a_t$。
2. **明智经验回放（Judicious Experience Replay）**：
   - 在时隙 $t \ge 2D$ 时，智能体收到的观测 $o_t$ 与奖励 $r_{t+1}$ 实际上属于 **$2D$ 步之前的动作 $a_{t-2D}$**，而不是刚刚执行的 $a_t$。
   - 先把当步记录存为**临时经验** $\hat{e}_t = (s_t, a_t, r_{t+1}, s_{t+1})$ 写入环形经验池。
   - 采样训练时，按**绝对时隙序号**将 $\hat{e}_i$ 与 $\hat{e}_{i+2D}$ 配对，重组出真正因果对应的**真实经验**：
     $$e_i = \bigl(s_i,\; a_i,\; r_{i+2D+1},\; s_{i+2D+1}\bigr)$$
   - 用真实经验计算 TD 目标并更新评估网络：
     $$y_i = r_{i+2D+1} + \gamma \max_{a'} Q(s_{i+2D+1}, a'; \boldsymbol{\theta}_-)$$

```mermaid
sequenceDiagram
    participant Agent as DR-DLMA 节点（时延 D）
    participant AP as 水面 AP
    participant Buf as 经验池 Replay(2D)

    Note over Agent: 时隙 t：观察 s_t，选择动作 a_t
    Agent->>AP: 发送 DATA（或保持 Wait）
    Agent->>Buf: 存临时经验 e_hat[t] = (s_t, a_t, r_{t+1}, s_{t+1})
    Note over AP: 时隙 t+D：DATA 到达 AP，判定是否碰撞
    AP-->>Agent: 若单包成功则广播 ACK（耗时 D）
    Note over Agent: 时隙 t+2D：收到属于 a_t 的观测 o_{t+2D} 与奖励 r_{t+2D+1}
    Agent->>Buf: 存临时经验 e_hat[t+2D] = (s_{t+2D}, a_{t+2D}, r_{t+2D+1}, s_{t+2D+1})
    Buf->>Agent: 训练采样重组：取 e_hat[t] 的 (s_t, a_t) + e_hat[t+2D] 的 (r_{t+2D+1}, s_{t+2D+1})
```

### 3. MDP 建模与网络结构（Section 4.3 & Section 6）

- **动作空间**：$\mathcal{A} = \{\text{Wait } (0),\; \text{Transmit } (1)\}$。
- **观测类型**（论文第 6 页脚注 3）：根据历史动作 $a_{t-2D}$ 与当前是否收到 ACK，共有 4 种组合：
  | 组合 $(a_{t-2D}, o_t)$ | 物理含义 | 标量编码 `obs` | 4 维 One-Hot（改进组） | 奖励 $r_{t+1}$ |
  |---|---|---:|---|---:|
  | `(Transmit, Successful)` | 自己发包且收到 ACK | `+1` | `[1, 0, 0, 0]` | `1` |
  | `(Transmit, Collided)` | 自己发包但无 ACK（发生碰撞） | `-1` | `[0, 1, 0, 0]` | `0` |
  | `(Wait, Successful)` | 自己等待且听到 ACK（其他节点成功） | `+2` | `[0, 0, 1, 0]` | `1` |
  | `(Wait, Vacant)` | 自己等待且无 ACK（信道空闲，或其他节点互撞） | `-2` | `[0, 0, 0, 1]` | `0` |
- **状态表示**：由最近 $M = 30$ 个对齐的动作-观测对 $z_k = (a_{k-2D}, o_k)$ 拼接而成：
  - 论文/开源标量编码：`30 × 2 = 60` 维；
  - 改进 `onehot` 编码：`30 × 4 = 120` 维（消除标量值 `{-2, -1, +1, +2}` 带来的非单调 XOR 干扰）。
- **Q 网络结构（`QNet`）**：8 层残差全连接网络——`Input(60 或 120) → FC(64, ReLU) → FC(64, ReLU) → ResBlock(64→64) × 2 → Linear(2)`，Xavier 正态初始化。

### 4. Nimble 自适应训练机制（Section 4.2 & Algorithm 1）

水下节点电池受限，不能每个时隙都反向传播。Nimble 机制通过监测滑动窗口（$N_r = 2000$ 时隙）内的平均吞吐量 $U_t$ 自动启停训练：

- **停训判据**：训练活跃期间，比较当前窗口均值 $U_t$ 与 $N_r$ 步前的均值 $U_{t-N_r+1}$，若相对变化 $|U_t - U_{t-N_r+1}| / U_{t-N_r+1} < u$（$u = 5\%$），认为策略已收敛，记录基准 $U^* = U_t$ 并**暂停梯度更新**（仅做前向推理）。
- **重训判据**：暂停期间若网络参数变化（节点移动、AP 移动、调度变更、节点增减）导致 $|U_t - U^*| / U^* > u$，立即与 AP 交换声学信标更新自身时延 $D_i$，并**重启在线训练**。
- **本仓库修复的 3 处实现细节**（见 `fig5/model.py` 中的 `Nimble`）：
  1. 重启时清空旧 `history`，强制至少重新收集满一个完整窗口 $N_r$ 后才允许再次停训（避免原直译写法下“重启 1 步立刻再次停训、锁死劣化策略”的 Bug）；
  2. 重启时将探索率恢复至 `retrain_eps`（避免 $\epsilon$ 停留在 `0.001` 无法重新试错）；
  3. 改进模式下支持首次停训保护（`min_updates = 6000`）与暂停期纯贪心（`pause_greedy = True`），防止收敛后被随机探索带偏出周期轨道。

---

## 二、代码目录结构与数据流

### 1. 整体模块交互图

```mermaid
flowchart TB
    subgraph NS3["C++ 离散事件信道（ns-3.38 + AquaSimSimplePropagation）"]
        C1["channel.cpp<br/>单 TDMA（根目录基准）"]
        C2["fig5/channel.cpp<br/>TDMA / ALOHA / 混合（Fig. 5）"]
        C3["stages/p2/channel.cpp<br/>多发送端 + 动态时延变化（Fig. 6–10）"]
    end

    subgraph Core["Python 共享学习内核（fig5/）"]
        M["fig5/model.py<br/>Config / QNet / Learner / Replay / Nimble / InsideRMS"]
        P["fig5/policy.py<br/>Controller（因果闭环）/ PeriodFit（可选对照）"]
    end

    subgraph Drivers["实验驱动层"]
        D1["根目录：train.py / original.py / verify.py / report.py"]
        D2["Fig. 5：fig5/experiment.py / oracle.py / report.py / plot.py"]
        D3["Fig. 6–10：stages/p2/engine.py / dynamic.py / static.py / homogeneous.py / reservation.py"]
    end

    subgraph Audit["防篡改与回归审计层"]
        A1["stages/guards.py + static_channels.json + upstream.json"]
        A2["stages/regression.sh + stages/snapshot.py"]
        A3["stages/p2/audit.py + distributed.py"]
    end

    C1 -. "ctypes (.so)" .-> D1
    C2 -. "ctypes (.so)" .-> D2
    C3 -. "ctypes (.so)" .-> D3
    M --> P
    P --> D1
    P --> D2
    P --> D3
    D1 --> A2
    D2 --> A2
    D3 --> A3
    A1 --> A2
```

### 2. 目录树与核心文件职责

```text
dr-dlma/
├── README.md                  # 项目入口说明、最终总览与复跑命令
├── GUIDE.md                   # 本文件：论文协议机制与代码结构导读
├── channel.cpp                # ns-3.38 单 DR + 单 TDMA 时隙信道（编译为 build/channel.so）
├── environment.py             # ctypes 封装 ns-3 信道与原作者 env.py 对照接口
├── model.py                   # 兼容导出层（转发自 fig5/model.py）
├── train.py                   # 根目录训练入口（支持 github / strict-paper / improved）
├── original.py                # 最小适配运行作者原 Run.py + Brain.py（PyTorch 替换 TF1/Keras）
├── verify.py                  # 55,000 时隙差分测试 + Replay / Nimble / One-hot 单元测试
├── report.py                  # 根目录汇总脚本与初版对比图生成
├── run.sh / sweep.sh / reproduce.sh
│
├── fig5/                      # 共享学习核心 + 论文 Fig. 5（6.1.1 节）完整复现
│   ├── model.py               # 共享核心：Config、QNet、Learner、Replay、Nimble、InsideRMS
│   ├── policy.py              # 共享因果控制器 Controller（严禁输入 AP 掩码）与可选 PeriodFit
│   ├── channel.cpp            # 支持 TDMA / ALOHA / 混合三场景的 ns-3 信道
│   ├── experiment.py          # Fig. 5 32 参数点 × 5 种子并行训练与信道核验（--check）
│   ├── oracle.py              # 独立百万时隙理论最优策略校验（验证 Table 2 式 (3)）
│   ├── extract_reference.py   # 从原论文 PDF 矢量图提取 Fig. 5 读数至 reference/paper.csv
│   ├── report.py / plot.py    # 轨迹审计、统计表格生成与对比/热力图绘制
│   └── results/               # 汇总 CSV、误差表、审计 JSON 与对比图
│
└── stages/                    # 分阶段消融（P0/P1）与论文 Fig. 6–10（P2）
    ├── README.md / P0.md / P1.md / P2.md
    ├── guards.py              # 校验 upstream 与静态 channel.cpp 的 SHA-256 未改动
    ├── regression.sh          # 一键回归验证脚本（p0 / p1 / p2 / quick）
    ├── snapshot.py            # 生成 P0/P1/P2 回归报告与消融图
    ├── results/               # P0 五种子消融与全量 32 点对比表、acceptance.json、图表
    └── p2/                    # 论文 Fig. 6、7、8、9、10 复现
        ├── README.md          # P2 实验口径、结果与多智能体深度诊断
        ├── channel.cpp        # 支持多发送端、时延动态变化的 ns-3 AP 信道
        ├── engine.py          # 多智能体独立控制器驱动引擎（独立 RNG、动态信标测距）
        ├── scenarios.py       # Fig. 9a–9d 动态场景定义
        ├── dynamic.py         # Fig. 9 & Fig. 10 训练入口（Nimble vs 持续训练）
        ├── static.py          # Fig. 8（多时延鲁棒性）与 Fig. 6（5 DR 分布式共存）入口
        ├── homogeneous.py     # Fig. 7（4 同构 DR-DLMA 节点）入口
        ├── reservation.py     # Fig. 7 理想时隙级 Slotted FAMA 与 DOTS 近似模型
        ├── audit.py / distributed.py / report.py / static_report.py / compare7.py
        └── results/           # Fig. 6–10 全部数据表与对比图
```

> 注：`upstream/` 为作者 GitHub 原始仓库（commit `31baf05c5f5f35250bc0849ec42bb663d9f4ebe0`），不随本仓库提交，按 `README.md` 中的两行 `git` 命令即可恢复；`runs/`、`build/` 等大体积中间产物亦由 `.gitignore` 忽略。

---

## 三、论文图表 ↔ 代码与结果映射表

| 论文章节与图表 | 实验内容 | 入口脚本 | 主要结果与图表 |
|---|---|---|---|
| **基准核验** | 作者开源代码 `SimulCode`（1 DR + 1 TDMA, $X=9$）逐槽对齐 | `bash run.sh test`<br>`python original.py` | `results/verification.json`<br>`results/comparison.json` |
| **Sec. 6.1.1 / Fig. 5** | 1 DR-DLMA 与 TDMA / ALOHA / 混合共存（32 点 × 5 种子） | `cd fig5 && bash reproduce.sh`<br>`bash stages/p0.sh` | `stages/results/throughput.png`<br>`stages/results/ablation.png`<br>`stages/results/comparison.csv` |
| **Sec. 6.1.2 / Fig. 6** | 5 DR-DLMA + 2 TDMA + 2 ALOHA 分布式共存 | `cd stages/p2 && bash run.sh static.py 6` | `stages/p2/results/fig6.png`<br>`stages/p2/results/fig6.csv` |
| **Sec. 6.1.3 / Fig. 7** | 4 同构 DR-DLMA 对比 Slotted FAMA / DOTS | `cd stages/p2 && bash run.sh homogeneous.py`<br>`bash run.sh compare7.py` | `stages/p2/results/fig7.png`<br>`stages/p2/results/fig7.csv` |
| **Sec. 6.1.4 / Fig. 8** | 4 组不同传播时延组合下的鲁棒性 | `cd stages/p2 && bash run.sh static.py 8` | `stages/p2/results/fig8.png`<br>`stages/p2/results/fig8.csv` |
| **Sec. 6.2.1–6.2.4 / Fig. 9** | 节点移动 / AP 移动 / 调度变化 / 节点增减自适应 | `cd stages/p2 && bash run.sh dynamic.py` | `stages/p2/results/fig9-onehot.png`<br>`stages/p2/results/fig9-strict.png` |
| **Sec. 6.2.5 / Fig. 10** | Nimble vs 持续训练的更新次数（能耗）与运行时间对比 | `cd stages/p2 && bash run.sh report.py` | `stages/p2/results/fig10.png`<br>`stages/p2/results/fig10.csv` |

---

## 四、实验模式口径说明

为了兼顾“忠实复现论文原设定”与“稳定收敛验证”，代码严格区分了多组预设（定义见 `fig5/model.py:preset()`）：

1. **`github` 兼容模式**：保留作者开源代码中 `lag=9`、物理下标 `+9` 采样与历史状态拼接写法，用于与原作者 `Run.py` 做 50,000 时隙逐槽零差异校验。
2. **`strict-paper` 模式**：严格按论文 Table 3 超参（60 维标量状态、`RMSprop lr=0.01`、缓冲 500、探索 `0.1 → 0.001` 衰减 `0.996`、窗长 2000、阈值 5%），仅修复 Nimble 重训清历史与恢复探索的逻辑 Bug。另支持 `--optimizer keras-rmsprop` 对比分母 $\sqrt{v+\epsilon}$ 差异。
3. **`improved / onehot` 模式（推荐的纯 DR-DQN 主基线）**：完全保持纯神经网络决策，在修复 Nimble 的基础上，采用论文脚注 3 语义的 **4 维 one-hot 状态编码（120 维）** + `Adam(lr=7e-4)` + 梯度裁剪 + 缓冲 `4000` + 更平缓的探索衰减（`0.5 → 0.01`）。单智能体场景（Fig. 5、8、9）稳定逼近理论最优。
4. **`improved / period` 模式（附带混合对照）**：在 `onehot` 基础上叠加本地因果 BIC 周期奖励估计器（`PeriodFit`，缓冲 12,000）。需明确：当经验成功率差大于 `0.06` 时由周期表格主导决策，**已不属于纯 DR-DQN 算法**，仅作补充对照，不替代纯 `onehot` 主结果。

---

## 五、复现中的关键发现与局限

1. **论文 Fig. 5(c) 原图勘误**：按论文 Table 2 与作者补充材料式 (3)，$X=2$、$q=0.7/0.9$ 时的理论最优吞吐量上限是 $p(1-q)+(1-p)q = 0.62 / 0.74$（已由 `fig5/oracle.py` 100 万时隙验证），而论文 Fig. 5(c) 上图误绘成了 `0.70 / 0.90`。本仓库所有主误差指标 `mae_theory` 均以公式理论上限为准，并保留原图读数作次要对照。
2. **状态编码与欠探索是单智能体收敛瓶颈**：旧版标量 `obs ∈ {-2, -1, 1, 2}` 对 TDMA/非 TDMA 呈非单调 XOR 分布，且 `epsilon` 仅 1,150 步就衰减到 `0.001` 导致稀有动作 Q 值冻死；改用 4 维 one-hot + 合理探索/回放后，Fig. 5(a) 全部 11 点均稳定达到 `1.0000 ± 0.0000`，Fig. 5(c) `X=2, q=0.3` 从 `0.5648` 提升至 `0.6742`。
3. **多智能体非平稳性与公平性挑战（Fig. 6 & Fig. 7）**：
   - 单智能体的大缓冲（4000）与慢衰减探索在 4–5 个独立节点并发学习时反而引入过期非平稳样本，加剧互撞；
   - 论文的全局总吞吐奖励不约束节点公平性，Fig. 7 中 `strict-paper` 虽达到 `0.9980`，但由单节点独占（Jain 指数 `0.25`）；Fig. 6 中外部节点本身静默吞吐已达 `0.464`（理论上限 `0.480`），5 个无通信智能体难以在 `+0.016` 的极窄增益空间内稳定协同。
4. **仿真建模边界**：C++ 信道层调用了 ns-3.38 的 `AquaSimSimplePropagation::PDelay` 与 `Simulator::Schedule`，实现论文的理想时隙碰撞模型（整数时延、可靠 ACK、无多径衰落与真实物理层）；Fig. 7 的 Slotted FAMA / DOTS 也采用理想等长时隙近似模型，因此吞吐绝对值不同于完整物理层协议栈。
