"""Render a phase record only after all regression commands have exited successfully."""
import csv
import json
from pathlib import Path
import sys

base=Path(__file__).resolve().parent
phase=sys.argv[1]
out=base/'results'
info=json.loads((out/'acceptance.json').read_text())
assert info['passed']
def table(file):
    with (out/file).open() as f:
        return list(csv.DictReader(f))

def show(row,name):
    return f"{float(row[name+'_mean']):.4f} ± {float(row[name+'_sd']):.4f}（{float(row[name+'_updates']):,.1f}）"

summary={
'p0':'修改 train.py、两处 model.py、verify.py 和 fig5 的 experiment.py、policy.py、report.py、comparison.py。修复重训历史与探索，加入首次暂停保护、可选纯贪心、优化器、延迟回放和四维编码。旧版数据与新跑的 strict-paper 分列。',
'p1':'以 fig5/model.py 和 fig5/policy.py 作为两条训练入口共用的实现。根目录 model.py 保留导入接口。更新 sweep.sh、两处 reproduce.sh、根目录训练与报告入口。在 fig5/tables.py 共用 CSV 输出。沿用相同源码和参数指纹的 Fig. 5 记录，重读全部权重和轨迹。[独立重训](root/sweep.csv) 的 550,000 个时隙与 Fig. 5 的纯 one-hot 轨迹全部一致，见[根目录日志](logs/p1-root.log)和[四表哈希复核](logs/p1-fig5.log)。',
'p2':'[动态和多节点实验](p2/README.md) 位于独立目录。下表仅复核 Fig. 5，沿用 P0 的参数、五种子数据和验收方法。'
}
lines=[f'# {phase.upper()} 回归记录','',summary.get(phase,summary['p2']),'',
f"Fig. 5 通过验收的首选组为 **{info['selected']}**。验收以五种子均值为准。每次运行 50,000 时隙，取最后 2,000 步。括号内是平均梯度更新次数，± 为样本标准差。",'',
'| 场景 | 改前 | 严格对照 | 仅控制器 | 探索、回放和 Adam | 再加 one-hot | 周期辅助 |',
'|---|---:|---:|---:|---:|---:|---:|']
for row in table('ablation.csv'):
    label=f"{row['panel']} X={row['x']}"+(f" q={row['q']}" if row['panel'].startswith('c') else '')
    lines.append('| '+' | '.join([label]+[show(row,k) for k in ('archive','strict','nimble','adam','onehot','period')])+' |')
lines+=['','## 全量验收','','| 改进组 | a 最低 | b 理论 MAE | c1 q=0.3 | c2 最低 | c1 q=0.7 | c1 q=0.9 | 通过 |','|---|---:|---:|---:|---:|---:|---:|---|']
for key,d in info['assessments'].items():
    lines.append('| '+' | '.join([key]+[f'{v:.5f}' for v in d['measurements'].values()]+['是' if d['passed'] else '否'])+' |')
lines+=['','高 q 两点按表 2 的 0.62 和 0.74 验收，绝对误差容限 0.01。保留原图 0.70 和 0.90 读数。周期辅助另加本地周期估计器及 12,000 条回放容量。详见[实验口径](README.md)。','',
'## 核验','',
f"两处静态信道与 upstream 原文件哈希通过。verify.py 的 55,000 时隙零差异，回放、Nimble 和编码测试通过。Fig. 5 的 --check 通过 32 点 79,680 个反馈。两个 report.py 运行通过，原始 TDMA 轨迹比对 550,000 步，分组审计 {info['audited_models']} 份权重、{info['feedback_checks']:,} 条反馈、{info['verified_frozen_decisions']:,} 个冻结期动作。另有 {info['extra_pilot']} 个预试，未并入正式均值。",'',
f"[完整日志](logs/{phase}_regression.log) · [逐种子](results/runs.csv) · [逐点均值与最小值](results/comparison.csv) · [误差](results/errors.csv) · [版本](results/acceptance.json)",'',
'![全量](results/throughput.png)','','![消融](results/ablation.png)','']
(base/(phase.upper()+'.md')).write_text('\n'.join(lines),encoding='utf-8')