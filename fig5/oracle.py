"""Independent model-aware check for Fig. 5(c), X=2, q=0.7 or 0.9.
For these probabilities the best causal policy is never to transmit.
Use one million decisions per q. Independent ALOHA stream from the training runs.
"""
from experiment import start, ROOT, optimum, LAG
import numpy as np
import csv

N = 1_000_000
def run(q10):
    rng=np.random.default_rng(99991+q10)
    b=(rng.random(N+LAG+8)<q10/10).astype(np.uint8)
    env=start('c1',2,b)
    step=env.fig_step
    try:
        raw=np.fromiter((step(0,int(i)) for i in b[8:]),dtype=np.int8)
    finally:
        env.fig_close()
    m=raw[LAG-1:LAG-1+N]
    t=np.arange(N)
    assert np.array_equal(m,2*((t+5-8)%10>=8)+4*b[t+7])
    counts=np.bincount(m,minlength=8)
    throughput=(counts[2]+counts[4])/N
    benchmark=optimum(2,q10)
    assert abs(throughput-benchmark)<.003
    return [2,q10/10,N,99991+q10,counts[2],counts[4],counts[6],counts[0],throughput,round(benchmark,5)]

if __name__=='__main__':
    rows=[run(7),run(9)]
    print(rows)
    with (ROOT/'results'/'oracle.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('x q slots seed tdma_success aloha_success collision idle ns3_oracle theory'.split())
        w.writerows(rows)