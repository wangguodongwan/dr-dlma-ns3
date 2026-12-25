"""Causal learner loop. The only feedback input is a local observation, never an AP mask."""
from collections import deque
import numpy as np
from model import Learner,Nimble,Replay,advance


class PeriodFit:
    """Optional contextual reward estimator. Infer period from local bandit feedback by BIC."""
    def __init__(self,c):
        self.cfg=c
        self.clear()

    def clear(self):
        self.rows=deque(maxlen=self.cfg.capacity)
        self.delta=None

    def add(self,t,a,r):
        self.rows.append((t,a,r))
        c=self.cfg
        if len(self.rows)<c.period_interval or (t+1)%c.period_interval:
            return
        ts,actions,y=np.asarray(self.rows).T
        best=np.inf
        for k in range(1,c.period_limit+1):
            ids=2*(ts%k)+actions
            n=np.bincount(ids,minlength=2*k)
            s=np.bincount(ids,weights=y,minlength=2*k)
            prob=(s+.5)/(n+1)
            score=-2*(s@np.log(prob)+(n-s)@np.log1p(-prob))+2*k*c.period_penalty*np.log(len(y))
            if score<best:
                best=score
                self.delta=(prob[1::2]-prob[::2]).tolist()


class Controller:
    def __init__(self,c,lag=10):
        self.c=c
        self.agent=Learner(c)
        self.control=Nimble(c)
        self.period=PeriodFit(c) if c.period_limit else None
        self.events=[]
        self.reset_link(lag)

    def reset_link(self,lag):
        self.lag=lag
        self.replay=Replay(lag,self.c)
        self.state=np.zeros(self.c.dim,np.float32)
        self.pending=deque()
        self.history=deque()
        self.successes=0
        if self.period:
            self.period.clear()

    def act(self,t):
        d=self.period.delta if self.period else None
        prior=d[t%len(d)] if d else None
        action=self.agent.act(self.state,self.control.active,prior)
        self.pending.append((t,action))
        return action

    def receive(self,t,action,obs):
        c=self.c
        r=int(obs>0)
        if len(self.pending)>self.lag:
            i,sent=self.pending.popleft()
            if t-i!=self.lag or obs==0:
                raise ValueError((t,i,obs))
            nxt=advance(self.state,sent,obs)
            self.replay.push(self.state,action,r,nxt)
            self.state=nxt
            if self.period and self.control.active:
                self.period.add(i,sent,r)
        elif obs:
            raise ValueError('unexpected feedback during link initialization')
        updated=(t>=c.warmup and self.control.active and self.replay.count>self.lag
                 and (t-c.warmup)%c.stride==0)
        if updated:
            self.agent.fit(*self.replay.sample())
        self.history.append(r)
        self.successes+=r
        if len(self.history)>c.window:
            self.successes-=self.history.popleft()
        if len(self.history)==c.window:
            avg=self.successes/c.window
            event=self.control.observe(avg,self.agent)
            if event:
                self.events.append((t,event,avg,self.agent.epsilon,self.agent.updates))
                if event=='resume' and self.period:
                    self.period.clear()
        return updated

    def extra(self):
        return dict(events=self.events,epsilon=self.agent.epsilon,
                    phase_advantage=self.period.delta if self.period else None)