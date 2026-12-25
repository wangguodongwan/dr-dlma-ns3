"""Section 6.1.4 followed by the distributed network in Section 6.1.2."""
from dataclasses import replace
from scenarios import epoch
from engine import execute
from model import preset
import sys

DELAYS=[[5,8,6],[5,8,7],[5,5,6],[3,8,6]]


def robustness():
    for j,d in enumerate(DELAYS):
        yield f'8a-{j+1}',[epoch(0,d,[(1,0,3),(2,5,2)])],1
        yield f'8b-{j+1}',[epoch(0,d,aloha=[(1,.3),(2,.6)])],1


def tasks(figure):
    if figure=='8':
        scenes=list(robustness())
    elif figure=='6':
        scenes=[('6',[epoch(0,[1,2,3,4,5,1,4,2,3],[(7,0,3),(8,4,3)],[(5,.4),(6,.2)])],5)]
    else:
        raise ValueError(figure)
    configs=[preset('strict'),preset('onehot')]
    configs.append(replace(preset('period'),capacity=12000))
    return [(*scene,c,42) for scene in scenes for c in configs]


if __name__=='__main__':
    execute(tasks(sys.argv[1]),8 if sys.argv[1]=='8' else 3)