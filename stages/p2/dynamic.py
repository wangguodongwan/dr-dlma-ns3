from dataclasses import replace
from engine import execute
from scenarios import dynamic
from model import preset


def tasks():
    return [(name,epochs,1,replace(preset(group),continuous=cont),42)
            for group in ('onehot','strict') for name,epochs in dynamic().items() for cont in [False,True]]


if __name__=='__main__':
    execute(tasks(),8)