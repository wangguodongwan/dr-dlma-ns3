"""Each epoch starts at the listed slot. TDMA entries are (node, start phase, length)."""
def epoch(start, delays, tdma=(), aloha=()):
    return dict(start=start,delays=list(delays),tdma=[list(t) for t in tdma],aloha=[list(a) for a in aloha])


def dynamic():
    pair=[(1,0,3),(2,4,4)]
    return {
        '9a':[epoch(0,[5,2,3],pair),epoch(20000,[6,2,3],pair),epoch(35000,[6,1,3],pair)],
        '9b':[epoch(t,d,[(1,8,2)],[(2,.2)]) for t,d in [(0,[3,3,4]),(25000,[2,4,5])]],
        '9c':[epoch(t,[5,3,2],[(1,10-x,x)],[(2,q)]) for t,x,q in [(0,7,.1),(20000,7,.6),(35000,2,.6)]],
        '9d':[epoch(0,[4,3,2,6],aloha=[(1,.1),(2,.6)]),
              epoch(20000,[4,3,2,6],aloha=[(1,.1)]),
              epoch(35000,[4,3,2,6],[(3,8,2)],[(1,.1)])]
    }