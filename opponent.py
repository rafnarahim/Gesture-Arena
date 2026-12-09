import random
from collections import Counter
MOVES=('Rock','Paper','Scissors')
COUNTER={'Rock':'Paper','Paper':'Scissors','Scissors':'Rock'}
LEVELS=('Easy','Medium','Hard','Expert')
def choose(history, level):
    if level=='Easy' or len(history)<3: return random.choice(MOVES)
    freq=Counter(history[-30:]); trans=Counter(b for a,b in zip(history,history[1:]) if a==history[-1])
    if level=='Medium': scores=freq
    elif level=='Hard': scores=trans or freq
    else:
        recent=Counter(history[-8:]); scores={m: .25*(freq[m]+1)/(sum(freq.values())+3)+.5*(trans[m]+1)/(sum(trans.values())+3)+.25*(recent[m]+1)/(sum(recent.values())+3) for m in MOVES}
    best=max(scores.get(m,0) for m in MOVES)
    prediction=random.choice([m for m in MOVES if scores.get(m,0)==best])
    return COUNTER[prediction] if random.random()>.12 else random.choice(MOVES)
def winner(a,b):
    return 0 if a==b else (1 if COUNTER[b]==a else 2)
