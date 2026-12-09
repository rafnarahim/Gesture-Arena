import numpy as np

def detect_gesture(hand):
    p=np.array([[v.x,v.y,v.z] for v in hand])
    angles=[]
    for a,b,c in [(5,6,8),(9,10,12),(13,14,16),(17,18,20)]:
        u,v=p[a]-p[b],p[c]-p[b]
        den=np.linalg.norm(u)*np.linalg.norm(v)
        angles.append(np.degrees(np.arccos(np.clip(np.dot(u,v)/den,-1,1))) if den>1e-9 else 0)
    opened=[a>150 for a in angles]; closed=[a<125 for a in angles]
    if all(closed): return 'Rock'
    if all(opened): return 'Paper'
    if all(opened[:2]) and all(closed[2:]): return 'Scissors'
    return 'Unknown'
