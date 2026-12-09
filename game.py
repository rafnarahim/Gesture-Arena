import cv2
import mediapipe as mp
import numpy as np
import random, time, math, threading
from pathlib import Path
from collections import Counter, deque
from gesture_detector import detect_gesture
from opponent import MOVES, LEVELS, choose, winner
try:
    import winsound
except ImportError:
    winsound=None
W,H=1280,720
NAME='Gesture Arena'
BG=(25,18,12); PANEL=(48,35,25); WHITE=(245,245,245); TEAL=(185,230,45); PURPLE=(245,155,190); MUTED=(170,160,150)
FONT=cv2.FONT_HERSHEY_SIMPLEX
LINKS=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
def sound(kind):
    if not winsound: return
    notes={'tick':[(600,80)],'win':[(660,100),(880,100),(1100,180)],'lose':[(400,150),(250,180)],'draw':[(520,140)]}[kind]
    def play():
        try:
            for hz,ms in notes: winsound.Beep(hz,ms)
        except RuntimeError: pass
    threading.Thread(target=play,daemon=True).start()
def text(img,s,x,y,scale=.7,color=WHITE,center=False):
    if center: x-=cv2.getTextSize(s,FONT,scale,2)[0][0]//2
    cv2.putText(img,s,(int(x),int(y)),FONT,scale,color,2,cv2.LINE_AA)
def panel(img,x,y,w,h,color=PANEL):
    cv2.rectangle(img,(x,y),(x+w,y+h),color,-1)
def hand_art(img,move,cx,cy,t):
    # Original vector hand illustration, no external image files.
    cy+=int(9*math.sin(t*9)); skin=(155,190,245); edge=(85,120,180)
    cv2.circle(img,(cx,cy),135,(75,48,65),-1,cv2.LINE_AA)
    cv2.circle(img,(cx,cy),135,PURPLE,2,cv2.LINE_AA)
    if move not in MOVES:
        text(img,'?',cx,cy+35,3,PURPLE,True); return
    palm=np.array([(cx-58,cy-15),(cx+55,cy-15),(cx+57,cy+60),(cx+32,cy+88),(cx-34,cy+88),(cx-60,cy+50)],np.int32)
    cv2.fillPoly(img,[palm],skin,cv2.LINE_AA); cv2.polylines(img,[palm],True,edge,2,cv2.LINE_AA)
    for i,(dx,length) in enumerate(zip([-43,-14,15,44],[78,100,87,63])):
        extended=move=='Paper' or (move=='Scissors' and i<2)
        top=cy-length if extended else cy-26
        cv2.line(img,(cx+dx,cy+9),(cx+dx,top),edge,27,cv2.LINE_AA)
        cv2.line(img,(cx+dx,cy+9),(cx+dx,top),skin,23,cv2.LINE_AA)
    thumb_end=(cx-91,cy-15) if move=='Paper' else (cx+8,cy+25)
    cv2.line(img,(cx-48,cy+40),thumb_end,edge,30,cv2.LINE_AA)
    cv2.line(img,(cx-48,cy+40),thumb_end,skin,25,cv2.LINE_AA)
def stable(q):
    if len(q)<4: return None
    m,n=Counter(q).most_common(1)[0]
    return m if m in MOVES and n>=max(4,math.ceil(len(q)*.65)) and q[-1]==m else None

def main():
    model=Path(__file__).with_name('hand_landmarker.task')
    if not model.exists(): raise FileNotFoundError('Keep hand_landmarker.task beside game.py')
    opts=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.5,min_hand_presence_confidence=.5,min_tracking_confidence=.5)
    cam=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    if not cam.isOpened(): cam.release(); raise RuntimeError('Cannot open webcam')
    full=True; multi=False; level=0; scores=[0,0]; draws=rounds=streak=0; history=[]
    start=None; pending=None; last_tick=None; result_time=0; message='Press SPACE to play'; moves=['-','-']; particles=[]; muted=False
    votes=[deque(maxlen=8),deque(maxlen=8)]; origin=time.perf_counter(); last_ts=-1; prev=origin; fps=0
    try:
        cv2.namedWindow(NAME,cv2.WINDOW_NORMAL|cv2.WINDOW_FREERATIO)
        cv2.setWindowProperty(NAME,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)
        with mp.tasks.vision.HandLandmarker.create_from_options(opts) as detector:
            while True:
                ok,frame=cam.read()
                if not ok: print('Camera read failed'); break
                now=time.perf_counter(); dt=max(now-prev,.001); prev=now; fps=.9*fps+.1/dt
                frame=cv2.flip(frame,1); frame=cv2.resize(frame,(640,360))
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                ts=max(last_ts+1,int((now-origin)*1000)); last_ts=ts
                res=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ts)
                live=['No Hand','No Hand']; hands=[]
                for i,hand in enumerate(res.hand_landmarks):
                    world=res.hand_world_landmarks[i] if i<len(res.hand_world_landmarks) else hand
                    gesture=detect_gesture(world); pts=[(int(p.x*640),int(p.y*360)) for p in hand]
                    hands.append((hand[0].x,gesture,pts))
                if multi:
                    # Separate players by wrist position in mirrored camera.
                    for side in (0,1):
                        candidates=[h for h in hands if int(h[0]>=.5)==side]
                        if len(candidates)==1: live[side]=candidates[0][1]
                        elif candidates: live[side]='One hand only'
                elif len(hands)==1: live[0]=hands[0][1]
                elif hands: live[0]='One hand only'
                for x,g,pts in hands:
                    color=PURPLE if multi and x>=.5 else TEAL
                    for a,b in LINKS: cv2.line(frame,pts[a],pts[b],color,2,cv2.LINE_AA)
                    for p in pts: cv2.circle(frame,p,3,WHITE,-1,cv2.LINE_AA)
                    text(frame,g,max(5,min(p[0] for p in pts)),max(22,min(p[1] for p in pts)-8),.5,color)
                if multi: cv2.line(frame,(320,0),(320,360),WHITE,2)
                for i in range(2): votes[i].append(live[i])
                if start is not None:
                    elapsed=now-start; tick=max(1,3-int(elapsed))
                    if elapsed<3:
                        message=f'Get ready: {tick}'
                        if tick!=last_tick:
                            if not muted: sound('tick')
                            last_tick=tick
                    else:
                        a=stable(votes[0]); b=stable(votes[1]) if multi else pending
                        if a and b:
                            moves=[a,b]; rounds+=1; w=winner(a,b)
                            if not multi: history.append(a)
                            if w==0: draws+=1; streak=0; message='DRAW!'; effect='draw'
                            elif w==1: scores[0]+=1; streak+=1; message='PLAYER 1 WINS!' if multi else 'YOU WIN!'; effect='win'
                            else: scores[1]+=1; streak=0; message='PLAYER 2 WINS!' if multi else 'AI WINS!'; effect='win' if multi else 'lose'
                            if effect=='win': particles=[[random.uniform(0,W),random.uniform(-250,0),random.uniform(100,350),random.choice([TEAL,PURPLE,WHITE,(0,220,255)])] for _ in range(100)]
                            if not muted: sound(effect)
                            result_time=now
                        else: message='Unstable gesture - try again'; moves=['-','-']
                        start=None; pending=None
                canvas=np.full((H,W,3),BG,np.uint8)
                text(canvas,'GESTURE ARENA',30,43,1.15,TEAL)
                text(canvas,('MULTIPLAYER' if multi else 'SINGLE PLAYER / '+LEVELS[level].upper()),1250-cv2.getTextSize(('MULTIPLAYER' if multi else 'SINGLE PLAYER / '+LEVELS[level].upper()),FONT,.65,2)[0][0],40,.65,PURPLE)
                for x,label,value,color in [(25,'PLAYER 1',scores[0],TEAL),(450,'ROUND',rounds,WHITE),(875,'PLAYER 2' if multi else 'AI BOT',scores[1],PURPLE)]:
                    panel(canvas,x,65,380,78); text(canvas,label,x+190,91,.6,color,True); text(canvas,str(value),x+190,130,1.2,color,True)
                panel(canvas,25,158,700,400); panel(canvas,745,158,510,400)
                canvas[180:540,55:695]=frame
                text(canvas,f'FPS {int(fps)}',65,205,.55,TEAL)
                if multi:
                    text(canvas,'P1: '+live[0],70,530,.55,TEAL); text(canvas,'P2: '+live[1],380,530,.55,PURPLE)
                    text(canvas,'PLAYER 1 vs PLAYER 2',1000,205,.75,WHITE,True)
                    text(canvas,moves[0]+'  VS  '+moves[1],1000,360,1.0,PURPLE,True)
                    text(canvas,'Stay on your own side',1000,490,.65,MUTED,True)
                else:
                    text(canvas,'AI OPPONENT',1000,205,.75,PURPLE,True)
                    art=random.choice(MOVES) if start is not None and int(now*5)%2 else ('?' if start is not None else moves[1])
                    hand_art(canvas,art,1000,355,now if start is not None or now-result_time<1 else 0)
                    text(canvas,'Thinking...' if start is not None else moves[1].upper(),1000,530,.85,PURPLE,True)
                if start is not None:
                    cv2.circle(canvas,(375,360),50,BG,-1); text(canvas,str(max(1,3-int(now-start))),375,378,1.8,TEAL,True)
                panel(canvas,25,570,1230,95)
                text(canvas,message,640,605,1.0,TEAL if 'WIN' in message else WHITE,True)
                rate=100*scores[0]/rounds if rounds else 0
                text(canvas,f'P1: {moves[0]}   |   Opponent: {moves[1]}   |   Draws: {draws}   |   Win rate: {rate:.1f}%   |   Streak: {streak}',640,645,.62,MUTED,True)
                text(canvas,'SPACE / ENTER: Play   D: Difficulty   M: Mode   R: Reset   F: Fullscreen   V: Sound   ESC: Quit',640,700,.55,MUTED,True)
                if now-result_time<2.5:
                    for p in particles:
                        p[1]+=p[2]*min(dt,.1); cv2.rectangle(canvas,(int(p[0]),int(p[1])),(int(p[0])+6,int(p[1])+11),p[3],-1)
                else: particles=[]
                cv2.imshow(NAME,canvas); key=cv2.waitKeyEx(10)
                if key in (27,ord('q'),ord('Q')): break
                if key in (32,13,ord('s')) and start is None:
                    pending=None if multi else choose(history,LEVELS[level]); start=time.perf_counter(); last_tick=None; moves=['-','-']; particles=[]
                    for q in votes: q.clear()
                elif key==ord('f'):
                    full=not full; cv2.setWindowProperty(NAME,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
                    if not full: cv2.resizeWindow(NAME,1100,620)
                elif key==ord('v'): muted=not muted
                elif key==ord('d') and start is None and not multi: level=(level+1)%len(LEVELS)
                elif key in (ord('m'),ord('r')):
                    if key==ord('m'): multi=not multi
                    scores=[0,0]; draws=rounds=streak=0; history.clear(); start=pending=None; moves=['-','-']; particles=[]; message='Press SPACE to play'
                    for q in votes: q.clear()
    finally:
        cam.release(); cv2.destroyAllWindows()
if __name__=='__main__': main()
