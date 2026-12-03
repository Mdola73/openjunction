"""Render the OpenJunction prototype demo video.

Usage: python demo_video.py path/to/video.mp4 --out results/rwandex_demo.mp4
Requires ffmpeg on PATH. The phone screen is a mock of the officer app: no real message is sent.
"""
import cv2, numpy as np, subprocess, collections
from PIL import Image, ImageDraw, ImageFont
import argparse, os
from detect import detect, level as _lvl
ap=argparse.ArgumentParser(description="Render the OpenJunction prototype demo: footage + detections + congestion panel + officer phone alert.")
ap.add_argument("video"); ap.add_argument("--out",default="results/rwandex_demo.mp4"); ap.add_argument("--model",default="models/yolox_s.onnx")
ap.add_argument("--switch",type=float,default=19.0,help="second at which the camera turns from the crossing road to the waiting approach")
ap.add_argument("--junction",default="Rwandex junction, Kigali")
A=ap.parse_args(); SRC=A.video
def font(w,s):
    for p in [f"/usr/share/fonts/opentype/inter/Inter-{w}.otf",f"fonts/Inter-{w}.otf","C:/Windows/Fonts/segoeui.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default()
NAVY=(20,33,61); PAPER=(244,241,234); AMBER=(242,165,65); TEAL=(42,157,143); RED=(200,56,78); GREEN=(62,155,92); MUTED=(170,180,200); CARD=(30,45,80)
LV={'LIGHT':GREEN,'MEDIUM':AMBER,'HEAVY':RED}
cap=cv2.VideoCapture(SRC); fps=cap.get(5); n=int(cap.get(7))
W,H=1920,1080; VW,VH=540,960; VX,VY=70,60
ff=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',A.out],stdin=subprocess.PIPE)
dets=[]; hist=collections.deque(maxlen=int(fps)); maxA=0; maxB=0; heavy_since=None; alert_t=None
level=_lvl
def render(frame,t,boxes,cnt,lv,approach):
    global maxA,maxB
    img=Image.new('RGB',(W,H),NAVY); d=ImageDraw.Draw(img)
    v=cv2.resize(frame,(VW,VH)); sx=VW/(frame.shape[1]*2); sy=VH/(frame.shape[0]*2)
    for (x,y,w,h),c,s in boxes:
        cv2.rectangle(v,(int(x*sx),int(y*sy)),(int((x+w)*sx),int((y+h)*sy)),(65,165,242),2)
        cv2.putText(v,c,(int(x*sx),int(y*sy)-5),0,0.5,(65,165,242),1,cv2.LINE_AA)
    img.paste(Image.fromarray(cv2.cvtColor(v,cv2.COLOR_BGR2RGB)),(VX,VY))
    d.rounded_rectangle((VX+14,VY+14,VX+250,VY+54),10,fill=(0,0,0))
    d.text((VX+26,VY+22),f"Vehicles in view: {cnt}",font=font('SemiBold',22),fill=PAPER)
    X=680
    d.text((X,70),"OPENJUNCTION · WORKING PROTOTYPE",font=font('Bold',22),fill=AMBER)
    d.text((X,104),A.junction,font=font('Bold',46),fill=PAPER)
    d.text((X,164),"Team footage · AI detection runs frame by frame",font=font('Regular',24),fill=MUTED)
    d.rounded_rectangle((X,220,X+560,360),18,fill=CARD)
    d.text((X+28,240),"Congestion now",font=font('Medium',24),fill=MUTED)
    d.rounded_rectangle((X+28,282,X+260,340),12,fill=LV[lv]); d.text((X+52,290),lv,font=font('Bold',36),fill=(255,255,255))
    d.text((X+290,295),f"{t:4.1f}s",font=font('Regular',30),fill=MUTED)
    if approach=='A': maxA=max(maxA,cnt)
    else: maxB=max(maxB,cnt)
    y=400
    for name,sig,val,act in [("Crossing road","green light",maxA,approach=='A'),("Waiting approach","red light",maxB,approach=='B')]:
        d.rounded_rectangle((X,y,X+560,y+130),18,fill=CARD,outline=AMBER if act else None,width=3)
        d.text((X+28,y+18),name,font=font('SemiBold',28),fill=PAPER)
        d.ellipse((X+28,y+66,X+48,y+86),fill=GREEN if sig.startswith('green') else RED)
        d.text((X+58,y+62),sig,font=font('Regular',24),fill=MUTED)
        d.text((X+300,y+50),f"peak {val} vehicles",font=font('SemiBold',28),fill=LV[level(val)])
        y+=150
    d.text((X,y+10),"Prototype: off-the-shelf YOLOX detector + simple thresholds.",font=font('Regular',21),fill=MUTED)
    d.text((X,y+38),"Not yet trained on Kigali data.",font=font('Regular',21),fill=MUTED)
    # phone
    PX,PY=1350,90; d.rounded_rectangle((PX,PY,PX+430,PY+900),56,fill=(8,12,24)); d.rounded_rectangle((PX+18,PY+18,PX+412,PY+882),42,fill=(232,228,218))
    d.text((PX+60,PY+50),"18:42",font=font('SemiBold',26),fill=NAVY)
    d.text((PX+60,PY+110),"Officer app",font=font('Bold',34),fill=NAVY)
    d.text((PX+60,PY+156),"Gikondo–Rwandex sector",font=font('Regular',22),fill=(90,100,120))
    if alert_t is None:
        d.rounded_rectangle((PX+44,PY+220,PX+386,PY+320),20,fill=(255,255,255)); d.text((PX+70,PY+250),"All junctions normal",font=font('Medium',24),fill=(90,100,120))
    else:
        k=min(1,(t-alert_t)/0.5); oy=int(30*(1-k))
        d.rounded_rectangle((PX+44,PY+220+oy,PX+386,PY+560+oy),22,fill=(255,255,255),outline=RED,width=4)
        d.text((PX+70,PY+245+oy),"⚠ OpenJunction alert",font=font('Bold',24),fill=RED)
        for i,l in enumerate(["Rwandex junction: HEAVY",f"{maxB} vehicles queued at red,","green road nearly empty.","","You're the nearest free officer."]):
            d.text((PX+70,PY+292+i*36+oy),l,font=font('SemiBold' if i==0 else 'Regular',20),fill=NAVY)
        d.rounded_rectangle((PX+70,PY+490+oy,PX+210,PY+540+oy),14,fill=TEAL); d.text((PX+92,PY+500+oy),"Handled",font=font('SemiBold',22),fill=(255,255,255))
        d.rounded_rectangle((PX+218,PY+490+oy,PX+372,PY+540+oy),14,fill=(220,220,220)); d.text((PX+232,PY+502+oy),"False alarm",font=font('SemiBold',20),fill=NAVY)
    return np.asarray(img)
i=0; boxes=[]; last=None
while True:
    ok,f=cap.read()
    if not ok: break
    t=i/fps
    if i%3==0:
        boxes=detect(f,A.model)
    hist.append(len(boxes)); cnt=int(round(np.median(hist))); lv=level(cnt)
    ap_='A' if t<A.switch else 'B'
    if lv=='HEAVY' and ap_=='B':
        heavy_since=heavy_since if heavy_since is not None else t
        if alert_t is None and t-heavy_since>=1.0: alert_t=t
    else: heavy_since=None
    last=render(f,t,boxes,cnt,lv,ap_); ff.stdin.write(last.tobytes()); i+=1
for _ in range(int(fps*5)): ff.stdin.write(last.tobytes())
ff.stdin.close(); ff.wait(); print('alert at',alert_t,'maxA',maxA,'maxB',maxB,'frames',i)
