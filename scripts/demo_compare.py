"""Local test demo. One source frame per output frame, half-speed playback."""
import cv2, json, imageio_ffmpeg as ff
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'data/output'
out.mkdir(exist_ok=True,parents=True)
def load(k):
    return json.loads((root/'checkpoints'/f'{k}_test.json').read_text(encoding='utf-8'))['predictions']
names={'lunge':'런지','pushup':'팔굽혀펴기','squat':'스쿼트'}
white='#f2f6ff'
mint='#56e3bd'
red='#ff886f'
muted='#a9b8d2'
def text(x,y,s,size,color=white):
    font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',size)
    d.text((x,y),s,fill=color,font=font,anchor='lm')
def bar(x,y,w,value,c):
    d.rectangle((x,y,x+w,y+7),fill='#283b55')
    d.rectangle((x,y,x+int(w*value),y+7),fill=c)
writer=ff.write_frames(str(out/'home_demo.mp4'),(1280,720),fps=12,codec='libx264',quality=8,output_params=['-preset','veryfast','-movflags','+faststart'])
writer.send(None)
total=0
try:
    for i,(g,m) in enumerate(zip(load('gru'),load('mlp')),1):
        assert g['file']==m['file']
        actual=g['actual']
        cap=cv2.VideoCapture(str(root/'data/test_videos'/actual/(Path(g['file']).stem+'.mp4')))
        n=int(cap.get(7))
        assert n>0 and abs(cap.get(5)-24)<.1
        card=Image.new('RGB',(1280,720),'#101d32')
        d=ImageDraw.Draw(card)
        text(38,36,'HOME TRAINING     /     동작 분류',23,mint)
        text(820,36,'0.5× 재생       영상 단위 예측',19,muted)
        text(1126,36,f'{i:02}   /   12',22)
        d.rectangle((32,73,785,665),fill='#081222')
        text(820,106,'실제 동작',19,muted)
        text(820,154,names[actual],38)
        d.line((820,200,1235,200),fill='#34455e',width=2)
        for k,(key,p,y) in enumerate([('GRU',g,240),('MLP',m,546)]):
            c=mint if p['prediction']==actual else red
            text(820,y,key+'  예측',21,muted)
            text(1168,y,'정답' if c==mint else '오답',21,c)
            text(820,y+54,names[p['prediction']],32,c)
            text(1112,y+54,f"{max(p['probabilities']):.1%}",29,c)
            if not k:
                for j,(label,v) in enumerate(zip(names,p['probabilities'])):
                    yy=362+j*47
                    text(820,yy,names[label],18,muted)
                    bar(930,yy-3,209,v,c if label==p['prediction'] else '#7a8fae')
                    text(1154,yy,f'{v:.1%}',17)
                d.line((820,507,1235,507),fill='#34455e',width=2)
        text(820,651,f"30프레임 구간 {g['windows']}개의 평균 예측 확률",17,muted)
        layout=np.array(card)
        for j in range(n):
            ok,b=cap.read()
            assert ok
            if actual!='pushup' and b.shape[1]>b.shape[0]:
                b=cv2.rotate(b,cv2.ROTATE_90_CLOCKWISE)
            h,w=b.shape[:2]
            scale=min(754/w,593/h)
            w,h=round(w*scale),round(h*scale)
            x,y=32+(754-w)//2,73+(593-h)//2
            img=layout.copy()
            img[y:y+h,x:x+w]=cv2.cvtColor(cv2.resize(b,(w,h)),cv2.COLOR_BGR2RGB)
            img[690:695,32:1240]=[40,59,85]
            img[690:695,32:32+round(1208*(i-1+(j+1)/n)/12)]=[86,227,189]
            writer.send(img)
            if j==n//2:
                Image.fromarray(img).save(out/f'clip_{i:02}.jpg',quality=94)
            total+=1
        cap.release()
finally:
    writer.close()
cap=cv2.VideoCapture(str(out/'home_demo.mp4'))
assert sum(1 for _ in iter(cap.grab,False))==total and 60<=total/cap.get(5)<=180
print(total,total/cap.get(5))
cap.release()
