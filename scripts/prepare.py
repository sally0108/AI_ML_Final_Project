"""Sample a fixed 5-second, 30 fps clip from each local source."""
import cv2
import sys
from concurrent.futures import ThreadPoolExecutor
from p1_create_raw_keypoints import DATA, extract_3d_keypoints

START = {1:1,2:1,3:2,4:1,5:7.75,6:3.75,7:3.8,8:1,28:2,30:2,
         10:1,11:0.5,12:3,13:2,15:1,16:1,17:1,18:1,31:0.5,32:0,
         19:1,21:3.6,22:30,23:3,24:1,25:1,26:1,27:1,34:3,35:1}

def process(n):
    p, = (DATA/'sources').glob(f'*/{n:02}_*.mp4')
    dest = DATA/'raw_videos'/p.parent.name/p.name
    out = DATA/'raw_keypoints'/p.parent.name
    dest.parent.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    if (out/(p.stem+'.npz')).exists() and dest.exists():
        return
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(5)
    writer = cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),30,(int(cap.get(3)),int(cap.get(4))))
    start = round(START[n]*fps)
    cap.set(1,start)
    last = -1
    try:
        for i in range(150):
            while last < round(i*fps/30):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(p.name)
                last += 1
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    extract_3d_keypoints(dest,out,p.stem)

if __name__ == '__main__':
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(process,n) for n in START]
        for fut in futures:
            try:
                fut.result()
            except Exception as e:
                print('ERROR',str(e),flush=True)
    if any(f.exception() for f in futures):
        sys.exit(1)

