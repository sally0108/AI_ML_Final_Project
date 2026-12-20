"""Check the saved splits, points, weights and predictions without retraining."""
import csv
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import p3_train_mlp as t
from p2_create_dataset import create_sequences

torch.set_num_threads(1)
from p2_create_dataset import build_dataset
rows = build_dataset()
assert len(rows)==len(set(r['url'] for r in rows))==30
assert len({r['channel'] for r in rows})==30
assert json.loads((t.DATA_DIR/'labels.json').read_text())==t.LABELS
report=json.loads((t.MODEL_DIR/'validation.json').read_text())
for part,count in [('train',24),('val',6)]:
    group=[r for r in rows if r['split']==part]
    assert len(group)==count
    for k in t.LABELS.values():
        assert sum(int(r['label'])==k for r in group)==count//3
    x,y=[],[]
    for r in group:
        name=list(t.LABELS)[int(r['label'])]
        p=t.ROOT/'data/raw_keypoints'/name/r['file']
        with np.load(p) as z:
            a=z['data'].reshape(150,33,6)
            assert np.isfinite(a).all()
            assert (a[:,:,0]==np.arange(150)[:,None]).all() and (a[:,:,1]==np.arange(33)).all()
            assert (a[:,:,2:5][~z['repaired']]==z['raw'][:,:,:3][~z['repaired']]).all()
            x.extend(create_sequences(a[:,:,2:5]))
            y.extend([int(r['label'])]*9)
        if '--videos' in sys.argv:
            cap=cv2.VideoCapture(str(t.ROOT/'data/raw_videos'/name/(p.stem+'.mp4')))
            assert cap.get(5)==30
            assert sum(1 for _ in iter(cap.grab,False))==150
            cap.release()
    assert np.array_equal(np.array(x,np.float32),np.load(t.DATA_DIR/f'X_{part}.npy'))
    assert np.array_equal(y,np.load(t.DATA_DIR/f'y_{part}.npy'))
    print(part,len(group),len(y))
for exp,kind in [('A','mlp'),('B','mlp'),('C','gru')]:
    sub='baseline' if exp=='A' else ''
    model=t.MODELS[kind](num_classes=3)
    model.load_state_dict(torch.load(t.MODEL_DIR/sub/f'best_{kind}.pth',map_location='cpu',weights_only=True))
    with torch.no_grad():
        probs=model.eval()(torch.from_numpy(np.load(t.DATA_DIR/sub/'X_val.npy'))).softmax(1)
    assert torch.isfinite(probs).all()
    assert int((probs.argmax(1).numpy()==y).sum())==report[exp]['windows']
    assert int((probs.reshape(6,9,3).mean(1).argmax(1).numpy()==y[::9]).sum())==report[exp]['video_correct']
print('PASS: data, splits, checkpoints and validation predictions')
