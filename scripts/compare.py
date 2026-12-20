"""Recreate the three runs and audit held-out videos without touching the test set."""
import json
from pathlib import Path
import numpy as np
import torch
import p2_create_dataset as ds
import p3_train_mlp as train

root = ds.ROOT
model_dir = train.MODEL_DIR
torch.set_num_threads(2)
entries = ds.build_dataset()
rawdir = ds.OUTPUT_DIR/'baseline'

results={}
for run,kind,data in [('A','mlp',rawdir),('B','mlp',ds.OUTPUT_DIR),('C','gru',ds.OUTPUT_DIR)]:
    train.DATA_DIR=data
    train.MODEL_DIR=model_dir/'baseline' if run=='A' else model_dir
    train.MODEL_DIR.mkdir(exist_ok=True)
    train.train(kind)
    model=train.MODELS[kind](num_classes=3)
    model.load_state_dict(torch.load(train.MODEL_DIR/f'best_{kind}.pth',weights_only=True,map_location='cpu'))
    model.eval()
    hist=json.loads((train.MODEL_DIR/f'{kind}_history.json').read_text())
    best=max(hist,key=lambda row:row['val_acc'])
    x=torch.from_numpy(np.load(data/'X_val.npy'))
    y=np.load(data/'y_val.npy')
    with torch.no_grad():
        scores=model(x).softmax(1).numpy()
    pred=scores.argmax(1)
    cm=np.zeros((3,3),dtype=int)
    np.add.at(cm,(y,pred),1)
    assert len(hist)==30 and cm.trace()==best['val_correct'] and len(y)==54
    files=[Path(r['file']).stem for r in entries if r['split']=='val']
    video_scores=scores.reshape(6,9,3).mean(1)
    videos=[dict(file=f,actual=int(y[i*9]),pred=int(a.argmax()),confidence=float(a.max()),
                 errors=np.where(pred[i*9:i*9+9]!=y[i*9])[0].tolist()) for i,(f,a) in enumerate(zip(files,video_scores))]
    results[run]=dict(model=kind,epoch=best['epoch'],windows=best['val_correct'],total=len(y),
        confusion=cm.tolist(),video_correct=sum(v['actual']==v['pred'] for v in videos),videos=videos)
    print('RESULT',run,results[run]['windows'],cm.tolist(),results[run]['video_correct'],flush=True)
(model_dir/'validation.json').write_text(json.dumps(results,indent=2))
