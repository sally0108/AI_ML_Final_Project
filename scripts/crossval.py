"""5-fold video validation. Evaluate epoch 30 without selecting on the held-out fold."""
import tempfile
import csv
import json
from pathlib import Path
import numpy as np
import torch
import p3_train_mlp as t

torch.set_num_threads(1)
result = t.MODEL_DIR/'crossval.json'
root=t.DATA_DIR
from p2_create_dataset import build_dataset
rows = build_dataset()
files=[r['file'] for part in ('train','val') for r in rows if r['split']==part]
assert len(set(files))==30
out={}
with tempfile.TemporaryDirectory() as tmp:
    t.DATA_DIR=t.MODEL_DIR=Path(tmp)
    for exp,kind in [('A','mlp'),('B','mlp'),('C','gru')]:
        src=root/'baseline' if exp=='A' else root
        x,y=[np.concatenate([np.load(src/f'{key}_{part}.npy') for part in ('train','val')]) for key in ('X','y')]
        x,y=x.reshape(30,9,30,99),y.reshape(30,9)
        assert all((y[i]==int(next(r['label'] for r in rows if r['file']==f))).all() for i,f in enumerate(files))
        rng=np.random.default_rng(42)
        folds=np.concatenate([rng.permutation(np.flatnonzero(y[:,0]==k)).reshape(5,2) for k in range(3)],axis=1)
        assert len(np.unique(folds))==30
        cm=np.zeros((3,3),int)
        errors=[]
        counts=[]
        for val in folds:
            tr=np.setdiff1d(np.arange(30),val)
            for part,idx in [('train',tr),('val',val)]:
                np.save(t.DATA_DIR/f'X_{part}.npy',x[idx].reshape(-1,30,99))
                np.save(t.DATA_DIR/f'y_{part}.npy',y[idx].reshape(-1))
            model=t.train(kind).eval()
            with torch.no_grad():
                probs=model(torch.from_numpy(x[val].reshape(-1,30,99))).softmax(1).reshape(6,9,3)
            pred=probs.mean(1).argmax(1).numpy()
            actual=y[val,0]
            counts.append(int(sum(pred==actual)))
            np.add.at(cm,(actual,pred),1)
            for i in np.flatnonzero(pred!=actual):
                errors.append([files[val[i]],int(actual[i]),int(pred[i])])
        out[exp]=dict(folds=counts,correct=sum(counts),confusion=cm.tolist(),errors=errors)
        print('CV',exp,out[exp],flush=True)
result.write_text(json.dumps(out,indent=2))
