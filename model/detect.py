"""颜色阈值基线，支持批量评估或单张实拍图。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
root=Path(__file__).resolve().parent
def segment(rgb,t=135):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    return (r>t)&(g>125)&(r>=g)&(g-b>45)
def read(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))
def run(path,t,out):
    out.mkdir(exist_ok=True,parents=True)
    mask=segment(read(path),t)
    Image.fromarray(mask.astype('uint8')*255).save(out/(path.stem+'_mask.png'))
    return mask
def evaluate(split,t):
    d=root/'data'/split
    rows=[]
    for path in sorted((d/'images').glob('*.png')):
        pred=run(path,t,root/'results'/split/str(t))
        truth=np.asarray(Image.open(d/'masks'/path.name))>0
        rows.append([path.name,(pred&truth).sum(),(pred&~truth).sum(),(~pred&truth).sum(),pred.mean()])
    df=pd.DataFrame(rows,columns=['name','TP','FP','FN','fraction'])
    df.to_csv(root/'results'/split/str(t)/'scores.csv',index=False)
    a,b,c=df[['TP','FP','FN']].sum()
    return [split,t,a/max(a+b,1),a/max(a+c,1),a/max(a+b+c,1)]
if __name__=='__main__':
    if len(sys.argv)>1:
        p=Path(sys.argv[1])
        t=int(sys.argv[2]) if len(sys.argv)>2 else 135
        out=root/'results'/'custom'
        mask=run(p,t,out)
        df=pd.DataFrame({'zone':['left','middle','right'],'fraction':[z.mean() if z.size else np.nan for z in np.array_split(mask,3,axis=1)]})
        df.to_csv(out/(p.stem+'_zones.csv'),index=False)
        print(df,out)
    else:
        scores=[evaluate('val',t) for t in [135,150,165,180,210]]
        best=max(scores,key=lambda s:s[-1])[1]
        scores.append(evaluate('test',best))
        df=pd.DataFrame(scores,columns=['split','threshold','precision','recall','IoU'])
        print(df)
        df.to_csv(root/'results/summary.csv',index=False)
