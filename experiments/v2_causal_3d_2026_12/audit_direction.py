import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
rows=[]
for c in [7,8]:
    shifts=[]
    for v in VAL:
        x,y,_=read_video(v,True)
        starts=np.flatnonzero((y==c)&np.r_[True,y[:-1]!=c])
        for start in starts:
            end=start
            while end+1<len(y) and y[end+1]==c:end+=1
            a=x[start:end+1];a=a[np.any(a!=0,axis=1)]
            if len(a)>1:shifts.append(float(np.median(a[-min(3,len(a)): ,0])-np.median(a[:min(3,len(a)),0])))
    rows.append(dict(class_id=c,events=len(shifts),median_wrist_dx=float(np.median(shifts)),positive=int(np.sum(np.array(shifts)>0))))
dump(D/'export/direction_audit.json',dict(rows=rows,policy='Raw unmirrored RGB is always fed to model; CSS mirror affects preview and pointer only. Class mapping preserved from labels.'))
print(rows)
