"""Build nine gesture examples solely from the existing validation whitelist."""
from pathlib import Path
import csv,zipfile,json,subprocess,sys
import numpy as np
import cv2
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(D/'demo_vendor'))
import imageio_ffmpeg
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
web=ROOT/'outputs/ipn_hands_viewer/air3d_live'
out=web/'examples'
out.mkdir(exist_ok=True)
whitelist=sorted(p.stem for p in (D/'fresh_mp15_val').glob('*.npz'))
assert len(whitelist)==28
names={1:('P1F','单指指向','保持食指伸出，移动探针'),2:('P2F','双指指向','保持双指伸出，移动手来旋转模型'),5:('TUP','向上甩动','切换材质'),6:('TDN','向下甩动','反向切换材质'),7:('TLT','向左甩动','切换上一个模型'),8:('TRT','向右甩动','切换下一个模型'),9:('OP2','连续张开两次','重置视角'),12:('ZIN','放大手势','拉近模型'),13:('ZOT','缩小手势','推远模型')}
candidates={k:[] for k in names}
with zipfile.ZipFile(ROOT/'data/raw/IPN_HandS_annotations.zip') as z:
    members=z.namelist()
    for video in whitelist:
        member=next(n for n in members if n.lower().endswith('temporal_annotations/'+video.lower()+'.txt'))
        with np.load(D/'fresh_mp15_val'/(video+'.npz')) as a:
            frames=a['end_frames'];raw=a['X']
        for row in csv.reader(z.read(member).decode('utf-8-sig').splitlines()):
            try:c,start,end=map(int,row[:3])
            except ValueError:continue
            if c not in names:continue
            mask=(frames>=start)&(frames<=end)
            hand=np.any(raw[mask]!=0,axis=1)
            if len(hand)<3:continue
            duration=(end-start+1)/30
            if duration<.4 or duration>10:continue
            visible=float(hand.mean())
            candidates[c].append(dict(video=video,start=start,end=end,duration=duration,visible=visible))
manifest=[]
sheet=Image.new('RGB',(720,9*200),'white')
draw=ImageDraw.Draw(sheet)
for rownum,(c,(code,title,action)) in enumerate(names.items()):
    pool=candidates[c]
    median=np.median([r['duration'] for r in pool])
    chosen=max(pool,key=lambda r:(round(r['visible'],2),-abs(r['duration']-median)))
    video=chosen['video']
    assert video in whitelist
    source=ROOT/'data/raw/official_rgb_2026/videos'/(video+'.avi')
    start=max(0,(chosen['start']-1)/30-.2)
    duration=chosen['duration']+.4
    dest=out/(code+'.mp4')
    subprocess.run([ffmpeg,'-nostdin','-y','-loglevel','error','-ss',str(start),'-i',str(source),'-t',str(duration),'-an','-vf','scale=480:-2','-r','30','-c:v','libx264','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
    cap=cv2.VideoCapture(str(dest))
    assert cap.isOpened()
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert count>=int(chosen['duration']*30)-2
    for col,fraction in enumerate([.15,.5,.85]):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(count*fraction))
        ok,bgr=cap.read()
        assert ok
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        if col==1:im.save(out/(code+'.jpg'),quality=88)
        im=im.resize((240,180))
        sheet.paste(im,(col*240,rownum*200+20))
    cap.release()
    draw.text((5,rownum*200+3),code+'  '+video+'  GT '+str(chosen['start'])+'-'+str(chosen['end']),fill='black')
    manifest.append(dict(class_id=c,code=code,title=title,action=action,**chosen,context_s=.2,file='examples/'+code+'.mp4',poster='examples/'+code+'.jpg',split='val7'))
    print('EXAMPLE',code,chosen,flush=True)
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
sheet.save(D/'export/examples_contact_sheet.jpg',quality=90)
cards=[]
for r in manifest:
    cards.append('<article class="gesture-example"><h3>'+r['code']+' · '+r['title']+'</h3><video class="example-video" controls loop muted playsinline preload="none" poster="'+r['poster']+'" src="'+r['file']+'"></video><p>'+r['action']+'</p><small>GT 标注 · '+str(round(r['duration'],2))+' 秒</small></article>')
section='<section id="gestureExamples" class="panel"><h2>跟着视频学手势</h2><p class="sub">点击播放，可循环观看。示例保持原始画面方向，来源为验证集人工标注片段。左右甩动请对照示例模仿。</p><div class="example-grid">'+''.join(cards)+'</div></section>'
page=web/'index.html'
s=page.read_text()
assert 'id="gestureExamples"' not in s
s=s.replace('</main>',section+'</main>',1)
s=s.replace('</style>',""".example-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}#gestureExamples{grid-column:1/-1}.gesture-example{border:1px solid #d3dfe2;border-radius:8px;padding:12px}.gesture-example h3{font-size:15px;margin:0 0 10px}.gesture-example p{margin:10px 0 4px}.example-video{position:static;display:block;width:100%;height:auto;aspect-ratio:4/3;border-radius:6px;background:#102431;object-fit:contain} .gesture-example small{color:#607580}@media(max-width:700px){.example-grid{grid-template-columns:1fr 1fr}}@media(max-width:440px){.example-grid{grid-template-columns:1fr}}</style>""",1)
page.write_text(s)
print('EXAMPLES READY',len(manifest))
