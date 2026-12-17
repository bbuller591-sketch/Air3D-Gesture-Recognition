"""Aggregate complete dev-only runs, retaining both matching tolerances."""
import csv,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
def read(p):
    return json.loads(p.read_text())
def label(r):
    if r['kind']=='M0':
        return 'M0'+(' + 保持' if r['carry'] else '')+(' + 双门控' if r['gate']=='dual' else '')
    if r['kind']=='M1':
        return 'M1'+(' + 双门控' if r['gate']=='dual' else '')
    return 'M3' if r['gate']=='dual' else 'M2'
def table(cols, rows):
    line=lambda cells:'| '+' | '.join(map(str,cells))+' |'
    return '\n'.join([line(cols),line(['---']*len(cols))]+[line(r) for r in rows])
def pct(x):
    return f'{100*x:.2f}'
def ms(x):
    return f'{x:.0f}'
def scalar(x):
    return f'{x:.2f}'
sel=read(D/'selection.json')
audit=read(D/'mediapipe_complexity_audit.json')
causal=read(D/'causality_tests.json')
runs=[read(f) for f in sorted((D/'eval').glob('*/summary.json'))]
primary=sorted([r for r in runs if r['seed']==42],key=lambda r:(r['kind'],r['gate']=='dual',r['carry']))
win=[r for r in runs if all(r[k]==sel[k] for k in ('kind','gate','carry'))]
win.sort(key=lambda r:r['seed'])
assert len(primary)==8 and [r['seed'] for r in win]==[42,123,2026]
metrics=['precision','recall','micro_f1','macro14','macro9','fp_min','median_ms','p90_ms','la14','la9']
names=['P ↑','R ↑','Micro F1 ↑','Macro F1 14 ↑','Macro F1 9 ↑','FP/min ↓','P50 ms ↓','P90 ms ↓','LA 14 ↑','LA 9 ↑']
formats=[pct,pct,pct,pct,pct,scalar,ms,ms,pct,pct]
def vals(s):
    return [f(s[k]) for f,k in zip(formats,metrics)]
rows=[]
for r in primary+[v for v in win if v['seed']!=42]:
    for item in r['results']:
        s=item['summary'].copy()
        a=dict(model=label(r),architecture=r['kind'],seed=r['seed'],statistic='run',carry=int(r['carry']),gate=r['gate'],**s)
        for c,v in item['per_class'].items():
            for k in ('precision','recall','f1','tp','fp','fn'):
                a[f'class{c}_{k}']=v[k]
        for k,v in item['transitions'].items():
            a[k+'_gt']=v['gt']
            a[k+'_tp']=v['tp']
        rows.append(a)
for tol in (0,36):
    wrows=[r for r in rows if r['model']==label(win[0]) and r['tolerance']==tol]
    assert len(wrows)==3
    for stat in ('mean','sample_sd'):
        a=wrows[0].copy()
        for k in list(a)[list(a).index('tp'):]:
            a[k]=float(np.mean([w[k] for w in wrows]) if stat=='mean' else np.std([w[k] for w in wrows],ddof=1))
        a.update(seed='42/123/2026',statistic=stat)
        rows.append(a)
csvpath=D/'ablation_summary.csv'
with csvpath.with_suffix('.tmp').open('w',newline='') as fp:
    writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
csvpath.with_suffix('.tmp').replace(csvpath)

def line(r,j):
    s=r['results'][j]['summary']
    return [label(r),s['tolerance']]+vals(s)
s0=primary[0]['results'][0]['summary']
swin=win[0]['results'][0]['summary']
blocks=['# 15 FPS 连续手势识别 · Phase 1–3 验证报告',
        f"固定 train30/val7，120 段训练视频、28 段验证视频，{s0['gt']} 个验证手势、{s0['duration_min']:.2f} 分钟。三阶段使用 15 类输出，事件统计覆盖 14 类手势。人工冻结及官方盲测待定。",
        f"按 seed 42 严格 Micro Event F1 选出的组合为 **{label(win[0])}**，得分 {pct(swin['micro_f1'])}%，M0 为 {pct(s0['micro_f1'])}%。下表区分单次筛选结果与胜出组合的重复训练结果。",
        '## Phase 1 · 前端与基准']
files=sorted((D/'fresh_mp15_val').glob('*.npz'))
assert len(files)==28
counts=np.zeros(4,dtype=int)
for p in files:
    with np.load(p) as a, np.load(ROOT/'experiments/temporal_suite_2026_11_24/frame_cache_mphands'/p.name) as b:
        y=a['y'].reshape(-1)
        old=b['y'][::2].reshape(-1)
        assert np.array_equal(y,old[:len(y)]) and not old[len(y):].any()
        counts+=np.array([len(y),sum(y>0),sum((y>0)&(~np.any(a['X']!=0,axis=1))),len(old)-len(y)])
blocks+= [f"28/28 段均采用 MediaPipe Hands 0.10.21、complexity=0、单手、检测和跟踪阈值 0.5。复用 4 段并校验帧号、标签、维度，其余按原帧号 1、3、5… 提取。共 {counts[0]:,} 帧，正样本 {counts[1]:,} 帧，其中手部漏检 {counts[2]:,} 帧（{pct(counts[2]/counts[1])}%）。部分 AVI 短于标注，末尾共 {counts[3]} 个无 RGB 的 15 FPS 采样点均属背景。评测时长沿用原始标注，保留全部 GT 事件。",
          "复杂度审计取每名验证者按文件名排序的第一段视频、前 450 个采样点，逐帧配对。耗时为服务器 CPU 上色彩转换和 Hands.process 的墙钟时间，含各视频首帧，未计解码和网页渲染。",
          table(['complexity','配对帧','正样本','漏检','正样本漏检率 ↓','均值 ms ↓','P50 ms ↓','P95 ms ↓'],
                [[c,a['n_frames'],sum(v['positive'] for v in a['videos']),sum(v['missed'] for v in a['videos']),
                  pct(a['positive_miss_rate'])+'%',scalar(a['mean_ms']),scalar(a['p50_ms']),scalar(a['p95_ms'])] for c,a in audit.items()]),
          "所有消融固定 complexity=0，以复现原基准并控制对比条件。复杂度抽样结果供后续前端选型，浏览器性能尚待实测。",
          '## Phase 2–3 · 同一批视频的消融',
          "M0 使用原 tcn_15fps_s42_aux1 权重。M1 使用相同单阶段 TCN、退化增强与缺口保持。M2 另加条件精修头和 T-MSE。M3 是 M2 权重配双语义门控。同一模型的门控对照共用权重。表内 P、R、F1、LA 为百分数，延迟从 GT onset 计至正确触发，仅统计 TP。",
          table(['配置','tol 原始帧']+names,[line(r,j) for j in (0,1) for r in primary]),
          '## 误触发归因与切换',
          "FP 先按统一匹配剔除 TP，再按触发时刻归因为同类区间内重复、其他手势区间内错类或背景。切换统计按同一视频相邻非背景 GT，短间隔定义为中间最多 36 个原始背景帧。表内切换栏为命中数/GT 数；样本数小的分组宜按计数解读。",
          table(['配置','tol','TP','FP','FN','重复','错类','背景','持续→瞬时 ≤36','持续→左右挥动/缩放 ≤36','持续→瞬时 任意间隔'],
          [[label(r),z['summary']['tolerance']]+[z['summary'][k] for k in ('tp','fp','fn','dup_same_cls','wrong_cls','in_NOG')]+
           [f"{t['tp']}/{t['gt']}" for t in z['transitions'].values()] for j in (0,1) for r in primary for z in [r['results'][j]]]),
          '## 胜出组合的三种子稳定性',
          "以 seed 42 的严格 Micro F1 最高为选择规则，同分依次取较低 FP/min、较高核心 9 类 Macro F1。重复训练沿用同一门控。标准差为跨种子样本标准差（ddof=1），覆盖训练随机性；同一个 val7 也参与 checkpoint 与架构选择。",
          table(['seed','tol']+names,[[r['seed'],j*36]+vals(r['results'][j]['summary']) for j in (0,1) for r in win]+
                [['均值 ± SD',j*36]+[f(np.mean([r['results'][j]['summary'][k] for r in win]))+' ± '+f(np.std([r['results'][j]['summary'][k] for r in win],ddof=1)) for k,f in zip(metrics,formats)] for j in (0,1)])]
classes='P1F P2F C1F C2F TUP TDN TLT TRT OP2 2C1 2C2 ZIN ZOT GRB'.split()
for j in (0,1):
    blocks+= [f'## 各类事件 F1（%，tol={36*j}）',
             table(['类','核心9','GT']+[label(r) for r in primary]+['胜出组合三种子均值 ± SD'],
                   [[f'{c} {classes[c-1]}','是' if c in {1,2,5,6,7,8,9,12,13} else '',primary[0]['results'][j]['per_class'][str(c)]['gt']]
                    +[pct(r['results'][j]['per_class'][str(c)]['f1']) for r in primary]
                    +[pct(np.mean([r['results'][j]['per_class'][str(c)]['f1'] for r in win]))+' ± '+pct(np.std([r['results'][j]['per_class'][str(c)]['f1'] for r in win],ddof=1))]
                    for c in range(1,15)])]
blocks+=['## 方法、训练与核验',
         "短缺口保持使用最近有效坐标，缺 1/2 帧的 presence 为 0.5/0.25，缺失帧两种速度置零，超出 2 帧清零。原 fast gate 进入/退出为 0.60/0.40，确认/释放 3/3。双门控全局进入/退出为 0.65/0.35，确认 3 帧，持续态释放 9 帧，瞬时态释放 3 帧，冷却 12 原始帧，进入质量下限均为 0.5。持续态允许确认后的异类抢占。",
         "训练窗口 128、步长 64、batch 64，AdamW lr=0.001，weight decay=0.001，最多 16 epochs，patience=4。各模型按原 MPHands val7 的 15 类逐帧 Macro F1 选 checkpoint，所有事件评测在真实 MediaPipe val7 上进行。M1/M2 在线添加短缺口、std=0.012 抖动、全局平移 ±0.08、缩放 0.85–1.15、以 0.5 概率 0.85–1.15 倍变速并同步采样标签。",
         "第二阶段输入为 15 维分类概率、2 维边界概率及 1 维 presence。两阶段各用 4 个双卷积因果块、扩张率 1/2/4/8，逐时刻 LayerNorm，总感受野 121 帧。精修分类加权 CE 系数 1，初级分类 0.5，边界 BCE 0.15，相邻非 padding 帧 T-MSE 0.15，截断 4。",
         table(['训练','种子','参数','实际 epochs','最佳 epoch','官方 MPHands val 帧 Macro F1','额外正帧丢手'],
               [[a['kind'],a['seed'],a['params'],len(a['history']),max(a['history'],key=lambda h:h['macro_frame_f1'])['epoch'],pct(a['best'])+'%',
                 pct(sum(h['dropped_positive'] for h in a['history'])/sum(h['positive'] for h in a['history']))+'%' if 'positive' in a['history'][0] else '无'] for a in [read(f) for f in sorted((D/'runs').glob('*/summary.json'))]]),
         f"因果性测试使用已训练的 M2 seed 42，3 个输入、8 个截点，对所有前缀位置和三组输出逐元素比较，未来输入替换后的最大绝对误差为 {causal['max_error']:.3g}（要求 <1e-6）。缺口保持前缀一致性、持续态抗短缺口/释放、异类抢占、瞬时态重新武装测试通过。",
         "M0 在 tol=0/36 的 TP/FP/FN 和每个匹配事件均已与原 scripts/evaluate_command_events.py 独立复核。Levenshtein Accuracy 按视频计算 1−编辑距离/该视频 GT 长度，再对 28 段视频等权平均；CSV 另列按事件数加权的 pooled 版本；核心 9 类先从两端过滤其他类别。该指标独立于容差。协议背景见 [IPN Hand benchmark](https://gibranbenitez.github.io/2021_ICPR_IpnHand.pdf#page=7)。",
         "ablation_summary.csv 含全部 run、三种子均值/样本 SD、各类 P/R/F1 与 TP/FP/FN；eval/ 下保留逐视频触发、匹配、FP 和切换计数。公开验证结果仅用于开发选型。当前停在 Phase 3，官方 13 人盲测须人工冻结后另行启动。"]
# Paired transition audit with an exact subject-level sign-flip test.
from itertools import product
from collections import defaultdict
import csv as csv_module
import zipfile
target={}
with zipfile.ZipFile(ROOT/'data/raw/IPN_HandS_annotations.zip') as archive:
    index={n.lower():n for n in archive.namelist()}
    for path in files:
        v=path.stem
        name=next(n for low,n in index.items() if low.endswith(f'temporal_annotations/{v}.txt'.lower()))
        seg=[]
        for row in csv_module.reader(archive.read(name).decode('utf-8-sig').splitlines()):
            try:
                c,b,e=map(int,row[:3])
            except ValueError:
                continue
            if c:
                seg.append((b,e,c))
        seg.sort()
        target[v]={(c,b,e) for (pb,pe,pc),(b,e,c) in zip(seg,seg[1:]) if pc in (1,2) and c>=3 and b-pe-1<=36}
base=next(r for r in primary if r['kind']=='M0' and not r['carry'] and r['gate']=='original')
def hits(r,v):
    return {(c,b,e) for _,c,b,e in r['results'][0]['details'][v]['matches']} & target[v]
comparisons=[]
for r in primary:
    if r is base:
        continue
    gain=loss=0
    subject_diff=defaultdict(int)
    for v in target:
        a,b=hits(base,v),hits(r,v)
        gain+=len(b-a)
        loss+=len(a-b)
        subject_diff[v.split('_#')[0]]+=len(b)-len(a)
    diffs=np.array(list(subject_diff.values()))
    dist=[abs(np.dot(signs,diffs)) for signs in product((-1,1),repeat=len(diffs))]
    pval=np.mean(np.array(dist)>=abs(sum(diffs)))
    denom=sum(map(len,target.values()))
    comparisons.append([label(r),denom,gain,loss,scalar(100*(gain-loss)/max(denom,1)),f'{pval:.3f}'])
blocks+=['## 持续态切向瞬时态的配对核验',
         '对同一批短间隔转移逐事件比较严格召回。新增/丢失按同一条 GT 配对，差值以百分点计。双侧 p 按验证者整体翻转命中差异的符号，枚举全部 128 种赋值。分组较小，此诊断未设非劣效界值。',
         table(['相对 M0','GT','新增命中','丢失命中','召回差 pp','双侧 p'],comparisons)]
report=D/'PHASE1_3_REPORT.md'
report.with_suffix('.tmp').write_text('\n\n'.join(blocks)+'\n')
report.with_suffix('.tmp').replace(report)
print('REPORT OK',len(rows),'CSV rows',label(win[0]))
