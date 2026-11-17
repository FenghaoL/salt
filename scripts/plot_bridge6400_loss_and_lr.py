"""Aligned loss/LR panels from recorded optimizer updates."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
root=Path('/home/bcsu/cs595final/salt');runs=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs')
names=['bridge6400_vq_minivla_15k','bridge6400_lr5_cosine_15k_screen3k']
rows=[]
for name in names:
 a=[json.loads(l) for l in (runs/name/'metrics.jsonl').read_text().splitlines() if l.strip()]
 assert [r['step'] for r in a]==list(range(1,15001));rows.append(a)
x=np.arange(1,15001);colors=['#2465a6','#d15b28'];labels=['Constant 2e-5','Warmup 300; peak 1e-4; cosine to 2e-6']
fig,(top,bottom)=plt.subplots(2,1,figsize=(11,8),sharex=True,gridspec_kw={'height_ratios':[2,1]})
for a,c,label in zip(rows,colors,labels):
 loss=np.array([r['loss'] for r in a]);smooth=np.convolve(loss,np.ones(100)/100,mode='valid')
 top.plot(x,loss,color=c,alpha=.10,lw=.45)
 top.plot(x[99:],smooth,color=c,lw=1.8,label=label)
 bottom.plot(x,[r['lr'] for r in a],color=c,lw=1.8)
 top.scatter([15000],[smooth[-1]],color=c,s=20)
 top.annotate(f'{smooth[-1]:.3f}',(15000,smooth[-1]),xytext=(-7,12 if c==colors[1] else -18),textcoords='offset points',ha='right',color=c,fontweight='bold')
top.set_title('Bridge6400: training loss and learning-rate comparison',loc='left',fontweight='bold')
top.set_ylabel('Training token cross-entropy');top.set_ylim(0,5.5);top.legend(frameon=False,loc='upper right')
bottom.set_ylabel('Learning rate');bottom.set_xlabel('Optimizer update (step)');bottom.set_ylim(0,1.1e-4)
bottom.yaxis.set_major_formatter(FuncFormatter(lambda v,_:'0' if v==0 else f'{v:.0e}'))
for ax in [top,bottom]:
 ax.set_xlim(0,15300);ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
 ax.axvspan(9930,13945,color='#3a9b73',alpha=.08)
fig.text(.08,.015,'Solid loss curves: 100-step trailing mean; faint curves: individual updates. Shading: candidate has lower smoothed training loss.\nSame batch 128 and identical sample order. Training loss is not validation loss or rollout success.',fontsize=9,color='#555555')
fig.tight_layout(rect=(0,.06,1,1));out=root/'outputs/bridge6400-loss-and-learning-rate'
for ext in ['png','pdf']:fig.savefig(str(out)+'.'+ext,dpi=180)
print(str(out)+'.png')
