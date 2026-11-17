"""Compare aligned training metrics and export reproducible plots/data."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/bcsu/cs595final/salt')
RUNS=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs')
names=['bridge6400_vq_minivla_15k','bridge6400_lr5_cosine_15k_screen3k']
rows=[];sources=[]
for name in names:
 p=RUNS/name/'metrics.jsonl';data=p.read_bytes();a=[json.loads(l) for l in data.splitlines() if l.strip()]
 assert [r['step'] for r in a]==list(range(1,15001))
 assert all(math.isfinite(r['loss']) for r in a)
 rows.append(a);sources.append(dict(path=str(p),sha256=hashlib.sha256(data).hexdigest()))
x=np.arange(1,15001);loss=[np.array([r['loss'] for r in a]) for a in rows]
means=[np.convolve(a,np.ones(100)/100,mode='valid') for a in loss];sx=x[99:]
delta=(means[1]/means[0]-1)*100
matching=sum(a['sample_digest']==b['sample_digest'] for a,b in zip(*rows))
points=[]
for step in [1000,1700,3000,5444,6000,9429,10000,10800,11300,11400,11478,12000,13000,14000,14110,15000]:
 i=step-100
 points.append(dict(step=step,constant_mean=float(means[0][i]),cosine_mean=float(means[1][i]),relative_percent=float(delta[i])))
intervals=[];start=None
for i,v in enumerate(delta):
 if v<0 and start is None:start=int(sx[i])
 if start is not None and (v>=0 or i==len(delta)-1):
  end=int(sx[i]-1 if v>=0 else sx[i]);intervals.append([start,end]);start=None
best=int(np.argmin(delta));report=dict(sources=sources,window=100,matching_sample_digests=matching,total_steps=15000,points=points,best_relative=dict(step=int(sx[best]),percent=float(delta[best]),baseline=float(means[0][best]),candidate=float(means[1][best])),candidate_lower_intervals=intervals)
out=ROOT/'outputs/bridge6400-learning-rate-comparison';out.parent.mkdir(exist_ok=True)
labels=['Constant 2e-5','Warmup 300 / peak 1e-4 / cosine to 2e-6'];colors=['#2465a6','#d15b28']
fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True,gridspec_kw={'height_ratios':[2,1.3,1]})
for a,m,label,c in zip(loss,means,labels,colors):
 axes[0].plot(x,a,c=c,alpha=.10,lw=.4)
 axes[0].plot(sx,m,c=c,lw=1.6,label=label)
axes[0].set_ylim(0,5.5);axes[0].set_ylabel('Training CE (100-step mean)');axes[0].legend(frameon=False)
axes[0].set_title('Bridge6400 learning-rate comparison | batch 128 | 15,000 updates',loc='left')
axes[1].plot(sx,delta,c=colors[1],lw=1.3);axes[1].axhline(0,c='black',lw=.8)
axes[1].fill_between(sx,delta,0,where=delta<0,color='#3a9b73',alpha=.2)
axes[1].set_ylabel('Candidate vs baseline (%)\nNegative = lower training loss')
for step in [11400,15000]:
 i=step-100
 axes[1].annotate(f'{step}: {delta[i]:+.1f}%',(step,delta[i]),xytext=(-95,22 if step==11400 else -25),textcoords='offset points',arrowprops={'arrowstyle':'->','lw':.7})
for a,label,c in zip(rows,labels,colors):axes[2].plot(x,[r['lr'] for r in a],label=label,c=c)
axes[2].set_ylabel('Learning rate');axes[2].set_xlabel('Optimizer update');axes[2].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
for ax in axes:ax.grid(alpha=.18);ax.set_xlim(0,15000);ax.spines[['top','right']].set_visible(False)
fig.text(.08,.012,'Loss: identical 100-update trailing windows; learning rates are nominal per-update schedules. Training loss does not measure rollout success.',fontsize=9)
fig.tight_layout(rect=(0,.03,1,1))
for ext in ['png','pdf']:fig.savefig(str(out)+'.'+ext,dpi=170)
plt.close(fig)
with Path(str(out)+'.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['step','constant_loss','cosine_loss','constant_mean100','cosine_mean100','relative_percent'])
 for i in range(15000):w.writerow([i+1,loss[0][i],loss[1][i],*( [means[0][i-99],means[1][i-99],delta[i-99]] if i>=99 else ['','',''])])
Path(str(out)+'.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
