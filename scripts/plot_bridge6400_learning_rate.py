"""Plot actual recorded LR for each optimizer update, against constant baseline."""
import csv,json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
root=Path('/home/bcsu/cs595final/salt')
p=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_lr5_cosine_15k_screen3k/metrics.jsonl')
a=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
assert [r['step'] for r in a]==list(range(1,15001))
x=[r['step'] for r in a];lr=[r['lr'] for r in a]
assert all(math.isfinite(v) for v in lr)
fig,ax=plt.subplots(figsize=(11,5.5))
ax.plot(x,lr,color='#d15b28',lw=2,label='Warmup 300; peak 1e-4; cosine to 2e-6')
ax.axhline(2e-5,color='#2465a6',lw=1.8,ls='--',label='Baseline: constant 2e-5')
for step,offset in [(300,(30,8)),(10000,(-110,35)),(15000,(-125,25))]:
 value=lr[step-1];ax.scatter([step],[value],color='#d15b28',s=24,zorder=4)
 ax.annotate(f'Step {step:,}: {value:.2e}',(step,value),xytext=offset,textcoords='offset points',arrowprops={'arrowstyle':'->','lw':.7},fontsize=10)
ax.set(xlabel='Optimizer update (step)',ylabel='Learning rate',title='Bridge6400: learning rate used at every training step',xlim=(0,15300),ylim=(0,1.12e-4))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: '0' if v==0 else f'{v:.0e}'))
ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,loc='upper right')
fig.tight_layout()
out=root/'outputs/bridge6400-learning-rate-per-step'
for ext in ['png','pdf']:fig.savefig(str(out)+'.'+ext,dpi=180)
with Path(str(out)+'.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['step','actual_learning_rate','constant_baseline']);w.writerows(zip(x,lr,[2e-5]*len(x)))
print(out.with_suffix('.png'))
