"""Render the packaged experiment results; no HPC data paths are required."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
records=json.loads((root/'results/summary.json').read_text())['experiments']
fig,axes=plt.subplots(2,2,figsize=(14,9))
for key,label in [('bridge6400_A','A constant 2e-5'),('bridge6400_B','B constant 1e-5'),('bridge6400_C','C cosine'),('bridge6400_D','D linear')]:
 with (root/'results/training'/f'{key}.csv').open() as f:rows=list(csv.DictReader(f))
 values=np.array([float(r['loss']) for r in rows]);x=np.array([int(r['step']) for r in rows])
 axes[0,0].plot(x[99:],np.convolve(values,np.ones(100)/100,mode='valid'),label=label)
axes[0,0].set(title='Bridge6400: shared-prefix tail strategies',xlabel='Optimizer update',ylabel='Training CE (100-step mean)');axes[0,0].legend(frameon=False)
for key,label in [('bridge27575_original','Original constant 2e-5'),('bridge27575_cosine','Constant prefix / cosine tail')]:
 with (root/'results/training'/f'{key}.csv').open() as f:rows=list(csv.DictReader(f))
 values=np.array([float(r['loss']) for r in rows]);x=np.array([int(r['step']) for r in rows])
 axes[0,1].plot(x[99:],np.convolve(values,np.ones(100)/100,mode='valid'),label=label)
axes[0,1].set(title='Bridge27575 training comparison',xlabel='Optimizer update',ylabel='Training CE (100-step mean)',ylim=(2.5,5));axes[0,1].legend(frameon=False)
labels=['6400\noriginal','6400\n5x peak','6400\nA','6400\nB','6400\nC','6400\nD','27575\noriginal','27575\ncosine']
colors=['#326aa6']*6+['#dc783b']*2
bars=axes[1,0].bar(labels,[r['success_rate']*100 for r in records],color=colors)
for bar,r in zip(bars,records):axes[1,0].annotate(f"{r['successes']}/96",(bar.get_x()+bar.get_width()/2,bar.get_height()),ha='center',xytext=(0,4),textcoords='offset points',fontsize=9)
axes[1,0].set(title='WidowX simulation: 96 episodes per model',ylabel='Success rate (%)',ylim=(0,55))
valid=[(label,r) for label,r in zip(labels,records) if r['validation_ce'] is not None]
axes[1,1].bar([label for label,r in valid],[r['validation_ce'] for label,r in valid],color=['#326aa6' if r['dataset_trajectories']==6400 else '#dc783b' for label,r in valid])
axes[1,1].set(title='Fixed validation subset: 3,072 chunks',ylabel='Teacher-forced CE',ylim=(0,6.2))
for ax in axes.flat:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.text(.02,.015,'Caveats: original 27575 uses micro8/accum16 + checkpointing; new run micro32/accum4 without checkpointing.\nTraining/validation CE do not directly measure rollout success. One training seed and 24 trials/task; differences of a few trials are uncertain.',fontsize=9)
fig.tight_layout(rect=(0,.055,1,1))
for ext in ['png','pdf']:fig.savefig(root/'results/figures'/f'final-results.{ext}',dpi=170)
print('Saved final-results.png/pdf')
