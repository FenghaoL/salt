"""Plot recorded optimizer-update losses; save raw data and plotting metadata."""
import argparse,csv,hashlib,json,math
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output-prefix',type=Path,required=True);p.add_argument('--window',type=int,default=100);a=p.parse_args()
 if a.window<1:p.error('window must be positive')
 source=a.run_dir/'metrics.jsonl';payload=source.read_bytes();rows=[json.loads(line) for line in payload.splitlines() if line.strip()]
 if not rows:raise RuntimeError('No recorded updates')
 steps=[int(r['step']) for r in rows];loss=[float(r['loss']) for r in rows]
 if len(set(steps))!=len(steps) or steps!=sorted(steps):raise RuntimeError('Duplicate or unordered optimizer steps')
 if not all(math.isfinite(x) for x in loss):raise RuntimeError('Non-finite loss')
 if any(b!=a+1 for a,b in zip(steps,steps[1:])):raise RuntimeError('Missing optimizer steps')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 window=min(a.window,len(rows));smooth=np.convolve(loss,np.ones(window)/window,mode='valid');x=steps[window-1:]
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,gridspec_kw={'height_ratios':[1.1,1]})
 axes[0].plot(steps,loss,color='#638cb5',alpha=.32,linewidth=.55,label='Per-update training loss')
 axes[0].plot(x,smooth,color='#cf572d',linewidth=1.7,label=f'{window}-step trailing mean')
 axes[0].set_ylabel('Token cross-entropy');axes[0].legend(frameon=False,loc='upper right');axes[0].grid(alpha=.18)
 axes[0].set_title('Bridge27575 · MiniVLA + frozen Bridge RVQ h8\n15,000 optimizer updates · global batch 128',loc='left',fontweight='bold')
 axes[1].plot(x,smooth,color='#cf572d',linewidth=1.6)
 axes[1].set_ylabel(f'{window}-step mean loss');axes[1].set_xlabel('Optimizer update (step)');axes[1].grid(alpha=.18)
 axes[1].set_xlim(1,steps[-1]);axes[1].annotate(f'Final {window}-step mean: {smooth[-1]:.3f}',xy=(x[-1],smooth[-1]),xytext=(-12,16),textcoords='offset points',ha='right',color='#a83d1c')
 fig.text(.01,.008,'Training loss only; the lower panel shows the smoothed trend on its own scale. No validation loss is plotted.',fontsize=9,color='#555555')
 fig.tight_layout(rect=(0,.035,1,1));a.output_prefix.parent.mkdir(parents=True,exist_ok=True)
 for ext in ['png','pdf']:fig.savefig(str(a.output_prefix)+'.'+ext,dpi=180,bbox_inches='tight')
 plt.close(fig)
 with Path(str(a.output_prefix)+'.csv').open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['step','loss','trailing_mean','seconds'])
  for i,r in enumerate(rows):writer.writerow([r['step'],r['loss'],'' if i<window-1 else float(smooth[i-window+1]),r.get('seconds','')])
 metadata={'source':str(source),'source_sha256':hashlib.sha256(payload).hexdigest(),'updates':len(rows),'first_step':steps[0],'last_step':steps[-1],
  'window':window,'first_window_mean':float(smooth[0]),'last_window_mean':float(smooth[-1]),'final_loss':loss[-1],'all_finite':True,'steps_contiguous':True,'scope':'training token cross-entropy, not validation loss or simulation success rate'}
 Path(str(a.output_prefix)+'.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
