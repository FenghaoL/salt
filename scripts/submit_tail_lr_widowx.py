"""Submit A/B/C/D evaluation arrays in strict model order; fail closed on errors."""
import json,subprocess
from pathlib import Path
from resume_state import atomic_json,exclusive_lock
ROOT=Path(__file__).resolve().parents[1]
TRAIN=Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/runs/bridge6400_tail_lr_abcd_15k')
OUT=TRAIN.parent.parent/'eval/bridge6400-tail-lr-abcd-15k-24-openloop8-h150-v2'
MANIFEST=ROOT/'outputs/tail-lr-widowx-manifest.json'
JOURNAL=ROOT/'outputs/tail-lr-widowx-submission.json'

def main():
 with exclusive_lock(ROOT/'outputs/tail-lr-widowx-submission.lock'):
  if JOURNAL.exists():raise RuntimeError('Submission journal already exists; inspect before retrying')
  summary=json.loads((TRAIN/'summary.json').read_text());assert summary['state']=='finished'
  assert all(v['all_match'] and v['compared_updates']==5000 for v in summary['sample_order_checks'].values())
  cases={}
  for b in ['A','B','C','D']:
   run=TRAIN/f'branch_{b}';latest=json.loads((run/'latest.json').read_text());status=json.loads((run/'status.json').read_text())
   assert latest['global_step']==status['global_step']==15000 and status['state']=='finished'
   assert not (OUT/f'branch_{b}').exists(),'Evaluation output already exists'
   folder=run/'checkpoints'/latest['current'];m=json.loads((folder/'manifest.json').read_text())
   assert all((folder/n).stat().st_size==size for n,size in m['files'].items())
   cases[b]=dict(run_dir=str(run),checkpoint=latest['current'],output=str(OUT/f'branch_{b}'))
  atomic_json(MANIFEST,dict(cases=cases,episodes_per_model=96,total_episodes=384,protocol='Same prior WidowX visual matching; 24episodes/task; seeds1000..1023; openloop8; max150; CPUfp32; V100render'))
  journal=dict(state='submitting',jobs={});atomic_json(JOURNAL,journal);previous=None
  for b in ['A','B','C','D']:
   cmd=['sbatch','--parsable','--job-name=tail-lr-'+b+'-widowx']
   if previous:cmd+=['--dependency=afterok:'+previous,'--kill-on-invalid-dep=yes']
   cmd += [str(ROOT/'scripts/eval_tail_lr_widowx.sbatch'),str(MANIFEST),b]
   journal['pending']=dict(branch=b,command=cmd);atomic_json(JOURNAL,journal)
   r=subprocess.run(cmd,text=True,capture_output=True,timeout=60)
   if r.returncode:
    journal['state']='submission_failed';journal['error']=r.stderr;atomic_json(JOURNAL,journal);raise RuntimeError(r.stderr)
   job=r.stdout.strip().split(';')[0]
   if not job.isdigit():raise RuntimeError('Uncertain submission; reconcile journal')
   journal['jobs'][b]=job;previous=job;journal.pop('pending');atomic_json(JOURNAL,journal)
   print('SUBMITTED',b,job,flush=True)
  journal['state']='submitted';atomic_json(JOURNAL,journal)

if __name__=='__main__':main()
