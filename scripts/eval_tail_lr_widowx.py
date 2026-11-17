"""Pinned single task evaluation; reuse the established SimplerEnv protocol."""
import argparse,json,subprocess,sys
from pathlib import Path
TASKS=['widowx_spoon_on_towel','widowx_carrot_on_plate','widowx_stack_cube','widowx_put_eggplant_in_basket']

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--branch',choices=['A','B','C','D'],required=True);p.add_argument('--task-index',type=int,choices=range(4),required=True);a=p.parse_args()
 manifest=json.loads(a.manifest.read_text());case=manifest['cases'][a.branch];run=Path(case['run_dir'])
 status=json.loads((run/'status.json').read_text());latest=json.loads((run/'latest.json').read_text())
 if status['state']!='finished' or status['global_step']!=15000 or latest['global_step']!=15000 or latest['current']!=case['checkpoint']:
  raise RuntimeError('Evaluation model differs from pinned final checkpoint')
 print('PINNED_EVAL',a.branch,case['checkpoint'],TASKS[a.task_index],flush=True)
 subprocess.run(['hostname'],check=True)
 subprocess.run(['nvidia-smi','--query-gpu=index,name,driver_version,compute_mode','--format=csv,noheader'],check=True)
 subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('eval_minivla_simpler.py')),
  '--run-dir',case['run_dir'],'--output',case['output'],'--tasks',TASKS[a.task_index],
  '--episodes-per-task','24','--max-steps','150','--seed-start','1000','--seed','7',
  '--policy-device','cpu','--dtype','fp32','--video-episodes','5'],check=True)
 subprocess.run([sys.executable,str(Path(__file__).with_name('summarize_minivla_eval.py')),'--output',case['output']],check=True)

if __name__=='__main__':main()
