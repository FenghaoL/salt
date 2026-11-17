"""Read per-update timings without loading any model or querying Slurm."""
import argparse,json,statistics
from pathlib import Path

def report(run_dir):
    records=[]
    path=run_dir/'metrics.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            try:records.append(json.loads(line))
            except json.JSONDecodeError:continue
    if not records:return {'state':'waiting_for_first_update','run_dir':str(run_dir)}
    steady=[r for r in records if r['step']>3] or records
    seconds=[r['seconds'] for r in steady[-100:]]
    config=json.loads((run_dir/'run.json').read_text())['training'];mean=statistics.mean(seconds)
    result={'state':'measured','completed_steps':records[-1]['step'],'target_steps':config['target_steps'],
        'global_batch_size':config['batch_size']*config['grad_accum'],'measured_updates':len(seconds),
        'warmup_excluded':records[-1]['step']>3,'mean_seconds_per_step':mean,
        'median_seconds_per_step':statistics.median(seconds),'min_seconds_per_step':min(seconds),'max_seconds_per_step':max(seconds),
        'projected_total_compute_hours':mean*config['target_steps']/3600,
        'projected_remaining_compute_hours':mean*(config['target_steps']-records[-1]['step'])/3600,
        'excludes':'queue, startup and checkpoint overhead; early samples can be unstable'}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args()
    print(json.dumps(report(a.run_dir),indent=2))
