"""Summarize completed Simpler trials, including unfinished evaluations."""
import argparse
import json
import math
from pathlib import Path

from eval_minivla_simpler import TASKS
from resume_state import atomic_json


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p, denominator = successes/n, 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [max(0,center-half),min(1,center+half)]


def summarize(output):
    tasks, signatures = [], set()
    for task in TASKS:
        directory = output/task
        if not (directory/'protocol.json').exists():
            tasks.append({'task':task, 'completed':0, 'complete':False})
            continue
        protocol = json.loads((directory/'protocol.json').read_text())
        signatures.add(json.dumps(protocol,sort_keys=True))
        rows = []
        for episode in range(protocol['episodes_per_task']):
            path = directory/f'episode-{episode:04d}.json'
            if path.exists():
                row=json.loads(path.read_text())
                if row['task']!=task or row['episode']!=episode or row['seed']!=protocol['seed_start']+episode:
                    raise RuntimeError('Episode identity mismatch: '+str(path))
                rows.append(row)
        successes = sum(row['success'] for row in rows)
        tokens = sum(row['action_tokens'] for row in rows)
        tasks.append({'task':task, 'completed':len(rows), 'planned':protocol['episodes_per_task'],
                      'successes':successes, 'success_rate':successes/len(rows) if rows else None,
                      'wilson_95_interval':wilson(successes,len(rows)),
                      'mean_episode_seconds':sum(r['seconds'] for r in rows)/len(rows) if rows else None,
                      'invalid_token_rate':sum(r['invalid_action_tokens'] for r in rows)/tokens if tokens else None,
                      'complete':len(rows)==protocol['episodes_per_task']})
    if len(signatures)>1:
        raise RuntimeError('Tasks used different protocols/checkpoints; refusing aggregate')
    total = sum(t['completed'] for t in tasks)
    successes = sum(t.get('successes',0) for t in tasks)
    result = {'protocol':json.loads(next(iter(signatures))) if signatures else None,
              'complete':all(t['complete'] for t in tasks), 'tasks':tasks,
              'completed_episodes':total, 'total_successes':successes,
              'overall_success_rate':successes/total if total else None,
              'macro_success_rate':sum(t['success_rate'] for t in tasks)/4
                                   if all(t.get('success_rate') is not None for t in tasks) else None}
    atomic_json(output/'summary.json',result)
    for task in tasks:
        if not task['completed']:
            print(task['task'], 'no completed trials')
        else:
            lo,hi=task['wilson_95_interval']
            print(f"{task['task']}: {task['successes']}/{task['completed']} = {task['success_rate']:.1%} "
                  f"(95% Wilson interval {lo:.1%}–{hi:.1%}); complete={task['complete']}")
    print('ALL_TASKS_COMPLETE',result['complete'])
    if total:
        print(f"OVERALL {successes}/{total} = {successes/total:.1%}")
    print('JSON',output/'summary.json')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    summarize(args.output.resolve())
