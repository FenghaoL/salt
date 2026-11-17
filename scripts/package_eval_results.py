"""Package recorded eval videos and trajectories without weights or datasets."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EVAL = Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval')
OUT = ROOT/'outputs/downloads'
TASKS = ['widowx_spoon_on_towel','widowx_carrot_on_plate','widowx_stack_cube',
         'widowx_put_eggplant_in_basket']
FORMAL = 'bridge_vq_minivla-24-openloop8-cpu-v100'
DIAGNOSTIC = 'h150-generation-diagnostic-v2'


def csv_text(fields,rows):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='raise')
    writer.writeheader()
    writer.writerows(rows)
    return '\ufeff'+stream.getvalue()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'minivla-videos-and-trajectories.zip'
    if target.exists():
        raise RuntimeError('Refusing to overwrite existing package: '+str(target))
    # Bounded traversal of this specific project eval directory only.
    # Never cross mounts or follow directory/file symlinks.
    rootdev=EVAL.stat().st_dev
    videos=[]
    for current,dirs,files in os.walk(EVAL,followlinks=False):
        directory=Path(current)
        depth=len(directory.relative_to(EVAL).parts)
        dirs[:]=[n for n in dirs if not (directory/n).is_symlink() and
                 (directory/n).stat().st_dev==rootdev] if depth<2 else []
        for name in files:
            path=directory/name
            if path.suffix.lower() in {'.mp4','.webm','.avi','.mov','.mkv'} and not path.is_symlink():
                videos.append(path)
    videos.sort()
    trajectories,poses,episodes=[],[],[]
    source_files=[]
    action_names=['dx','dy','dz','axis_angle_x','axis_angle_y','axis_angle_z','gripper']
    pose_names=['x','y','z','qw','qx','qy','qz']
    for run in [FORMAL,DIAGNOSTIC]:
        for task in TASKS:
            directory=EVAL/run/task
            if not directory.is_dir():
                continue
            for name in ['protocol.json','summary.json','generation-check.json']:
                if (directory/name).is_file(): source_files.append(directory/name)
            for episode_path in sorted(directory.glob('episode-*.json')):
                result=json.loads(episode_path.read_text())
                episode=result['episode']
                action_path=directory/f'actions-{episode:04d}.json'
                if not action_path.is_file():
                    raise RuntimeError('Missing trajectory: '+str(action_path))
                rows=json.loads(action_path.read_text())
                if len(rows)!=result['steps']:
                    raise RuntimeError('Trajectory length mismatch: '+str(action_path))
                episodes.append({'run':run,'task':task,'episode':episode,'seed':result['seed'],
                    'success':result['success'],'steps':result['steps'],
                    'planning_calls':result['planning_calls'],'invalid_action_tokens':result['invalid_action_tokens'],
                    'seconds':result['seconds'],'end_reason':result.get('end_reason','not_recorded'),
                    'job_id':result['job_id']})
                for action in rows:
                    row={'run':run,'task':task,'episode':episode,'seed':result['seed'],
                         'step':action['step'],'plan':action['plan'],'chunk_step':action['chunk_step']}
                    row.update(zip(action_names,action['action']))
                    row.update({f'token_{i}':value for i,value in enumerate(action['tokens'])})
                    trajectories.append(row)
                    before,after=action.get('tcp_pose_before'),action.get('tcp_pose_after')
                    if before is not None and after is not None:
                        pose={'run':run,'task':task,'episode':episode,'step':action['step']}
                        pose.update({f'before_{name}':value for name,value in zip(pose_names,before)})
                        pose.update({f'after_{name}':value for name,value in zip(pose_names,after)})
                        poses.append(pose)
                source_files.extend([episode_path,action_path])
        if (EVAL/run/'summary.json').is_file(): source_files.append(EVAL/run/'summary.json')
    command_fields=['run','task','episode','seed','step','plan','chunk_step']+action_names+[f'token_{i}' for i in range(7)]
    pose_fields=['run','task','episode','step']+[f'{phase}_{name}' for phase in ['before','after'] for name in pose_names]
    episode_fields=['run','task','episode','seed','success','steps','planning_calls',
                    'invalid_action_tokens','seconds','end_reason','job_id']
    exports={'command_trajectories.csv':csv_text(command_fields,trajectories),
             'actual_tcp_trajectory.csv':csv_text(pose_fields,poses),
             'episodes.csv':csv_text(episode_fields,episodes)}
    for name,content in exports.items():
        (OUT/name).write_text(content)
    manifest={'video_count':len(videos),'video_bytes':sum(p.stat().st_size for p in videos),
              'formal_episodes':sum(row['run']==FORMAL for row in episodes),
              'diagnostic_episodes':sum(row['run']==DIAGNOSTIC for row in episodes),
              'command_rows':len(trajectories),'tcp_rows':len(poses),'files':[]}
    readme='''# MiniVLA videos and recorded trajectories

videos/ contains all 26 currently recorded evaluation videos, preserving run/task names:
- bridge_vq_minivla-24-openloop8-cpu-v100: 20 videos, 5/task from the 96-episode evaluation.
- h150-generation-diagnostic-v2: one 150-step diagnostic video.
- minivla-step15000-smoke-cpu-v1: four early 3-step smoke videos.
- openloop8-preflight: one early 16-step video.

analysis/command_trajectories.csv contains all 96 original commanded trajectories
plus the 150-step diagnostic. dx/dy/dz and axis_angle_x/y/z are the commands
sent to the simulator; gripper is the converted -1/+1 command. These are not
measured robot positions. Each plan's 7 tokens are repeated on its control rows;
use chunk_step==0 to count/plottoken plans without duplicating them.

analysis/actual_tcp_trajectory.csv contains measured before/after end-effector
poses for the single 150-step diagnostic only (xyz and scalar-first quaternion).
The original 96 episodes did not record measured TCP poses. They also did not
record joint trajectories, object poses, or contact/grasp states.

analysis/episodes.csv records seeds, successes, horizons, durations, and plan counts.
raw/ preserves the original action JSON, episode JSON, and protocol metadata.
reports/ contains the investigation report and a video contact sheet.

The original 96 episodes scored 0/96. Their environment actually truncated the
first three tasks at 60 steps and eggplant at 120 despite a declared cap of 150.
Those results are preserved as historical evidence. The h150 diagnostic explicitly
used 150 steps and also failed; the horizon mismatch alone does not explain failure.
Smoke-test videos are not benchmark trials. Do not combine them with formal scores.

BridgeV2 val (6872 real-world trajectories) is available on the cluster at:
/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets/bridge_orig/1.0.0
It is not included here. These real demonstrations have no frame-by-frame pairing
with the simulation episodes. Model weights and training data are also excluded.
'''
    temp=target.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            archive.writestr('README.md',readme)
            for name,content in exports.items(): archive.writestr('analysis/'+name,content)
            for path in videos:
                entry='videos/'+str(path.relative_to(EVAL))
                archive.write(path,entry)
                manifest['files'].append({'path':entry,'bytes':path.stat().st_size,
                    'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            for path in sorted(set(source_files)):
                archive.write(path,'raw/'+str(path.relative_to(EVAL)))
            for name in ['eval-zero-success-diagnostic.json','zero-success-contact.png']:
                path=ROOT/'outputs'/name
                if path.is_file(): archive.write(path,'reports/'+name)
            archive.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
        with zipfile.ZipFile(temp) as archive:
            bad=archive.testzip()
            if bad is not None: raise RuntimeError('ZIP checksum failed: '+bad)
            if len([n for n in archive.namelist() if n.startswith('videos/')])!=len(videos):
                raise RuntimeError('Missing video in package')
        temp.replace(target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    manifest.update(package=str(target),package_bytes=target.stat().st_size,
                    package_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (OUT/'package-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2))


if __name__=='__main__':
    main()
