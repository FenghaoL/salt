"""Install isolated reference environments and pinned public code dependencies."""
import argparse,json,os,subprocess,sys,venv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run(cmd):
 print('+',' '.join(map(str,cmd)),flush=True);subprocess.run(list(map(str,cmd)),check=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True);p.add_argument('--profile',choices=['analysis','training'],default='analysis');p.add_argument('--plan',action='store_true');a=p.parse_args();work=a.work.expanduser().resolve()
 if a.profile=='training' and sys.version_info[:2]!=(3,10):raise RuntimeError('Use Python3.10 to create the reference training/evaluation environments')
 if a.plan:
  print(json.dumps(dict(work=str(work),profile=a.profile,dependencies=json.loads((ROOT/'dependencies/upstream-commits.json').read_text()),
      training='torch2.7.1 CUDA12.8 / TF2.15',evaluation='torch2.2 CUDA12.1 / TF2.15 / SAPIEN2.2.2',note='No commands executed; raw data, selection, statistics, model weights and simulator assets must be provided separately'),indent=2));return
 work.mkdir(parents=True,exist_ok=True)
 if a.profile=='analysis':
  target=work/'envs/analysis'
  if not target.exists():venv.EnvBuilder(with_pip=True).create(target)
  run([target/'bin/python','-m','pip','install','numpy==1.26.4','matplotlib==3.10.9']);return
 for item in json.loads((ROOT/'dependencies/upstream-commits.json').read_text()):
  dest=work/'external'/item['name'];dest.parent.mkdir(exist_ok=True)
  if not dest.exists():
   run(['git','clone','--no-checkout',item['origin'],dest]);run(['git','-C',dest,'checkout','--detach',item['commit']])
  head=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
  if head!=item['commit']:raise RuntimeError('Existing dependency at different commit; not overwriting '+str(dest))
  run(['git','-C',dest,'submodule','update','--init','--recursive'])
 for profile,torch,vision,index in [('train','2.7.1','0.22.1','cu128'),('eval','2.2.0','0.17.0','cu121')]:
  target=work/'envs'/profile
  if not target.exists():venv.EnvBuilder(with_pip=True).create(target)
  python=target/'bin/python';run([python,'-m','pip','install','--upgrade','pip'])
  run([python,'-m','pip','install',f'torch=={torch}',f'torchvision=={vision}','--index-url',f'https://download.pytorch.org/whl/{index}'])
  run([python,'-m','pip','install','-r',ROOT/'runner/requirements/common.txt'])
  run([python,'-m','pip','install','dlimp @ git+https://github.com/moojink/dlimp_openvla@040105d256bd28866cc6620621a3d5f7b6b91b46'])
  run([python,'-m','pip','install','--no-deps','-e',work/'external/openvla-mini'])
  if profile=='eval':
   run([python,'-m','pip','install','-r',ROOT/'runner/requirements/simulation.txt'])
   run([python,'-m','pip','install','--no-deps','-e',work/'external/SimplerEnv/ManiSkill2_real2sim'])
   run([python,'-m','pip','install','--no-deps','-e',work/'external/SimplerEnv'])
 print('Environment installation finished. Supply data/selection/statistics/models/assets, then run check.',flush=True)

if __name__=='__main__':main()
