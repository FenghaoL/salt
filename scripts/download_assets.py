"""Fetch pinned model snapshots and upstream git commits recorded in sources/lock.json."""
import argparse
import json
from pathlib import Path
import subprocess
from huggingface_hub import snapshot_download


def main():
    p=argparse.ArgumentParser(); p.add_argument('--repos',action='store_true'); a=p.parse_args()
    lock=json.loads(Path('sources/lock.json').read_text())
    if a.repos:
        for name,item in lock['git'].items():
            dst=Path('third_party')/name
            if not dst.exists(): subprocess.run(['git','clone',item['url'],str(dst)],check=True)
            subprocess.run(['git','-C',str(dst),'checkout',item['commit']],check=True)
        subprocess.run(['git','-C','third_party/SimplerEnv','submodule','update','--init','--recursive'],check=True)
        patch=Path('patches/minivla-lazy-rlds.patch').resolve()
        check=subprocess.run(['git','-C','third_party/openvla-mini','apply','--reverse','--check',str(patch)],capture_output=True)
        if check.returncode: subprocess.run(['git','-C','third_party/openvla-mini','apply',str(patch)],check=True)
    for item in lock['models']:
        kwargs=dict(repo_id=item['repo'],revision=item['revision'],allow_patterns=item['files'])
        if 'local_dir' in item: kwargs['local_dir']=item['local_dir']
        else: kwargs['cache_dir']='models/hf-cache/hub'
        snapshot_download(**kwargs)
        if 'local_dir' not in item:
            # timm uses revision=main. Offline runs resolve it to this explicitly pinned snapshot.
            ref=Path('models/hf-cache/hub')/('models--'+item['repo'].replace('/','--'))/'refs/main'
            ref.parent.mkdir(parents=True,exist_ok=True); ref.write_text(item['revision'])


if __name__=='__main__': main()
