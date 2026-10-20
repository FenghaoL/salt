"""Durable, resumable paired pipeline. Failures stop progression and stay visible.

One stage at a time, with VQ and SALT each using two GPUs. No automatic retries
after exceptions. SIGTERM requests checkpointing in all active training workers.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(); p.add_argument('--active-download-pid',type=int); a=p.parse_args()
    root=Path(__file__).resolve().parents[1]; os.chdir(root)
    run=root/'artifacts/full'; run.mkdir(parents=True,exist_ok=True)
    lock=(run/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pidfile=run/'supervisor.pid'
    if pidfile.exists():
        previous=pidfile.read_text().strip()
        cmdline=Path(f'/proc/{previous}/cmdline')
        if previous!=str(os.getpid()) and cmdline.exists() and b'scripts/run_full.py' in cmdline.read_bytes():
            raise RuntimeError(f'Supervisor {previous} is already running')
    pidfile.write_text(str(os.getpid())+'\n')
    state=run/'status.json'; children=[]; stopped=False
    def status(stage,**kw):
        payload=dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**kw)
        temp=state.with_suffix('.partial'); temp.write_text(json.dumps(payload,indent=2)); temp.replace(state)
        print(json.dumps(payload),flush=True)
    def stop(*_):
        nonlocal stopped
        stopped=True
        for proc in children:
            if proc.poll() is None: proc.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    env=os.environ.copy(); env.update(HF_HOME=str(root/'models/hf-cache'),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
    def spawn(cmd,name,gpus=None,offline=False):
        e=env.copy()
        if gpus is not None: e['CUDA_VISIBLE_DEVICES']=gpus
        if offline: e['HF_HUB_OFFLINE']='1'
        log=(run/(name+'.log')).open('a')
        proc=subprocess.Popen(cmd,env=e,stdout=log,stderr=subprocess.STDOUT); log.close(); children.append(proc)
        if name=='download': (run/'download.pid').write_text(str(proc.pid)+'\n')
        return proc
    def wait(procs):
        while any(p.poll() is None for p in procs):
            for p in procs:
                if p.poll() not in (None,0):
                    for q in procs:
                        if q.poll() is None: q.send_signal(signal.SIGTERM)
                    raise RuntimeError(f'Worker {p.pid} failed with status {p.returncode}; inspect logs')
            time.sleep(5)
        if stopped: raise InterruptedError('Checkpointed stop requested')
        for p in procs:
            if p.returncode: raise RuntimeError(f'Worker failed: {p.returncode}')
    def training(script,config,name,gpus):
        import yaml
        cfg=yaml.safe_load(Path(config).read_text()); checkpoint=Path(cfg['out'])/'latest.pt'
        cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',script,'--config',config]
        if checkpoint.exists(): cmd+=['--resume',str(checkpoint)]
        return spawn(cmd,name,gpus,True)
    try:
        status('download_bridge',adopted_download_pid=a.active_download_pid)
        if not Path('data/raw/downloads.json').exists():
            if a.active_download_pid:
                while Path(f'/proc/{a.active_download_pid}').exists() and not Path('data/raw/downloads.json').exists():
                    if stopped: raise InterruptedError('Stopped while waiting for download')
                    time.sleep(5)
                if not Path('data/raw/downloads.json').exists(): raise RuntimeError('Existing data download failed; rerun download_bridge.py')
            else: wait([spawn([sys.executable,'scripts/download_bridge.py','--shards','0','--workers','8'],'download')])
        # Verify downloaded manifest describes full release, not a bounded subset.
        downloads=json.loads(Path('data/raw/downloads.json').read_text())
        if len([x for x in downloads if '-train.tfrecord-' in x['file']])!=1024: raise ValueError('Full training shards not present in downloads.json')
        status('prepare_bridge')
        if not Path('data/bridge_full/manifest.jsonl').exists(): wait([spawn([sys.executable,'scripts/prepare_bridge.py','--out','data/bridge_full'],'prepare')])
        status('train_tokenizers',gpus={'vq':'0,1','salt':'2,3'})
        wait([training('scripts/train_tokenizer.py','configs/vq_full_2gpu.yaml','vq_tokenizer','0,1'),training('scripts/train_tokenizer.py','configs/salt_full_2gpu.yaml','salt_tokenizer','2,3')])
        status('diagnose_tokenizers')
        wait([spawn([sys.executable,'scripts/diagnose_tokenizer.py','--checkpoint',f'artifacts/full/{method}_tokenizer/latest.pt','--data','data/bridge_full','--out',f'artifacts/full/{method}_diagnostics'],method+'_diagnostics') for method in ['vq','salt']])
        status('train_policies',gpus={'vq':'0,1','salt':'2,3'})
        wait([training('scripts/train_policy.py','configs/policy_vq_full_2gpu.yaml','vq_policy','0,1'),training('scripts/train_policy.py','configs/policy_salt_full_2gpu.yaml','salt_policy','2,3')])
        status('evaluate_policies')
        # Serialize simulation to keep rendering and CPU load stable between policies.
        for method in ['vq','salt']:
            wait([spawn([sys.executable,'scripts/eval_policy.py','--checkpoint',f'artifacts/full/{method}_policy/latest.pt','--tokenizer-checkpoint',f'artifacts/full/{method}_tokenizer/latest.pt','--out',f'artifacts/full/{method}_rollouts'],method+'_eval','0',True)])
        status('complete',note='Independent method reproduction, not original-author exact replication. Verb probes are separate commands.')
    except BaseException as exc:
        for proc in children:
            if proc.poll() is None: proc.send_signal(signal.SIGTERM)
        status('stopped' if stopped else 'failed',error=str(exc)); raise


if __name__=='__main__': main()
