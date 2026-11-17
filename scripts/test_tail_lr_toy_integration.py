"""CPU-only actual optimizer/RNG/TF-iterator fork and resume integration check."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
from tail_lr_experiment import init
from tail_lr_common import fork_run,read_metrics
from resume_state import atomic_json

def main():
    root=Path(tempfile.mkdtemp(prefix='salt-tail-lr-e2e-'))/'experiment';init(root,toy=True)
    worker=Path(__file__).with_name('train_tail_lr_worker.py')
    env={**os.environ,'TF_CPP_MIN_LOG_LEVEL':'3','OMP_NUM_THREADS':'2'}
    def train(run,stop):
        log=root/f'test-{run.name}-{stop}.log'
        with log.open('w') as f:
            result=subprocess.run([sys.executable,str(worker),'--run-dir',str(run),'--pause-at-step',str(stop)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=180)
        if result.returncode:raise RuntimeError(log.read_text()[-5000:])
        print('TOY_TRAIN_OK',run.name,stop,flush=True)
    train(root/'prefix',4)
    for b in ['A','B','C','D']:fork_run(root/'prefix',root/f'branch_{b}',b)
    train(root/'branch_A',6);train(root/'branch_A',10)
    for b in ['B','C','D']:train(root/f'branch_{b}',10)
    a=read_metrics(root/'branch_A');assert [r['step'] for r in a]==list(range(5,11))
    for b in ['B','C','D']:
        rows=read_metrics(root/f'branch_{b}')
        assert [r['sample_digest'] for r in rows]==[r['sample_digest'] for r in a],b
    for b,first,last in [('A',.001,.001),('B',.0005,.0005),('C',.001,.0005),('D',.001,.0005)]:
        rows=read_metrics(root/f'branch_{b}');assert abs(rows[0]['lr']-first)<1e-12;assert abs(rows[-1]['lr']-last)<1e-12
    direct=root/'direct';direct.mkdir();full=json.loads((root/'prefix/run.json').read_text());atomic_json(direct/'run.json',full)
    train(direct,10)
    joined=read_metrics(root/'prefix')+a;whole=read_metrics(direct)
    assert [r['sample_digest'] for r in joined]==[r['sample_digest'] for r in whole]
    error=max(abs(x['loss']-y['loss']) for x,y in zip(joined,whole));assert error<1e-7,error
    print('PASS: four branches identical data; schedule boundaries; A resumed vs uninterrupted loss max_error',error,flush=True)
    Path('/home/bcsu/cs595final/salt/outputs/tail-lr-toy-test.json').write_text(json.dumps(dict(status='PASS',test_root=str(root),max_loss_error=error,branches=4,shared_fork_step=4),indent=2)+'\n')

if __name__=='__main__':main()
