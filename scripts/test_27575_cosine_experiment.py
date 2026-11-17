"""Toy integration plus submission checks; no actual Slurm jobs."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from resume_state import atomic_json
from tail_lr_common import fork_run,read_metrics
import train_27575_cosine_experiment as controller

class SimulationTests(unittest.TestCase):
 def test_simulation_dependency_and_idempotence(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'branch_C').mkdir();atomic_json(root/'branch_C/latest.json',dict(current='step-00015000-1234abcd'))
   with patch.object(controller,'BASE',root/'runs'),patch.object(controller.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'12345\n','')) as call:
    controller.submit_simulation(root,'777');controller.submit_simulation(root,'777')
    self.assertEqual(call.call_count,1)
    self.assertIn('--dependency=afterok:777',call.call_args.args[0])
    self.assertEqual(json.loads((root/'widowx-submission.json').read_text())['job_id'],'12345')

def integration():
 root=Path(tempfile.mkdtemp(prefix='salt-27575-cos-test-'))/'experiment';controller.init(root,toy=True)
 worker=Path(__file__).with_name('train_27575_cosine_worker.py')
 env={**os.environ,'TF_CPP_MIN_LOG_LEVEL':'3','OMP_NUM_THREADS':'2'}
 def train(run,stop):
  log=root/f'test-{run.name}-{stop}.log'
  with log.open('w') as f:r=subprocess.run([sys.executable,str(worker),'--run-dir',str(run),'--pause-at-step',str(stop)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=180)
  if r.returncode:raise RuntimeError(log.read_text()[-5000:])
  print('TOY_OK',run.name,stop,flush=True)
 train(root/'prefix',4);fork_run(root/'prefix',root/'branch_C','C');train(root/'branch_C',6);train(root/'branch_C',10)
 direct=root/'direct';direct.mkdir();full=json.loads((root/'prefix/run.json').read_text());full['branch']='C';atomic_json(direct/'run.json',full);train(direct,10)
 split=read_metrics(root/'prefix')+read_metrics(root/'branch_C');whole=read_metrics(direct)
 assert [r['sample_digest'] for r in split]==[r['sample_digest'] for r in whole]
 error=max(abs(x['loss']-y['loss']) for x,y in zip(split,whole));assert error<1e-7,error
 tail=read_metrics(root/'branch_C');assert tail[0]['lr']==.001 and tail[-1]['lr']==.0005
 result=dict(status='PASS',max_loss_error=error,identical_sample_order=True,test_root=str(root))
 Path('/home/bcsu/cs595final/salt/outputs/bridge27575-cosine-toy-test.json').write_text(json.dumps(result,indent=2)+'\n')
 print('INTEGRATION_PASS',json.dumps(result),flush=True)

if __name__=='__main__':
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(SimulationTests)
 if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
 integration()
