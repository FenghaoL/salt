import copy,importlib.util,json,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('portable_cli',HERE/'cli.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
from resume_state import atomic_json,fingerprint
from tail_lr_common import multiplier

class RunnerTests(unittest.TestCase):
 def machine(self):
  m=json.loads((HERE/'configs/machine.example.json').read_text());m['slurm']['account']='test_account';return m
 def experiment(self):return json.loads((HERE/'configs/bridge27575_cosine.json').read_text())
 def test_reference_schedule(self):
  c=dict(fork_step=10000,target_steps=15000,learning_rate=2e-5,final_learning_rate=1e-5)
  self.assertEqual(multiplier(9999,'C',c),1);self.assertEqual(multiplier(10000,'C',c),1);self.assertEqual(multiplier(14999,'C',c),.5)
 def test_runtime_paths_relocatable_but_content_and_lr_immutable(self):
  c=dict(portable_schema=1,data_root='/machineA/data',selection='/machineA/selection',selection_sha256='same',learning_rate=2e-5)
  moved={**c,'data_root':'/machineB/data','selection':'/machineB/selection'}
  self.assertEqual(fingerprint(c),fingerprint(moved))
  self.assertNotEqual(fingerprint(c),fingerprint({**moved,'selection_sha256':'different'}))
  self.assertNotEqual(fingerprint(c),fingerprint({**moved,'learning_rate':1e-5}))
 def test_validation_rejects_placeholder_and_invalid_batch(self):
  m=self.machine();e=self.experiment();cli.validate_experiment(e,m)
  m['slurm']['account']='YOUR_ACCOUNT'
  with self.assertRaises(ValueError):cli.validate_experiment(e,m)
  m=self.machine();e['training']['microbatch']=33
  with self.assertRaises(ValueError):cli.validate_experiment(e,m)
 def test_python_venv_symlink_is_preserved(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);target=root/'base-python';target.write_text('base');link=root/'venv-python';link.symlink_to(target)
   self.assertEqual(cli.resolve_path(str(link),root),str(link))
 def test_inherited_pythonpath_is_not_injected(self):
  m=self.machine()
  with patch.dict('os.environ',{'PYTHONPATH':'/bad/old-environment'}):
   self.assertNotIn('/bad/old-environment',cli.environment(m,2)['PYTHONPATH'])
 def test_unknown_env_variable_rejected(self):
  with self.assertRaisesRegex(ValueError,'Unresolved'):cli.resolve_path('${SALT_NONEXISTENT_ABC}/data',Path('/tmp'))
 def test_init_has_no_historical_run_dependency(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)/'fresh run';m=self.machine();e=self.experiment()
   cli.initialize(m,e,root,dict(torch_version='test',tensorflow_version='test'),toy=True)
   self.assertEqual(cli.action(root),dict(kind='train'))
   self.assertTrue((root/'model/run.json').exists())
   self.assertFalse((root/'prefix').exists())
 def test_planner_final_validation_then_four_tasks(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'model').mkdir();e=self.experiment();atomic_json(root/'workflow.json',dict(experiment=e));atomic_json(root/'model/latest.json',dict(global_step=15000))
   self.assertEqual(cli.action(root),dict(kind='validate'))
   atomic_json(root/'validation.json',{})
   for task in cli.TASKS:
    self.assertEqual(cli.action(root),dict(kind='eval',task=task))
    for i in range(24):atomic_json(root/'eval'/task/f'episode-{i:04d}.json',{})
   self.assertIsNone(cli.action(root))
 def test_submit_dependency_margin_and_no_duplicate(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)/'run';m=self.machine();e=self.experiment();cli.initialize(m,e,root,dict(torch_version='test',tensorflow_version='test'),toy=True)
   with patch.object(cli.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'12345\n','')) as call:
    self.assertEqual(cli.submit(root,parent='777'),'12345')
    self.assertEqual(cli.submit(root,parent='777'),'12345')
    self.assertEqual(call.call_count,1)
    cmd=call.call_args.args[0]
    self.assertIn('--dependency=afterok:777',cmd);self.assertIn('--signal=B:USR1@600',cmd);self.assertIn('--mem=32G',cmd)
 def test_spooled_batch_script_uses_explicit_entrypoint(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);spool=root/'spool';spool.mkdir();job=spool/'slurm_script';job.write_text((HERE/'job.sh').read_text())
   capture=root/'capture.py';result=root/'args.json'
   capture.write_text('import json,sys;open(sys.argv[1],"w").write(json.dumps(sys.argv[2:]))')
   # Use the real Python as batch interpreter, with a tiny CLI stand-in.
   import sys
   cli_stub=root/'cli standin.py';cli_stub.write_text('import sys,json;open('+repr(str(result))+',"w").write(json.dumps(sys.argv[1:]))')
   subprocess.run(['bash',str(job),'/run with space','/plan with space',sys.executable,str(cli_stub)],check=True)
   self.assertEqual(json.loads(result.read_text()),['segment','--run-dir','/run with space','--plan','/plan with space'])
 def test_uncertain_submission_blocks_retry(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)/'run';cli.initialize(self.machine(),self.experiment(),root,dict(torch_version='test',tensorflow_version='test'),toy=True)
   with patch.object(cli.subprocess,'run',side_effect=subprocess.TimeoutExpired('sbatch',60)):
    with self.assertRaises(subprocess.TimeoutExpired):cli.submit(root)
   with self.assertRaisesRegex(RuntimeError,'uncertain'):cli.submit(root)

if __name__=='__main__':unittest.main()
