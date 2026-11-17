"""Test scheduling and recommendations without allocating a GPU."""
import argparse,json,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch
import benchmark_pro6000_sweep as sweep
class SweepTests(unittest.TestCase):
 def test_global_batch(self):
  self.assertEqual(sweep.MICROS,[8,16,32,64,128])
  self.assertTrue(all(m*(128//m)==128 for m in sweep.MICROS))
 def test_fastest_and_memory_are_separate(self):
  a={'status':'ok','mean_seconds':2.,'peak_allocated_gib':40.,'peak_reserved_gib':45.,'gpu_total_gib':96.}
  b={'status':'ok','mean_seconds':3.,'peak_allocated_gib':90.,'peak_reserved_gib':94.,'gpu_total_gib':96.}
  r=sweep.summarize([a,b,{'status':'oom'}]);self.assertEqual(r['fastest'],a);self.assertEqual(r['highest_memory_use'],b);self.assertEqual(r['recommended_with_10pct_memory_headroom'],a)
 def test_all_oom(self):
  self.assertIsNone(sweep.summarize([{'status':'oom'}])['fastest'])
 def test_continues_after_oom_and_timeout(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);source=root/'source';source.mkdir();(source/'run.json').write_text('{}')
   args=argparse.Namespace(output=root/'results',run_dir=source,warmup=1,steps=2,case_timeout=2)
   calls=[]
   def run(cmd,**kwargs):
    case=Path(cmd[cmd.index('--case-dir')+1]);micro=int(cmd[cmd.index('--micro')+1]);cp=cmd[cmd.index('--checkpoint')+1]
    calls.append((micro,cp))
    if len(calls)==1:raise subprocess.TimeoutExpired(cmd,2)
    result={'microbatch':micro,'accumulation':128//micro,'checkpointing':cp=='on','status':'oom' if len(calls)==2 else 'ok'}
    if result['status']=='ok':result.update(mean_seconds=2.,peak_allocated_gib=30.,peak_reserved_gib=40.,gpu_total_gib=96.)
    sweep.save(case/'result.json',result);return subprocess.CompletedProcess(cmd,0)
   with patch.object(sweep.subprocess,'run',side_effect=run),patch('builtins.print'):
    self.assertEqual(sweep.parent(args),0)
   self.assertEqual(len(calls),10)
   summary=json.loads((args.output/'summary.json').read_text());self.assertEqual(summary['results'][0]['status'],'timeout');self.assertEqual(summary['results'][1]['status'],'oom');self.assertTrue((args.output/'summary.csv').exists())
if __name__=='__main__':unittest.main()
