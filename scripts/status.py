"""Read-only status of the durable pipeline and its latest metrics."""
import json
from pathlib import Path

root=Path('artifacts/full'); state=root/'status.json'
if state.exists():
    obj=json.loads(state.read_text()); obj['supervisor_process_exists']=Path(f"/proc/{obj['pid']}").exists(); print(json.dumps(obj,indent=2))
files=list(Path('data/raw').glob('*.tfrecord-*')); complete=[f for f in files if not f.name.endswith('.partial')]
print(f'Raw shards: {len(complete)} complete; {sum(f.stat().st_size for f in files)/2**30:.1f} GiB including partial downloads')
for name in ['vq_tokenizer','salt_tokenizer','vq_policy','salt_policy']:
    metrics=root/name/'metrics.jsonl'
    if metrics.exists(): print(name,metrics.read_text().splitlines()[-1])

progress=Path('data/raw/download_progress.json')
if progress.exists():
    d=json.loads(progress.read_text())
    print('Download:', json.dumps({k:d[k] for k in ['status','pid','updated_unix','complete_files','total_files','skipped_existing_files','bytes_transferred_this_run','error']}))
