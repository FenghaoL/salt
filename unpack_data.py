"""Restore lossless gzip tables/manifests for local analysis or script use."""
from pathlib import Path
import gzip,json,hashlib
root=Path(__file__).resolve().parent
for entry in json.loads((root/'COMPRESSED_FILES.json').read_text()):
 p=root/entry['path'];raw=gzip.decompress((root/entry['compressed']).read_bytes())
 if hashlib.sha256(raw).hexdigest()!=entry['original_sha256']:raise RuntimeError('Hash mismatch: '+str(p))
 if p.exists() and p.read_bytes()!=raw:raise RuntimeError('Refusing to overwrite modified file: '+str(p))
 p.write_bytes(raw)
print('Tables and manifests restored; existing matching files preserved.')
