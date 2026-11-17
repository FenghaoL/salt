"""Verify the explicitly listed bundle files without traversing the filesystem."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'FILES.json').read_text())
for entry in manifest['files']:
 p=root/entry['path']
 if p.is_symlink() or not p.is_file():raise RuntimeError('Missing/linked file: '+entry['path'])
 if hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:raise RuntimeError('Hash mismatch: '+entry['path'])
print('PASS:',len(manifest['files']),'files; all SHA256 match')
