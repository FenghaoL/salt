import requests, pathlib, concurrent.futures, hashlib, json, time
root=pathlib.Path('/home/bcsu/cs595final/salt')
repo='Linslab/VLA-OS-Dataset';rev='618501fe6344049d55e7be5ae6ec66a471abc0bf';prefix='libero/libero_90/1.0.0/'
dest=pathlib.Path('/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets/libero_90/1.0.0')
api=requests.get(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}/'+prefix+'?limit=1000',timeout=30);api.raise_for_status()
files=[x for x in api.json() if x['type']=='file' and ('tfrecord' in x['path'] or x['path'].endswith(('dataset_info.json','features.json')))];assert len(files)==258,len(files)
def fetch(x):
 path=x['path'];target=dest/path.split('/')[-1];target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists() and target.stat().st_size==x['size']:return
 tmp=target.with_suffix(target.suffix+'.partial')
 for attempt in range(4):
  try:
   with requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}',stream=True,timeout=(30,90)) as r:
    r.raise_for_status()
    with tmp.open('wb') as f:
     for b in r.iter_content(2**20):f.write(b)
   assert tmp.stat().st_size==x['size'];tmp.replace(target);return
  except Exception:
   if attempt==3:raise
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for n,_ in enumerate(pool.map(fetch,files),1):
  if n%20==0:print('DOWNLOAD',n,'/',len(files),flush=True)
(root/'outputs/libero90-data-provenance.json').write_text(json.dumps({'repo':repo,'revision':rev,'prefix':prefix,'destination':str(dest),'files':files,'official_trajectories':3924,'mirror_trajectories':3921,'alignment':'Compatible mirror; not claimed bit-identical to original MiniVLA data'},indent=2))
repo='Stanford-ILIAD/pretrain_vq';rev='30ef2227f97dde1abb6d522ea80af85384235008';prefix='pretrain_vq+mx-libero_90+fach-7+ng-7+nemb-128+nlatent-512/'
records=[]
for name in ['config.json','checkpoints/model.pt']:
 target=root/'checkpoints/tokenizer/libero_vqvae'/name;target.parent.mkdir(parents=True,exist_ok=True)
 r=requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{prefix}{name}',timeout=90);r.raise_for_status();target.write_bytes(r.content)
 records.append({'path':name,'sha256':hashlib.sha256(r.content).hexdigest(),'bytes':len(r.content)})
(root/'checkpoints/tokenizer/libero_vqvae/provenance.json').write_text(json.dumps({'repo':repo,'revision':rev,'prefix':prefix,'files':records},indent=2))
print('LIBERO_DOWNLOAD_COMPLETE',flush=True)
