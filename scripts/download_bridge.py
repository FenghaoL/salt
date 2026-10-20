"""Download a bounded real BridgeV2 subset or the full public TFDS release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import urllib.request
import json

BASE = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="data/raw")
    p.add_argument("--shards",type=int,default=4,help="First N training shards; 0 = full release including validation")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args(); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    html=urllib.request.urlopen(BASE,timeout=60).read().decode()
    names=sorted(set(re.findall(r'href="([^"?]+)"',html)))
    names=[n for n in names if '/' not in n and ('.tfrecord-' in n or n.endswith('.json'))]
    if a.shards:
        names=[n for n in names if '.tfrecord-' not in n] + [n for n in names if '-train.tfrecord-' in n][:a.shards]
    def get(name):
        dst=root/name
        if not dst.exists():
            urllib.request.urlretrieve(BASE+name,str(dst)+'.partial')
            Path(str(dst)+'.partial').replace(dst)
        return dict(file=name,bytes=dst.stat().st_size,url=BASE+name)
    with ThreadPoolExecutor(a.workers) as pool:
        result=list(pool.map(get,names))
    (root/'downloads.json').write_text(json.dumps(result,indent=2))
    print(f"Downloaded {len(result)} files; subset={bool(a.shards)}",flush=True)


if __name__ == '__main__': main()
