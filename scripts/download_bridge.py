"""Bounded or full BridgeV2 download with range resume, retries and live progress."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import http.client
import json
from pathlib import Path
import re
import signal
import threading
import time
import urllib.error
import urllib.request

BASE = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"
BLOCK = 1 << 20


def download_file(base, root, name, retries=5, timeout=60, backoff=2., stop=None, update=None):
    root = Path(root)
    dst, partial = root/name, root/(name+'.partial')
    stop = stop or threading.Event()
    update = update or (lambda **kwargs: None)
    original_offset = partial.stat().st_size if partial.exists() else 0
    for attempt in range(1, retries+1):
        if stop.is_set():
            raise InterruptedError('Download interrupted')
        try:
            with urllib.request.urlopen(urllib.request.Request(base+name, method='HEAD'), timeout=timeout) as response:
                expected = int(response.headers['Content-Length'])
            update(state='checking', expected_bytes=expected, attempt=attempt)
            if dst.exists():
                if dst.stat().st_size == expected:
                    update(state='complete', bytes=expected, skipped=True)
                    return dict(file=name, bytes=expected, url=base+name, skipped=True)
                # Preserve anomalous previous output for inspection rather than trusting its name.
                dst.replace(root/(name+f'.invalid-size-{time.time_ns()}'))
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > expected:
                partial.replace(root/(name+f'.invalid-size-{time.time_ns()}'))
                offset = 0
            if offset < expected:
                headers = {'Accept-Encoding':'identity'}
                if offset:
                    headers['Range'] = f'bytes={offset}-'
                with urllib.request.urlopen(urllib.request.Request(base+name, headers=headers), timeout=timeout) as response:
                    if response.status == 206:
                        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range',''))
                        if not match or int(match[1]) != offset or int(match[3]) != expected:
                            raise OSError('Invalid HTTP Content-Range')
                        mode = 'ab'
                    elif response.status == 200:
                        # A server that ignores Range must replace, never append to, the partial file.
                        mode, offset = 'wb', 0
                    else:
                        raise OSError(f'Unexpected HTTP status {response.status}')
                    update(state='downloading', bytes=offset, attempt=attempt)
                    with partial.open(mode) as output:
                        while True:
                            if stop.is_set():
                                raise InterruptedError('Download interrupted')
                            chunk = response.read(BLOCK)
                            if not chunk:
                                break
                            output.write(chunk)
                            offset += len(chunk)
                            update(state='downloading', bytes=offset, transferred=len(chunk))
            actual = partial.stat().st_size if partial.exists() else -1
            if actual != expected:
                raise OSError(f'Incomplete download: {actual}/{expected} bytes')
            if name.endswith('.json'):
                json.loads(partial.read_text())
            partial.replace(dst)
            update(state='complete', bytes=expected, skipped=False)
            return dict(file=name, bytes=expected, url=base+name, skipped=False, resumed_from=original_offset)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            update(state='retrying', attempt=attempt, error=f'{type(exc).__name__}: {exc}')
            print(f'RETRY {name} attempt={attempt}/{retries}: {exc}', flush=True)
            if stop.is_set():
                raise InterruptedError('Download interrupted') from exc
            if attempt == retries:
                raise RuntimeError(f'{name} failed after {retries} attempts: {exc}') from exc
            stop.wait(min(backoff*2**(attempt-1), 60))


def fetch_index(base, retries, timeout, stop):
    for attempt in range(1, retries+1):
        try:
            with urllib.request.urlopen(base, timeout=timeout) as response:
                return response.read().decode()
        except (OSError, http.client.HTTPException) as exc:
            print(f'RETRY index attempt={attempt}/{retries}: {exc}', flush=True)
            if attempt == retries or stop.wait(min(2**attempt,60)):
                raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/raw')
    p.add_argument('--shards', type=int, default=4, help='First N training shards; 0 = full release including validation')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--retries', type=int, default=5)
    p.add_argument('--timeout', type=float, default=60)
    p.add_argument('--progress-seconds', type=float, default=10)
    a = p.parse_args()
    if a.shards < 0 or min(a.workers,a.retries,a.timeout,a.progress_seconds) <= 0:
        p.error('workers/retries/timeout/progress must be positive; shards must be nonnegative')
    root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
    lockfile = (root/'.download.lock').open('a')
    fcntl.flock(lockfile, fcntl.LOCK_EX|fcntl.LOCK_NB)
    (root/'download.pid').write_text(str(__import__('os').getpid())+'\n')
    stop = threading.Event()
    def stopping(*_):
        stop.set()
    signal.signal(signal.SIGTERM, stopping); signal.signal(signal.SIGINT, stopping)
    print(f'START BridgeV2 download workers={a.workers} retries={a.retries} range_resume=True', flush=True)
    html = fetch_index(BASE,a.retries,a.timeout,stop)
    names = sorted(set(re.findall(r'href="([^"?]+)"',html)))
    names = [n for n in names if '/' not in n and ('.tfrecord-' in n or n.endswith('.json'))]
    if a.shards:
        names = [n for n in names if '.tfrecord-' not in n] + [n for n in names if '-train.tfrecord-' in n][:a.shards]
    if not names:
        raise ValueError('No dataset files found in directory index')
    rows = {}; mutex = threading.Lock(); transferred = 0; started = time.time()
    report_stop = threading.Event(); phase = 'running'; failure = None
    def update(name, **values):
        nonlocal transferred
        with mutex:
            transferred += values.pop('transferred',0)
            rows.setdefault(name,{}).update(values)
    def report():
        with mutex:
            complete = sum(v.get('state')=='complete' for v in rows.values())
            payload = dict(status=phase,pid=__import__('os').getpid(),updated_unix=time.time(),elapsed_seconds=time.time()-started,total_files=len(names),complete_files=complete,skipped_existing_files=sum(v.get('skipped',False) for v in rows.values()),bytes_transferred_this_run=transferred,active=[dict(file=n,**v) for n,v in rows.items() if v.get('state') not in ('complete','checking')][-a.workers:],error=failure)
        temp = root/'download_progress.json.tmp'
        temp.write_text(json.dumps(payload,indent=2)); temp.replace(root/'download_progress.json')
        print(f'PROGRESS {complete}/{len(names)} files; transferred={transferred/2**30:.2f} GiB; status={phase}',flush=True)
    def reporter():
        while not report_stop.wait(a.progress_seconds):
            report()
    thread = threading.Thread(target=reporter, daemon=True); thread.start()
    results = []
    try:
        with ThreadPoolExecutor(a.workers) as pool:
            futures = [pool.submit(download_file,BASE,root,n,a.retries,a.timeout,2.,stop,lambda name=n,**kw:update(name,**kw)) for n in names]
            try:
                for future in as_completed(futures):
                    results.append(future.result())
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
        # This completion manifest is written only after every validated download succeeds.
        temp = root/'downloads.json.tmp'
        temp.write_text(json.dumps(sorted(results,key=lambda x:x['file']),indent=2)); temp.replace(root/'downloads.json')
        phase = 'complete'
    except BaseException as exc:
        phase, failure = 'failed', f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report_stop.set(); thread.join(); report()


if __name__ == '__main__':
    main()
