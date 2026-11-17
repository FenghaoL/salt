"""Download the official BridgeV2 TFDS shards, resuming partial transfers."""
import concurrent.futures
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

SOURCE = "https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/"
DEST = Path("/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets/bridge_orig/1.0.0")
REPORT = Path("/home/bcsu/cs595final/salt/logs/bridgev2-download-result.json")


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        for key, value in attrs:
            if key != "href" or not value:
                continue
            name = urllib.parse.unquote(value)
            if "/" not in name and not name.startswith(("?", ".")) and (
                name.endswith(".json") or ".tfrecord-" in name
            ):
                self.names.add(name)


def fetch(name):
    url = SOURCE + urllib.parse.quote(name)
    target = DEST / name
    partial = DEST / (name + ".part")
    for attempt in range(5):
        try:
            if target.exists():
                with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=90) as response:
                    expected = int(response.headers["Content-Length"])
                if target.stat().st_size == expected:
                    return {"name": name, "bytes": expected, "status": "verified_existing"}
                raise RuntimeError("Existing final file has incorrect size: " + str(target))
            offset = partial.stat().st_size if partial.exists() else 0
            request = urllib.request.Request(url, headers={"Range": "bytes={}-".format(offset)} if offset else {})
            try:
                response = urllib.request.urlopen(request, timeout=90)
            except urllib.error.HTTPError as error:
                if error.code == 416 and offset:
                    total = int(error.headers.get("Content-Range", "*/-1").split("/")[-1])
                    if total == offset:
                        partial.replace(target)
                        return {"name": name, "bytes": total, "status": "resumed_complete"}
                raise
            with response:
                if response.status == 206:
                    content_range = response.headers["Content-Range"]
                    if not content_range.startswith("bytes {}-".format(offset)):
                        raise RuntimeError("Unexpected resume offset for " + name)
                    expected = int(content_range.split("/")[-1])
                    mode = "ab"
                elif response.status == 200:
                    expected = int(response.headers["Content-Length"])
                    mode = "wb"  # Server ignored Range: restart this partial file safely.
                else:
                    raise RuntimeError("Unexpected HTTP status: " + str(response.status))
                with partial.open(mode) as output:
                    while True:
                        chunk = response.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
            if partial.stat().st_size != expected:
                raise RuntimeError("Incomplete transfer: " + name)
            partial.replace(target)
            return {"name": name, "bytes": expected, "status": "downloaded"}
        except Exception as error:
            if attempt == 4:
                raise
            print("Retry {} for {}: {}".format(attempt + 1, name, error), flush=True)
            time.sleep(3 * (attempt + 1))


def main():
    started = time.time()
    result = {"status": "RUNNING", "source": SOURCE, "destination": str(DEST), "files": []}
    try:
        with urllib.request.urlopen(SOURCE, timeout=90) as response:
            listing = response.read().decode("utf-8")
        index = Index()
        index.feed(listing)
        names = sorted(index.names)
        counts = Counter("train" if "-train.tfrecord-" in n else "validation" if "-val.tfrecord-" in n else "metadata" for n in names)
        if len(names) != 1158 or counts != {"train": 1024, "validation": 128, "metadata": 6}:
            raise RuntimeError("Official listing changed; refusing unexpected file set: " + repr(dict(counts)))
        DEST.mkdir(parents=True, exist_ok=True)
        print("Destination:", DEST, flush=True)
        print("Official files:", len(names), dict(counts), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(fetch, name): name for name in names}
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                result["files"].append(record)
                done = len(result["files"])
                if done % 20 == 0 or done == len(names):
                    total = sum(item["bytes"] for item in result["files"])
                    print("Progress: {}/{} files, {:.2f} GiB, {:.0f}s".format(done, len(names), total / 1024**3, time.time() - started), flush=True)
        for record in result["files"]:
            if (DEST / record["name"]).stat().st_size != record["bytes"]:
                raise RuntimeError("Final size verification failed: " + record["name"])
        result.update(status="PASS", file_count=len(names), counts=dict(counts),
                      total_bytes=sum(item["bytes"] for item in result["files"]))
        print("BRIDGEV2_DOWNLOAD_PASS", result["file_count"], result["total_bytes"], flush=True)
    except Exception as error:
        result.update(status="FAIL", error=repr(error))
        raise
    finally:
        result["elapsed_seconds"] = time.time() - started
        result["files"].sort(key=lambda item: item["name"])
        REPORT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
