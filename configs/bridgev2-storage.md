# BridgeV2 storage

The user confirmed that SI630 scratch may be used for this dataset.

- Data root: `/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets`
- TFDS dataset directory: `bridge_orig/1.0.0`
- Source: `https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/`
- Expected files: 1,024 train shards, 128 validation shards, 6 JSON metadata files.
- Download job: `65272600`, CPU only, charged to `cse595f26_class`.
- Log: `logs/bridgev2-download-65272600.log`
- Final verification report: `logs/bridgev2-download-result.json`

Download completed successfully: **1,158 files, 132,486,962,796 bytes
(123.39 GiB / 132.49 GB)**. All files passed byte-size checks. Transfer and
verification took approximately 23 minutes 27 seconds.
`scripts/env.sh` now defaults `PRISMATIC_DATA_ROOT` to the data root above,
while respecting any explicitly set override.

Downloads use four threads and `.part` files for resume. Final files are checked
against the HTTP Content-Length / Content-Range size, then checked again after all
downloads complete. The source listing does not supply a separate checksum manifest;
this is a file count and byte-size verification, not an independent checksum check.

To resume an interrupted download, submit the same finite batch job:

```bash
cd /home/bcsu/cs595final/salt
sbatch --wait scripts/download_bridgev2.sbatch
```

Existing final files are checked against the source size and skipped if complete.
Do not run concurrent copies of this downloader against the same destination.
Scratch is temporary, is not backed up, and inactive data is subject to the
cluster's 60-day purge policy.
