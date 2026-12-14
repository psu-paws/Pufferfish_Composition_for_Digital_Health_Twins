"""Download the NHANES 2017-Mar 2020 pre-pandemic (P_*) files used for the a(b) analysis."""

import argparse
import datetime as dt
import hashlib
import json
import os
import urllib.request

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.xpt"
FILES = ["P_DEMO", "P_BMX", "P_BPXO", "P_TCHOL", "P_HDL", "P_TRIGLY", "P_GHB", "P_GLU", "P_DIQ"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(out_dir: str, force: bool = False) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    for name in FILES:
        path = os.path.join(out_dir, f"{name}.xpt")
        url = BASE_URL.format(name=name)
        if force or not os.path.isfile(path):
            urllib.request.urlretrieve(url, path)
        with open(path, "rb") as f:
            if not f.read(6) == b"HEADER":
                raise RuntimeError(f"{path} is not a SAS XPORT file (got an HTML page?)")
        manifest[name] = {
            "url": url,
            "sha256": sha256(path),
            "bytes": os.path.getsize(path),
            "recorded": dt.date.today().isoformat(),
        }
    with open(os.path.join(out_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/raw")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for k, v in download(args.out_dir, args.force).items():
        print(k, v["bytes"], v["sha256"][:12])
