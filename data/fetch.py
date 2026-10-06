import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MODEL_URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
INPUTS = [
    (
        "baseline.parquet",
        "https://huggingface.co/datasets/reasoning-degeneration-dev/wmc-sft-baseline-v2/resolve/519192e1f05610253a2301a2a1cc6bc1ecbbb25b/data/train-00000-of-00001.parquet",
        "303f34972b763064c562bcac13947c5976fdc18ea2757d4d20a8fccd273e5dc9",
    ),
    (
        "tokenizer.json",
        MODEL_URL + "tokenizer.json",
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(name, url, expected=None):
    dest = DATA / name
    if dest.is_file() and (expected is None or digest(dest) == expected):
        return
    if os.environ.get("PREFIX_AUDITS_OFFLINE", "1") != "0":
        raise FileNotFoundError(
            f"Missing or mismatched local input: {dest}. See the reproduction instructions."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with (
                urllib.request.urlopen(url, timeout=90) as stream,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(stream, out, 1024 * 1024)
            if expected and digest(tmp) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            tmp.replace(dest)
            print(f"{name} ready", flush=True)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true")
    args = parser.parse_args()
    for item in INPUTS:
        fetch(*item)
    if args.model:
        files = json.loads((DATA.parent / "configs" / "model_files.json").read_text())[
            "qwen"
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [
                pool.submit(fetch, "model/" + name, MODEL_URL + name, digest)
                for name, digest in files.items()
            ]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
