"""Download only the three public Olist inputs used by the benchmark."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "6e7f3d9b614655007f94dda9063ac3d5fb14fed9"
BASE = f"https://raw.githubusercontent.com/infobarbosa/dataset-olist/{REVISION}/data"
EXPECTED = {
    "olist_orders_dataset.csv.gz": "568f79f75ada2731fe7b0757d681da42dd7fdb96d450261e472f75fed5a86183",
    "olist_order_items_dataset.csv.gz": "9f6a286ffe90cd96f44d635672eb1d9b5dcc67cd3ca57579737be55483099d41",
    "olist_customers_dataset.csv.gz": "2aa155eb4bf6f514ffb6c164575470fc19d33aa04a4bf34f8510f820a30c4813",
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, sha in EXPECTED.items():
        destination = args.output / name
        if not destination.exists():
            temp = destination.with_suffix(".part")
            try:
                with urlopen(f"{BASE}/{name}", timeout=60) as retrieved, temp.open("wb") as target:
                    while block := retrieved.read(2 ** 20):
                        target.write(block)
                if checksum(temp) != sha:
                    raise ValueError(f"downloaded data did not match the pinned digest: {name}")
                temp.replace(destination)
            finally:
                temp.unlink(missing_ok=True)
        if checksum(destination) != sha:
            raise ValueError(f"existing file does not match the pinned digest: {destination}")
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
