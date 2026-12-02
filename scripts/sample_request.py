"""Send one real engine's history from the C-MAPSS files to a running PrognosX API.

    python scripts/sample_request.py --variant FD001 --engine 24
    python scripts/sample_request.py --variant FD001 --engine 24 --cycles 100 --explain
    python scripts/sample_request.py --variant FD001 --engine 24 --endpoint /predict/failure --print-only > body.json

Uses only the standard library for the HTTP call (no extra packages needed).
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ingestion import DataIngestion  # noqa: E402
from src.entity.config_entity import DataIngestionConfig  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="FD001")
    p.add_argument("--engine", type=int, default=1)
    p.add_argument("--split", choices=["test", "train"], default="test")
    p.add_argument("--cycles", type=int, default=None, help="only send the first N cycles")
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--endpoint", default="/predict")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--print-only", action="store_true", help="print the JSON body instead of sending it")
    a = p.parse_args()

    ing = DataIngestion(DataIngestionConfig(a.variant.upper()))
    frame = ing.load_test() if a.split == "test" else ing.load_train()
    hist = frame[frame.unit_number == a.engine].drop(columns="unit_number")
    if a.cycles:
        hist = hist[hist.time_in_cycles <= a.cycles]
    if hist.empty:
        print(f"Engine {a.engine} not found.", file=sys.stderr)
        return 2
    body = {"machine_id": f"{a.variant}-engine-{a.engine}", "variant": a.variant.upper(),
            "readings": hist.to_dict("records"), "explain": a.explain}
    if a.print_only:
        print(json.dumps(body))
        return 0

    req = urllib.request.Request(a.url + a.endpoint, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            print(json.dumps(json.load(resp), indent=2))
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode()}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Cannot reach {a.url}: {exc.reason}. Is the API running?", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
