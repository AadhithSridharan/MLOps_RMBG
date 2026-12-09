"""Quick manual check of a running API. Stdlib only.

Usage:
  local:     python scripts/try_api.py path/to/image.jpg [--url http://localhost:8000]
  Azure ML:  python scripts/try_api.py path/to/image.jpg --url <scoring_uri> --key <endpoint key>
Writes <name>_nobg.png and <name>_mask.png into samples/output/.
"""

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def predict(url: str, image: Path, output: str, key: str | None = None) -> dict:
    body = json.dumps(
        {"image_base64": base64.b64encode(image.read_bytes()).decode(), "output": output}
    ).encode()
    headers = {"Content-Type": "application/json"}
    if key:  # Azure ML endpoint: url is the full scoring URI (.../score)
        headers["Authorization"] = f"Bearer {key}"
    else:
        url = f"{url}/predict"
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--key", help="Azure ML endpoint key (then --url is the scoring URI)")
    args = p.parse_args()

    if not args.key:  # Azure ML only exposes the scoring route, not /health or /info
        print("health:", get(f"{args.url}/health"))
        print("ready: ", get(f"{args.url}/ready"))
        print("info:  ", json.dumps(get(f"{args.url}/info"), indent=2))

    out_dir = Path("samples/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind, suffix in [("rgba", "nobg"), ("mask", "mask")]:
        t0 = time.perf_counter()
        res = predict(args.url, args.image, kind, args.key)
        dest = out_dir / f"{args.image.stem}_{suffix}.png"
        dest.write_bytes(base64.b64decode(res["image_base64"]))
        total = (time.perf_counter() - t0) * 1000
        print(f"{kind}: model {res['inference_ms']} ms, round trip {total:.0f} ms -> {dest}")


if __name__ == "__main__":
    main()
