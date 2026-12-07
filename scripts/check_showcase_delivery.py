"""Verify that the expected showcase build is on disk and served via HTTP."""
from pathlib import Path
from urllib.request import urlopen, Request
import hashlib
import sys

ROOT = Path(__file__).resolve().parent.parent
REL = Path("results/visualizations/showcase")
EXPECTED = {'index.html': 'ed5b5572686a8e4e784ebdb2b0cc539ef07c7568707ac6d4ff4aed6098b77d2d', 'styles.css': '79386eabe66b189adef71c83d3b20b6fa2736b7ff217e45b0158784fadf79e4d', 'dashboard.js': 'bf125a6b68d97ee75e015df2f756869764b5a33034151d9365b24ca32f5f0ce4'}
BASE = sys.argv[1].rstrip("/") if len(sys.argv)>1 else "http://localhost:8000"
failed = False
for name, expected in EXPECTED.items():
    path = ROOT / REL / name
    try:
        local = hashlib.sha256(path.read_bytes()).hexdigest()
        if local != expected:
            raise ValueError("local file does not match release 1.0")
        print(f"PASS local {name}")
        url = f"{BASE}/{REL.as_posix()}/{name}?v=1.0-release"
        with urlopen(Request(url, headers={"Cache-Control": "no-cache"}), timeout=10) as response:
            served = hashlib.sha256(response.read()).hexdigest()
        if served != expected:
            raise ValueError("HTTP response does not match local build")
        print(f"PASS served {name}")
    except Exception as exc:
        failed = True
        print(f"FAIL {name}: {exc}")
if failed:
    sys.exit(1)
print("PASS: Release 1.0 files match locally and over HTTP. Browser rendering not tested.")
