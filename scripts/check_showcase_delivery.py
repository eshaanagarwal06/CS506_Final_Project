"""Compare the local Phonetic Lab 3.1 release with HTTP-served assets."""
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import sys

ROOT = Path(__file__).resolve().parent.parent
REL = Path('results/visualizations/showcase')
ASSETS = ('index.html','lab.html','sentence-lab.html','styles.css','narrative.css','narrative.js','dashboard.js','cases.json','clip_diagnostics.json','vendor/plotly.min.js')
BASE = sys.argv[1].rstrip('/') if len(sys.argv)>1 else 'http://localhost:8000'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    if b'Phonetic Lab 3.1' not in (ROOT/REL/'index.html').read_bytes():
        raise ValueError('Local homepage is not release 3.1')
    failed=False
    for path in (Path('index.html'),*(REL/name for name in ASSETS)):
        try:
            local=digest((ROOT/path).read_bytes())
            url=f'{BASE}/{path.as_posix()}?v=3.1'
            with urlopen(Request(url,headers={'Cache-Control':'no-cache'}),timeout=20) as response:
                served=digest(response.read())
            if local!=served:
                raise ValueError('HTTP response differs from local file')
            print(f'PASS {path}: {local}')
        except Exception as exc:
            failed=True
            print(f'FAIL {path}: {exc}')
    if failed:
        sys.exit(1)
    print('PASS: release assets match over HTTP; browser interactions are a separate check.')

if __name__=='__main__':
    main()
