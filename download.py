"""Step 1: every IPL match, ball by ball, from Cricsheet (cricsheet.org; Open Data Commons Attribution License).

    ./venv/bin/python download.py   -> data/raw/*.csv (not committed), results/pull.json
"""
import io
import json
import ssl
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
URL = "https://cricsheet.org/downloads/ipl_csv2.zip"
CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    raw = HERE / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    blob = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 research-portfolio"}), context=CTX, timeout=300).read()
    z = zipfile.ZipFile(io.BytesIO(blob))
    z.extractall(raw)
    infos = sorted(n for n in z.namelist() if n.endswith("_info.csv"))
    meta = {"pulled": date.today().isoformat(), "url": URL, "zip_bytes": len(blob), "matches": len(infos)}
    (HERE / "results" / "pull.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
