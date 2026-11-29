"""Download and unpack the public ESA Kelvins training data."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
URL = "https://kelvins.esa.int/media/public/competitions/collision-avoidance-challenge/train_data.zip"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR / "train_data.zip"
    print("ESA Kelvins eğitim verisi indiriliyor (yaklaşık 220 MB)...")
    request = urllib.request.Request(URL, headers={"User-Agent": "student-project/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response, archive.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"İndirme tamamlandı. SHA-256: {digest}")

    with zipfile.ZipFile(archive) as zf:
        csvs = [name for name in zf.namelist() if Path(name).name == "train_data.csv"]
        if not csvs:
            raise RuntimeError("Arşivde train_data.csv bulunamadı.")
        with zf.open(csvs[0]) as source:
            (DATA_DIR / "train_data.csv").write_bytes(source.read())
    print(f"Eğitim dosyası hazır: {DATA_DIR / 'train_data.csv'}")


if __name__ == "__main__":
    main()
