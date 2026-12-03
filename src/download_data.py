# -*- coding: utf-8 -*-
"""Загрузка датасета Online Shoppers Purchasing Intention (UCI).

Запуск из корня проекта:
    python src/download_data.py
"""
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

URL = ("https://archive.ics.uci.edu/static/public/468/"
       "online+shoppers+purchasing+intention+dataset.zip")
TARGET = Path("data/online_shoppers_intention.csv")


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print("Скачиваю датасет с UCI...")
    with urlopen(URL, timeout=120) as resp:
        zf = zipfile.ZipFile(io.BytesIO(resp.read()))
    csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
    TARGET.write_bytes(zf.read(csv_name))
    print(f"Готово: {TARGET} ({TARGET.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
