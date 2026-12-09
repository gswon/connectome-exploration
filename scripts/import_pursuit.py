"""Extract LC10a responses from Hindmarsh Sten et al., Figure 2d."""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

DIGEST = "eb3c07651e7e622ff587783b06fccefb6d87d06cab4e9744f76392a6f50314cb"


def extract(book, output):
    if hashlib.sha256(book.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Figure 2 source workbook")
    with ZipFile(book) as z:
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet2.xml"))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["fly", "seconds", "moving_dff", "courtship_dff"])
        for row in sheet.findall(".//{*}row")[3:]:
            cols = {re.sub(r"\d+", "", c.get("r")): c.findtext("{*}v") for c in row}
            if cols.get("A") is None:
                continue
            if cols.get("I") not in (None, cols["A"]):
                raise ValueError("Different cycle grids")
            for fly, (moving, court) in enumerate(zip("JKLMNO", "BCDEFG"), 1):
                writer.writerow([fly, cols["A"], cols[moving], cols[court]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workbook", type=Path)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    extract(args.workbook, args.csv)
