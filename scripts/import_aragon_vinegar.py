"""Extract the published per-fly means from Aragon et al. Figure 6 source data 1."""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

DIGEST = "fe91f0b1b7902c8a86f9713dfa2aa6e6e58abcd53d37c6c9c67400d95d88b0cb"


def extract(book, output):
    if hashlib.sha256(book.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected Figure 6 data1 v3 workbook (see docs/VINEGAR.md)")
    with ZipFile(book) as archive, output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fly", "seconds", "gamma5", "gamma4", "gamma3", "gamma2"])
        # In sheets fly1..fly3, O:U contains the authors' bilateral, three-trial means.
        for fly in (1, 2, 3):
            sheet = ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{fly}.xml"))
            samples = []
            for row in sheet.findall(".//{*}row")[1:]:
                values = {re.sub(r"\d+", "", c.get("r")): c.findtext("{*}v") for c in row}
                if values.get("O") and values.get("U"):
                    samples.append([float(values[col]) for col in "OUPQRS"])
            onset = next(t for t, on, *_ in samples if on)
            for t, on, *rois in samples:
                seconds = round(t - onset, 6)
                if -2 <= seconds <= 6:
                    if bool(on) != (0 <= seconds < 3):
                        raise ValueError("Unexpected published stimulus timing")
                    writer.writerow([fly, seconds, *rois])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    extract(args.workbook, args.csv)
