"""Read-only replay of the released experimental record."""

import csv
from hashlib import file_digest
from pathlib import Path
import re

RESULTS = Path(__file__).resolve().parents[1] / "results"


def require(ok, message):
    """Evidence checks are active under optimized Python too."""
    if not ok:
        raise ValueError(message)


def verify(folder=RESULTS):
    manifest = folder / "SHA256SUMS"
    require(not folder.is_symlink() and not manifest.is_symlink(), "indirect result path")
    seen = set()
    for entry in manifest.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-z_]+\.csv)", entry)
        require(match, f"malformed manifest line {entry!r}")
        expected, name = match.groups()
        path = folder / name
        require(name not in seen and path.is_file() and not path.is_symlink(), name)
        with path.open("rb") as data:
            require(file_digest(data, "sha256").hexdigest() == expected, f"checksum {name}")
        seen.add(name)
    require(seen and seen == {p.name for p in folder.glob("*.csv")}, "unexpected data files")
    return len(seen)


def rows(name):
    require(re.fullmatch("[a-z_]+", name), "unknown table")
    with (RESULTS / f"{name}.csv").open(newline="", encoding="ascii") as data:
        reader = csv.DictReader(data, strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), name)
        for item in reader:
            require(
                None not in item and None not in item.values(), f"{name}, row {reader.line_num}"
            )
            yield item


def index(name, *keys):
    table = {}
    for row in rows(name):
        k = tuple(row[key] for key in keys)
        require(k not in table, f"duplicate {name} record {k}")
        table[k] = row
    return table
