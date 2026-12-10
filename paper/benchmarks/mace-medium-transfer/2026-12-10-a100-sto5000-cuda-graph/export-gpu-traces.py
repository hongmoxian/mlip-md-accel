"""Export the GPU event tables used by summarize-profiles.py for publication."""

import argparse
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import tempfile


EVENT_TABLES = (
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_RUNTIME",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
)
STRING_COLUMNS = {"demangledName", "shortName", "mangledName", "nameId"}
CREDENTIAL_PATTERN = re.compile(
    rb"sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|"
    rb"github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def export_trace(source_path, destination_path):
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Source and destination paths must differ")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(source_path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        schemas = dict(source.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table'"
        ))
        tables = [name for name in EVENT_TABLES if name in schemas]
        tables.extend(sorted(name for name in schemas if name.startswith("ENUM_")))
        for name in ["StringIds", *tables]:
            if re.fullmatch(r"[A-Za-z0-9_]+", name) is None:
                raise ValueError("Unsupported table identifier")

        with tempfile.TemporaryDirectory(
            prefix="gpu-trace-", dir=destination_path.parent
        ) as temporary_directory:
            temporary_path = Path(temporary_directory) / "trace.sqlite"
            string_ids = set()
            with closing(sqlite3.connect(temporary_path)) as target:
                target.execute(schemas["StringIds"])
                for name in tables:
                    target.execute(schemas[name])
                    cursor = source.execute(f'SELECT * FROM "{name}"')
                    columns = [column[0] for column in cursor.description]
                    rows = cursor.fetchall()
                    placeholders = ", ".join("?" for _ in columns)
                    target.executemany(
                        f'INSERT INTO "{name}" VALUES ({placeholders})', rows
                    )
                    reference_columns = [
                        index for index, column in enumerate(columns)
                        if column in STRING_COLUMNS
                    ]
                    for row in rows:
                        string_ids.update(row[index] for index in reference_columns)

                strings = [
                    row for row in source.execute("SELECT id, value FROM StringIds")
                    if row[0] in string_ids
                ]
                target.executemany("INSERT INTO StringIds VALUES (?, ?)", strings)
                target.commit()
                if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("Exported SQLite integrity check failed")
            if CREDENTIAL_PATTERN.search(temporary_path.read_bytes()):
                raise ValueError("Credential pattern detected in exported trace")
            os.replace(temporary_path, destination_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("destination_root", type=Path)
    arguments = parser.parse_args()
    sources = sorted(arguments.source_root.glob("prof-*/trace.sqlite"))
    if not sources:
        raise ValueError("No profiler traces found in source_root")
    for source in sources:
        destination = arguments.destination_root / source.parent.name / source.name
        export_trace(source, destination)
        print("Exported", source.parent.name)


if __name__ == "__main__":
    main()
