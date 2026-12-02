#!/usr/bin/env python3
"""
Convert ALDRA CSV batches into JSON Lines (JSONL).

Example:
    python convert_csv_to_json.py

By default, every data/raw/batch_*.csv file is converted to a sibling
data/raw/batch_*.jsonl file. Original CSV files are never modified.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from config import (
    DATASET_COLUMNS,
    DOMAINS,
    RAW_DATA_DIR,
    VALID_DIFFICULTIES,
)


def convert_one_file(csv_path: Path, overwrite: bool = False) -> tuple[Path, int]:
    """Convert one CSV file into JSONL, validating its rows and header."""

    jsonl_path = csv_path.with_suffix(".jsonl")

    if jsonl_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {jsonl_path}. "
            "Use --overwrite to replace it."
        )

    temporary_path = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    record_count = 0
    seen_ids = set()
    seen_queries = set()

    try:
        with csv_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as csv_file:
            reader = csv.DictReader(csv_file)

            if reader.fieldnames is None:
                raise ValueError(f"{csv_path} is empty or has no CSV header.")

            actual_headers = [header.strip() for header in reader.fieldnames]
            reader.fieldnames = actual_headers
            if actual_headers != DATASET_COLUMNS:
                raise ValueError(
                    f"Invalid CSV header in {csv_path}.\n"
                    f"Expected: {DATASET_COLUMNS}\n"
                    f"Found:    {actual_headers}"
                )

            with temporary_path.open("w", encoding="utf-8", newline="\n") as jsonl_file:
                for row_number, row in enumerate(reader, start=2):
                    if None in row:
                        raise ValueError(
                            f"Extra CSV fields in {csv_path}, row {row_number}."
                        )

                    record = {}
                    for column in DATASET_COLUMNS:
                        value = row.get(column)
                        if value is None:
                            raise ValueError(
                                f"Missing value for '{column}' in "
                                f"{csv_path}, row {row_number}."
                            )

                        value = value.strip()
                        if not value:
                            raise ValueError(
                                f"Empty '{column}' in {csv_path}, "
                                f"row {row_number}."
                            )

                        record[column] = value

                    if record["domain"] not in DOMAINS:
                        raise ValueError(
                            f"Invalid domain {record['domain']!r} in "
                            f"{csv_path}, row {row_number}."
                        )

                    if record["difficulty"] not in VALID_DIFFICULTIES:
                        raise ValueError(
                            f"Invalid difficulty {record['difficulty']!r} "
                            f"in {csv_path}, row {row_number}."
                        )

                    sample_id = record["sample_id"]
                    normalized_query = record["query"].casefold()

                    if sample_id in seen_ids:
                        raise ValueError(
                            f"Duplicate sample_id {sample_id!r} "
                            f"in {csv_path}."
                        )

                    if normalized_query in seen_queries:
                        raise ValueError(
                            f"Duplicate query in {csv_path}, row {row_number}: "
                            f"{record['query']!r}"
                        )

                    seen_ids.add(sample_id)
                    seen_queries.add(normalized_query)

                    jsonl_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    record_count += 1

        if record_count == 0:
            raise ValueError(f"No data records found in {csv_path}.")

        # Replace the destination only after the entire CSV was converted.
        os.replace(temporary_path, jsonl_path)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    return jsonl_path, record_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert ALDRA CSV batch files into JSONL files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help=f"Directory containing CSV batches (default: {RAW_DATA_DIR}).",
    )
    parser.add_argument(
        "--pattern",
        default="batch_*.csv",
        help="CSV filename pattern (default: batch_*.csv).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace matching JSONL output files if they already exist.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        print(f"Error: input directory does not exist: {input_dir}", file=sys.stderr)
        return 1

    csv_files = sorted(input_dir.glob(args.pattern))
    if not csv_files:
        print(
            f"No CSV files matching {args.pattern!r} found in {input_dir}.",
            file=sys.stderr,
        )
        return 1

    total_records = 0

    try:
        for csv_path in csv_files:
            jsonl_path, count = convert_one_file(
                csv_path,
                overwrite=args.overwrite,
            )
            total_records += count
            print(f"Converted {csv_path.name} -> {jsonl_path.name}: {count} records")

    except (OSError, csv.Error, ValueError, FileExistsError) as error:
        print(f"Conversion failed: {error}", file=sys.stderr)
        return 1

    print(
        f"\nConversion completed: {len(csv_files)} file(s), "
        f"{total_records} total records."
    )
    print("Original CSV files were preserved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
