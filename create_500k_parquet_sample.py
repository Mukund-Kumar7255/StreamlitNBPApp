import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "CustomerDataWithBusinessRules"
DEFAULT_OUTPUT_DIR = BASE_DIR / "CustomerDataWithBusinessRules_10k"


def create_sample(input_path: Path, output_dir: Path, row_limit: int) -> tuple[Path, int]:
    if row_limit <= 0:
        raise ValueError("--rows must be greater than zero.")
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    dataset = ds.dataset(str(input_path), format="parquet")
    scanner = dataset.scanner(batch_size=64_000, use_threads=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "part-00000.parquet"
    rows_written = 0
    writer = None

    try:
        for batch in scanner.to_batches():
            rows_to_write = min(batch.num_rows, row_limit - rows_written)
            if rows_to_write:
                if writer is None:
                    writer = pq.ParquetWriter(
                        str(output_file),
                        schema=dataset.schema,
                        compression="snappy",
                    )
                table = pa.Table.from_batches([batch.slice(0, rows_to_write)])
                writer.write_table(table)
                rows_written += rows_to_write

            if rows_written >= row_limit:
                break
    finally:
        if writer is not None:
            writer.close()

    if rows_written == 0:
        raise ValueError(f"No rows found in input dataset: {input_path}")

    return output_file, rows_written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream up to 50,000 rows into a separate Parquet dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rows", type=int, default=50_000)
    args = parser.parse_args()

    output_file, rows_written = create_sample(
        args.input,
        args.output_dir,
        args.rows,
    )
    print(f"Wrote {rows_written:,} rows to {output_file}")
    print(f"Output size: {output_file.stat().st_size / (1024 * 1024):.2f} MiB")
    if rows_written < args.rows:
        print(f"Note: input contained fewer than {args.rows:,} rows.")


if __name__ == "__main__":
    main()
