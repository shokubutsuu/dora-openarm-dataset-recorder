"""Bounded state buffers, staged on disk until an episode is committed."""

import os

import pyarrow as pa
import pyarrow.parquet as pq


class StateSpool:
    """Keep at most one batch of owned numeric samples per state stream."""

    BATCH_ROWS = 512

    def __init__(self, directory, schema):
        """Initialize a stream without retaining any transport buffers."""
        self.directory = directory
        self.schema = schema
        self.rows = []
        self.batches = 0

    def append(self, row):
        """Stage an already-owned row and flush full batches."""
        self.rows.append(row)
        if len(self.rows) >= self.BATCH_ROWS:
            self.flush()

    def flush(self):
        """Write pending rows; retain them if the write fails."""
        if not self.rows:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{self.batches}.parquet"
        temporary = target.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(self.rows, schema=self.schema), temporary)
        os.replace(temporary, target)
        self.batches += 1
        self.rows.clear()

    def write_to(self, output_path):
        """Assemble the existing dataset format one batch at a time.

        Keep staged batches until dataset metadata commits, so a failed finish
        can be retried, including after more samples have arrived.
        """
        self.flush()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(".tmp")
        with pq.ParquetWriter(temporary, self.schema) as writer:
            for index in range(self.batches):
                with pq.ParquetFile(self.directory / f"{index}.parquet") as batch:
                    writer.write_table(batch.read(use_threads=False))
        os.replace(temporary, output_path)
