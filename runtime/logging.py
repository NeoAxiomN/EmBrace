# runtime/logging.py

from pathlib import Path
from typing import TextIO
import sys


class TeeStream:
    def __init__(self, original: TextIO, log_file: TextIO):
        self.original = original
        self.log_file = log_file
        self._log_line = ""

    def write(self, value: str):
        self.original.write(value)
        self._write_log(value)

        return len(value)

    def flush(self):
        self.original.flush()
        self.log_file.flush()

    def finish(self):
        if self._log_line:
            self.log_file.write(self._log_line + "\n")
            self._log_line = ""

        self.log_file.flush()

    def _write_log(self, value: str):
        for carriage_index, carriage_part in enumerate(value.split("\r")):
            if carriage_index:
                self._log_line = ""

            lines = carriage_part.split("\n")

            for line_index, line in enumerate(lines):
                self._log_line += line

                if line_index < len(lines) - 1:
                    self.log_file.write(self._log_line + "\n")
                    self._log_line = ""

        self.log_file.flush()

    def isatty(self):
        return self.original.isatty()

    def fileno(self):
        return self.original.fileno()

    def __getattr__(self, name):
        return getattr(self.original, name)


class TerminalLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.file = None
        self.stdout = None
        self.stderr = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a", encoding="utf-8", buffering=1)
        self.stdout = TeeStream(sys.stdout, self.file)
        self.stderr = TeeStream(sys.stderr, self.file)
        sys.stdout = self.stdout
        sys.stderr = self.stderr

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.stdout is not None:
            self.stdout.finish()

        if self.stderr is not None:
            self.stderr.finish()

        if self.stdout is not None:
            sys.stdout = self.stdout.original

        if self.stderr is not None:
            sys.stderr = self.stderr.original

        if self.file is not None:
            self.file.flush()
            self.file.close()
