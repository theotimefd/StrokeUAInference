"""StrokeUA inference command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Optional


from inference import process_files

def build_parser() -> argparse.ArgumentParser:
	
	parser = argparse.ArgumentParser(
		description="Run StrokeUA inference using a configuration file.",
	)
	parser.add_argument(
		"-c",
		type=Path,
		required=True,
		help="Path to json configuration file containing input_folder, output_folder, sequence, and other settings.",
	)

	return parser
    


def main(argv: Optional[Iterable[str]] = None) -> int:
	args = build_parser().parse_args(argv)
	with args.c.open("r", encoding="utf-8") as handle:
		config = json.load(handle)
	for key, value in config.items():
		setattr(args, key, value)
	process_files(args)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
