"""List ZIP contents and preview a few lines of text without extracting files."""
import argparse
from pathlib import Path
from zipfile import ZipFile

parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path)
args = parser.parse_args()
if not args.archive.is_file():
    parser.error(f"Archive not found: {args.archive}")

with ZipFile(args.archive) as archive:
    files = [item for item in archive.infolist() if not item.is_dir()]
    print(f"Files: {len(files)}")
    for item in files[:50]:
        print(f"{item.filename} ({item.file_size:,} bytes)")
    if len(files) > 50:
        print("... additional files omitted ...")
    text_files = [item for item in files
                  if Path(item.filename).suffix.lower() in (".csv", ".txt", ".tsv", ".json")]
    for item in text_files[:3]:
        print(f"\n--- {item.filename} (first 800 bytes) ---")
        with archive.open(item) as stream:
            print(stream.read(800).decode("utf-8", errors="replace"))
