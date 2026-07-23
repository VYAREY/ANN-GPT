import subprocess
import os
from pathlib import Path

CALIBRE_PATH = r"C:\Program Files\Calibre2\ebook-convert.exe"

books_dir = Path("books")
output_dir = Path("books_txt")
output_dir.mkdir(exist_ok=True)

for book_file in books_dir.glob("*"):
    if book_file.suffix.lower() in (".epub", ".pdf", ".fb2", ".mobi", ".azw3"):
        out_path = output_dir / (book_file.stem + ".txt")
        subprocess.run([CALIBRE_PATH, str(book_file), str(out_path)], check=True)
        print(f"Готово: {book_file.name} -> {out_path.name}")