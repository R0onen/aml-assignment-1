"""Append the student's personally handwritten PDF scan to the notebook export."""
import argparse
from pathlib import Path
from pypdf import PdfReader, PdfWriter

parser = argparse.ArgumentParser()
parser.add_argument('scan', type=Path, help='PDF scan of your own handwritten A1-A3 solutions')
parser.add_argument('--output', type=Path, default=Path('assignment-with-part-a.pdf'))
args = parser.parse_args()
if args.output.resolve() in [Path('assignment.pdf').resolve(), args.scan.resolve()]:
    parser.error('Output must differ from both original PDFs.')
writer = PdfWriter()
writer.append('assignment.pdf')
writer.append(args.scan)
writer.write(args.output)
expected = len(PdfReader('assignment.pdf').pages) + len(PdfReader(args.scan).pages)
assert len(PdfReader(args.output).pages) == expected
print(f'Wrote {args.output} with {expected} pages.')
