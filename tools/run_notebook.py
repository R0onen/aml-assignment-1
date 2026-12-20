"""Execute with the current Python environment and a temporary kernel specification."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
kernel = ROOT / 'tmp/kernels/aml'
kernel.mkdir(parents=True, exist_ok=True)
(kernel / 'kernel.json').write_text(json.dumps({
    'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
    'display_name': 'AML', 'language': 'python'}))
os.environ['JUPYTER_PATH'] = str(ROOT / 'tmp')
os.environ['IPYTHONDIR'] = str(ROOT / 'tmp/ipython')
from nbclient import NotebookClient
import nbformat

notebook = nbformat.read(ROOT / 'assignment.ipynb', as_version=4)
NotebookClient(notebook, timeout=None, kernel_name='aml',
               resources={'metadata': {'path': str(ROOT)}}).execute()
notebook.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbformat.write(notebook, ROOT / 'assignment.ipynb')
print('Executed and saved assignment.ipynb.')
