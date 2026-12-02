"""Offline structural checks; never imports project code or executes notebooks."""
import ast
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
errors = []
counts = dict(json=0, notebooks=0, python_cells=0, skipped_magic_cells=0, python=0, csv=0, credential_hits=0)
secret = re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AIza[0-9A-Za-z_-]{35}')
for path in sorted(ROOT.rglob('*')):
    if not path.is_file() or any(part in {'.git', '.venv', '__pycache__'} for part in path.relative_to(ROOT).parts):
        continue
    rel = str(path.relative_to(ROOT))
    if path.suffix not in {'.json', '.ipynb', '.py', '.csv', '.yaml', '.yml', '.txt', '.md'}:
        continue
    text = path.read_text(encoding='utf-8')
    if secret.search(text):
        counts['credential_hits'] += 1
        errors.append(f'{rel}: possible credential; inspect locally')
    try:
        if path.suffix == '.json':
            json.loads(text)
            counts['json'] += 1
        elif path.suffix == '.ipynb':
            nb = json.loads(text)
            assert nb['nbformat'] == 4 and isinstance(nb['cells'], list)
            counts['notebooks'] += 1
            for index, cell in enumerate(nb['cells']):
                assert cell['cell_type'] in {'code', 'markdown', 'raw'}
                assert isinstance(cell['source'], (str, list))
                if cell['cell_type'] != 'code':
                    continue
                source = ''.join(cell['source'])
                lines = source.splitlines()
                if any(line.lstrip().startswith('%%') for line in lines):
                    counts['skipped_magic_cells'] += 1
                    continue
                # IPython commands have no Python AST; check remaining Python only.
                python_lines = []
                shell_continuation = False
                for line in lines:
                    is_magic = line.lstrip().startswith(('!', '%', '?'))
                    if is_magic or shell_continuation:
                        shell_continuation = line.rstrip().endswith('\\')
                        python_lines.append('')
                    else:
                        python_lines.append(line)
                lines = python_lines
                try:
                    ast.parse('\n'.join(lines))
                except SyntaxError as exc:
                    errors.append(f'{rel}: cell {index}: {exc.msg} (line {exc.lineno})')
                counts['python_cells'] += 1
        elif path.suffix == '.py':
            ast.parse(text)
            counts['python'] += 1
        elif path.suffix == '.csv':
            rows = list(csv.reader(text.splitlines()))
            assert rows and rows[0], 'empty CSV'
            assert all(len(row) == len(rows[0]) for row in rows if row), 'inconsistent CSV column counts'
            counts['csv'] += 1
    except (ValueError, KeyError, TypeError, AssertionError, SyntaxError) as exc:
        errors.append(f'{rel}: {exc}')
print(json.dumps(counts, indent=2))
for error in errors:
    print(error)
print('Limitations: no runtime execution, full notebook schema validation, YAML parser, or comprehensive secret detection.')
raise SystemExit(bool(errors))
