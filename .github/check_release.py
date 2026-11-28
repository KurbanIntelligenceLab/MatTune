"""Reject private publication artifacts and model binaries from the public tree."""
import ast
from pathlib import Path
import subprocess

FORBIDDEN = {'.tex', '.bib', '.cls', '.sty', '.pdf', '.svg', '.png', '.jpg', '.jpeg', '.pt', '.pth', '.ckpt', '.safetensors', '.tgz', '.zip'}
paths = subprocess.check_output(['git', 'ls-files'], text=True).splitlines()
for name in paths:
    path = Path(name)
    assert path.parts[0] not in {'development', 'paper'}, name
    assert path.suffix.lower() not in FORBIDDEN, name
    assert not {'figures', 'tables'} & set(path.parts), name
    if name.startswith('results/'):
        assert name.endswith(('.json', '.json.gz')), name
    if path.suffix == '.py':
        assert not path.stem.lower().startswith(('figure', 'table', 'plot')), name
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules = [alias.name.split('.')[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [(node.module or '').split('.')[0]]
            else:
                continue
            assert not set(modules) & {'matplotlib', 'reportlab', 'docx'}, name
print('Public release boundary passed: code, configuration, documentation and JSON evidence only.')
