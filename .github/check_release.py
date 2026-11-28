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
    if name.startswith('results/') and name != 'results/README.md':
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

# A wheel/source archive must satisfy the same exclusion boundary.
import argparse
import hashlib
import json
import tarfile
import zipfile
parser = argparse.ArgumentParser()
parser.add_argument("--dist", type=Path)
args = parser.parse_args()
if args.dist:
    for archive in args.dist.iterdir():
        if archive.suffix == ".whl":
            with zipfile.ZipFile(archive) as stream:
                names = stream.namelist()
        elif archive.name.endswith(".tar.gz"):
            with tarfile.open(archive) as stream:
                names = stream.getnames()
                manifests = [n for n in names if n.endswith("/results/manifest.json")]
                assert len(manifests) == 1, "Source archive requires one result manifest"
                prefix = manifests[0].removesuffix("manifest.json")
                manifest = json.load(stream.extractfile(manifests[0]))
                for entry in manifest["records"]:
                    assert hashlib.sha256(stream.extractfile(prefix + entry["file"]).read()).hexdigest() == entry["sha256"], entry["file"]
        else:
            continue
        for name in names:
            path = Path(name)
            assert path.suffix.lower() not in FORBIDDEN, (archive.name, name)
            assert not {"development", "paper", "figures", "tables"} & set(path.parts), (archive.name, name)
            if path.suffix == ".py":
                assert not path.stem.lower().startswith(("figure", "table", "plot")), name
    print("Built distribution exclusion checks passed.")
