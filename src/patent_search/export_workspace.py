"""Legacy local workspace transfer; requires archived pilot files, not a public-release exporter."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT_FILES = ['run-patent.ps1', 'setup-patent.cmd', 'setup-patent.py', 'run-patent.cmd',
              'launch-patent.py', 'PATENT-LAPTOP-README.txt']
DIRECTORIES = ['src', 'data/patent_search_pilot',
               'data/patent_search_dev', 'data/patent_search_benchmark_v01',
               'runs/patent_experiment_v01', 'docs/patent_search_results_v01']


def build(root, output):
    if output.exists():
        raise ValueError('Use a new ZIP filename')
    relative_files = list(ROOT_FILES) + ['docs/initial_project_plan.md']
    for directory in DIRECTORIES:
        base = root / directory
        if not base.is_dir():
            raise ValueError(f'Missing required directory: {directory}')
        relative_files += [p.relative_to(root).as_posix() for p in base.rglob('*')
                           if p.is_file() and '__pycache__' not in p.parts
                           and p.suffix in ('.py', '.md', '.txt', '.json', '.jsonl', '.csv', '.html')]
    relative_files = sorted(set(relative_files))
    manifest = {'package': 'patent-search-laptop', 'created_date': '2026-11-30',
                'source': 'patent-only explicit allowlist; raw ZIPs and credentials excluded',
                'files': {}}
    for relative in relative_files:
        content = (root / relative).read_bytes()
        manifest['files'][relative] = {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'w', ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in relative_files:
            archive.write(root / relative, 'patent-search-laptop/' + relative)
        archive.writestr('patent-search-laptop/transfer-manifest.json',
                         json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC validation failed')
        for relative, expected in manifest['files'].items():
            data = archive.read('patent-search-laptop/' + relative)
            assert hashlib.sha256(data).hexdigest() == expected['sha256']
            if relative.endswith('.py'):
                compile(data.decode('utf-8-sig'), relative, 'exec')
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256.txt').write_text(digest + '  ' + output.name + '\n', encoding='utf-8')
    print(json.dumps({'zip': str(output.resolve()), 'files': len(relative_files) + 1,
                      'bytes': output.stat().st_size, 'sha256': digest}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('exports/patent-search-workspace.zip'))
    args = parser.parse_args()
    build(Path(__file__).resolve().parents[2], args.output.resolve())
