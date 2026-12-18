"""Build the review artifacts and a separate author bundle from known files."""
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
OUT = ROOT / 'dist'
NOTES = ROOT / 'notes'
CACHE = ROOT / 'cache'
OUT.mkdir(exist_ok=True)
PREFIX = 'ICME2027-'
DOCS = ['Review.pdf', 'Reading.pdf', 'Appendix.pdf', 'Overleaf.zip', 'Supplement.zip']
USERFILES = [PREFIX + fn for fn in DOCS] + ['CMT-Title-Abstract.txt']


def archive(name, paths):
    names = [s for _, s in paths]
    assert len(set(names)) == len(names)
    dst = OUT / (PREFIX + name + '.zip')
    with ZipFile(dst.with_suffix('.part'), 'w', ZIP_DEFLATED, compresslevel=8) as z:
        for a, b in paths:
            assert a.is_file() and not a.is_symlink(), a
            z.write(a, b)
    dst.with_suffix('.part').replace(dst)
    with ZipFile(dst) as z:
        assert z.testzip() is None
    print(dst.name, dst.stat().st_size, 'bytes', len(paths), 'files', flush=True)
    return dst


def overleaf_files():
    contents = '\n'.join((PAPER / t).read_text() for t in ('main.tex', 'supplement.tex'))
    rows = re.findall(r'\\inputrows\s+([a-z0-9-]+\.tex)', contents)
    charts = re.findall(r'\\includegraphics(?:\[[^\]]+\])?\{([a-z0-9.-]+)\}', contents)
    assert len(rows) == 18 and len(charts) == 6, (rows, charts)
    names = ['main.tex', 'supplement.tex', 'refs.bib', 'ieeeconf.cls',
             'BUILD.md', 'ASSET-CREDITS.md'] + sorted(set(rows + charts))
    return [(PAPER / n, n) for n in names]


def reading_copy(src):
    folder = CACHE / 'reading'
    folder.mkdir(parents=True, exist_ok=True)
    for a, b in src:
        shutil.copyfile(a, folder / b)
    tex = folder / 'main.tex'
    t = tex.read_text()
    assert t.count(r'\maketitle') == 1
    t = t.replace(r'\maketitle', '\\maketitle\n\\nolinenumbers')
    tex.write_text(t)
    with (folder / 'build.log').open('w') as log:
        subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error',
                        'main.tex'], cwd=folder, check=True, stdout=log, stderr=log)
    shutil.copyfile(folder / 'main.pdf', OUT / (PREFIX + 'Reading.pdf'))


def public():
    for stem, output in [('main', 'Review'), ('supplement', 'Appendix')]:
        tex = (PAPER / (stem + '.tex')).read_text()
        assert not any(x in tex for x in ('MEANGAP', 'FLOORVAL', 'RESULT}', 'TODO', 'PLACEHOLDER'))
        shutil.copyfile(PAPER / (stem + '.pdf'), OUT / (PREFIX + output + '.pdf'))
    sources = overleaf_files()
    archive('Overleaf', sources)
    reading_copy(sources)
    files = [(OUT / (PREFIX + 'Appendix.pdf'), 'Supplement.pdf'),
             (ROOT / 'study/ARTIFACT.md', 'README.md')]
    files += [(p, 'study/' + p.name) for p in sorted((ROOT / 'study').iterdir())
              if p.suffix in ['.py', '.sh', '.txt', '.json']]
    omit = {'raw-draws.csv.gz', 'clear-draws.csv.gz', 'clear-counts.csv',
            'camera-draws.csv.gz', 'camera-counts.csv'}
    files += [(p, 'results/' + p.name) for p in sorted((ROOT / 'results').iterdir())
              if p.is_file() and p.name not in omit and not p.name.startswith(('pilot-', 'more-'))
              and p.suffix in {'.csv', '.gz', '.txt', '.json'}]
    assert archive('Supplement', files).stat().st_size < 20_000_000
    text = (PAPER / 'main.tex').read_text()
    abstract = text.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
    abstract = ' '.join(abstract.strip().replace(r'\%', '%').replace('--', '–').split())
    title = next(x for x in text.splitlines() if x.startswith(r'\title{'))
    title = title[7:-1].replace(r'\texorpdfstring{\\}{ }', ' ')
    assert '\\' not in title + abstract and 100 <= len(abstract.split()) <= 150
    (OUT / 'CMT-Title-Abstract.txt').write_text(f'{title}\n\n{abstract}\n')
    print(title, len(abstract.split()), 'abstract words')


def hashes(names, base):
    return ''.join(f'{hashlib.sha256((base/name).read_bytes()).hexdigest()}  {name}\n'
                   for name in sorted(names))


def author():
    items = USERFILES + [PREFIX + 'Changes-zh.pdf']
    index = CACHE / 'bundle-hashes.txt'
    index.write_text(hashes(items, OUT))
    files = [(OUT / f, 'dist/' + f) for f in items]
    files += [(ROOT / 'README.md', 'README.md'), (index, 'dist/SHA256SUMS')]
    for name in ['award-models.md', 'format.md', 'reviewer-response.zh.md',
                 'reproduction.json', 'checks.json', 'checks-start.md', 'revision-design.md']:
        files.append((NOTES / name, 'notes/' + name))
    archive('All', files)
    (OUT / 'SHA256SUMS').write_text(hashes(items + [PREFIX + 'All.zip'], OUT))


if __name__ == '__main__':
    if '--author' in sys.argv:
        author()
    else:
        public()
