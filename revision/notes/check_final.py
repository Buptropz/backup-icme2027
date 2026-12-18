"""Rebuild each review ZIP in isolation and check it against the shipped paper."""
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'dist'
CACHE = ROOT / 'cache'
PAPER = ROOT / 'paper'
PREFIX = 'ICME2027-'
BLOCK = [b'/home/', b'saining', b'/users/', b'file://', b'which shots came first']
report = {}


def tool(*args):
    return subprocess.check_output(args, text=True)


def run(where, log, *commands):
    env = dict(os.environ, PYTHON=sys.executable, MPLBACKEND='Agg', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    with (where / log).open('w') as f:
        for command in commands:
            subprocess.run(command, cwd=where, env=env, stdout=f, stderr=f, check=True)


def class_hash(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        '77950d4bb10945d218da497a94db5c880545ee5f0d9358f1cf0fbeac2d74ddc8')


def check_log(log):
    text = log.read_text(errors='replace')
    for marker in ['Overfull', 'Underfull', 'undefined', 'multiply defined',
                   'LaTeX Warning:', 'Package hyperref Warning:', 'LaTeX Error:']:
        assert marker.lower() not in text.lower(), (log, marker)


def inspect_pdf(file, pages, title, linenumbers):
    info = tool('pdfinfo', file)
    text = tool('pdftotext', '-layout', file, '-')
    fonts = tool('pdffonts', file).splitlines()[2:]
    assert int(re.search(r'Pages:\s+(\d+)', info)[1]) == pages
    assert re.search(r'Author:\s+Author names withheld for review', info)
    assert re.search(r'Title:\s+' + re.escape(title) + '\n', info)
    assert '612 x 792 pts (letter)' in info and re.search('Encrypted: +no', info)
    assert re.search('JavaScript: +no', info)
    assert 'Anonymous ICME Submission' in text and 'OpenAI Codex' in text
    record = (text + info).encode().lower()
    assert not any(t in record for t in BLOCK + [b'??', b'todo', b'meangap', b'floorval', b'placeholder'])
    assert fonts and all(re.search(r'\byes\s+yes\s+\w+\s+\d+\s+\d+$', f) and 'Type 3' not in f
                         for f in fonts)
    tree = ET.fromstring(subprocess.check_output(['pdftotext', '-bbox', file, '-']))
    body, lines = [], []
    for idx, page in enumerate(tree.findall('.//{*}page')):
        assert float(page.get('width')) == 612 and float(page.get('height')) == 792
        for word in page.findall('.//{*}word'):
            l, r = float(word.get('xMin')), float(word.get('xMax'))
            if r < 48 or l > 564:
                lines.append(int(word.text))
            else:
                body.append((idx, word.text))
    assert bool(lines) == linenumbers
    assert sorted(lines) == list(range(1, len(lines) + 1))
    report[file.name] = dict(pages=pages, embedded_fonts=len(fonts), paper='US Letter',
                             line_numbers=len(lines), anonymous=True, title=title)
    return collections.Counter(body)


def zip_contents(name, folder):
    file = OUT / (PREFIX + name + '.zip')
    with ZipFile(file) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        for member in z.namelist():
            assert not Path(member).is_absolute() and '..' not in Path(member).parts
            assert not member.startswith('.') and '/.' not in member
            raw = z.read(member)
            if member.endswith('.gz'):
                raw = gzip.decompress(raw)
            assert all(key not in raw.lower() for key in BLOCK), member
            if member.endswith(('.pdf', '.jpg')):
                assert (PAPER / member).exists() or member == 'Supplement.pdf'
        z.extractall(folder)
        report[file.name] = dict(entries=len(z.namelist()), bytes=file.stat().st_size,
                                 integrity=True, local_identifiers_absent=True)
    assert file.stat().st_size < 20_000_000


def compare_text(a, b):
    assert tool('pdftotext', '-layout', a, '-') == tool('pdftotext', '-layout', b, '-'), (a, b)


def verify():
    cmt = (OUT / 'CMT-Title-Abstract.txt').read_text().strip()
    title, abstract = cmt.split('\n\n')
    assert 100 <= len(abstract.split()) <= 150
    assert not any(c in cmt for c in ['\\', '{', '}', '$', '??'])
    report['abstract_words'] = len(abstract.split())
    body = inspect_pdf(OUT / (PREFIX + 'Review.pdf'), 6, title, True)
    reading = inspect_pdf(OUT / (PREFIX + 'Reading.pdf'), 6, title, False)
    assert body == reading, (body - reading, reading - body)
    report['reading_copy_same_words_per_page'] = True
    inspect_pdf(OUT / (PREFIX + 'Appendix.pdf'), 5, 'Supplement to ' + title, True)
    class_hash(PAPER / 'ieeeconf.cls')
    check_log(CACHE / 'reading/main.log')
    tmp = Path(tempfile.mkdtemp(dir=CACHE, prefix='verify-'))
    print('Clean extraction', tmp.name, flush=True)
    tex, artifact = tmp / 'tex', tmp / 'artifact'
    zip_contents('Overleaf', tex)
    zip_contents('Supplement', artifact)
    assert (artifact / 'Supplement.pdf').read_bytes() == (PAPER / 'supplement.pdf').read_bytes()
    class_hash(tex / 'ieeeconf.cls')
    for stem in ['main', 'supplement']:
        run(tex, stem + '-build.txt', ['latexmk', '-pdf', '-interaction=nonstopmode',
                                     '-halt-on-error', stem + '.tex'])
        compare_text(tex / (stem + '.pdf'), PAPER / (stem + '.pdf'))
        check_log(tex / (stem + '.log'))
        check_log(PAPER / (stem + '.log'))
    report['clean_latex_builds_match'] = True
    run(artifact, 'test-output.txt', [sys.executable, 'study/test_checks.py', '-v'],
        [sys.executable, 'study/test_revision.py', '-v'])
    log = (artifact / 'test-output.txt').read_text()
    count = sum(map(int, re.findall(r'Ran (\d+) tests', log)))
    assert count == 12 and log.count('\nOK') == 2, count
    report['unit_tests_passed'] = count
    run(artifact, 'regenerate.txt', ['bash', 'study/reproduce.sh', 'summary'],
        [sys.executable, 'study/verify_lp.py'])
    for f in sorted((artifact / 'paper').iterdir()):
        assert f.read_bytes() == (PAPER / f.name).read_bytes(), f
    rows = list((artifact / 'paper').glob('*.tex'))
    plots = list((artifact / 'paper').glob('*.pdf'))
    assert len(rows) == 18 and len(plots) >= 4
    report['offline_regeneration'] = dict(tables=len(rows), vector_figures=len(plots),
                                           byte_match=True, lp_weights=5)
    with ZipFile(OUT / (PREFIX + 'Supplement.zip')) as z:
        for member in z.namelist():
            if member.startswith('results/'):
                assert z.read(member) == (artifact / member).read_bytes(), member
    report['summary_and_linear_program_outputs_match'] = True
    (ROOT / 'notes/checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    verify()
