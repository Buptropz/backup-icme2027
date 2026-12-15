from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import re, subprocess, gzip, json
root=Path(__file__).resolve().parents[1]
dist=root/'dist'
def cmd(*args): return subprocess.check_output(args,text=True)
r={}
for p in sorted(dist.glob('*.pdf')):
    info=cmd('pdfinfo',p)
    text=cmd('pdftotext',p,'-')
    fonts=cmd('pdffonts',p).splitlines()[2:]
    n=int(re.search('Pages:\\s+(\\d+)',info)[1])
    assert n==(2 if 'Appendix' in p.stem else 6)
    assert '612 x 792 pts (letter)' in info and 'Encrypted:       no' in info
    assert 'Anonymous ICME Submission' in text and 'OpenAI Codex' in text
    assert not any(t in (text+info).lower() for t in ['/home/','saining','??','todo','placeholder'])
    assert all(re.search(r'\byes\s+yes\s+\w+\s+\d+\s+\d+$',line) and 'Type 3' not in line for line in fonts)
    r[p.name]=dict(pages=n,fonts_embedded=len(fonts),paper='US Letter',anonymous=True)
for p in sorted(dist.glob('*.zip')):
    with ZipFile(p) as z:
        assert z.testzip() is None
        for name in z.namelist():
            raw=z.read(name)
            if name.endswith('.gz'): raw=gzip.decompress(raw)
            assert b'saining' not in raw.lower() and b'/home/' not in raw.lower()
            if name.endswith('.pdf'):assert (root/'paper'/name).exists() or name=='Supplement.pdf'
        r[p.name]=dict(entries=len(z.namelist()),size=p.stat().st_size)
        assert p.stat().st_size<20000000
for f in (root/'cache/verify/artifact/paper').glob('*'):
    assert f.read_bytes()==(root/'paper'/f.name).read_bytes(),f
for stem in ['main','supplement']:
    text1=cmd('pdftotext','-layout',root/'paper'/(stem+'.pdf'),'-')
    text2=cmd('pdftotext','-layout',root/'cache/verify/tex'/(stem+'.pdf'),'-')
    assert text1==text2
    log=(root/'paper'/(stem+'.log')).read_text()
    assert 'Overfull' not in log and 'undefined' not in log.lower()
print(json.dumps(r,indent=2))
(root/'notes'/'checks.json').write_text(json.dumps(r,indent=2))
