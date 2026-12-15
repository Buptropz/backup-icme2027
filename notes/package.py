from pathlib import Path
import hashlib,zipfile,re,shutil
home=Path(__file__).resolve().parents[1]
paper=home/'paper'
dist=home/'dist'
dist.mkdir(exist_ok=True)
def archive(dest, paths):
    with zipfile.ZipFile(dist/dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for a,b in paths:
            z.write(a,b)
    with zipfile.ZipFile(dist/dest) as z:
        assert z.testzip() is None
    print(dest,(dist/dest).stat().st_size,len(paths))
shutil.copyfile(paper/'main.pdf',dist/'ICME2027-Review.pdf')
shutil.copyfile(paper/'supplement.pdf',dist/'ICME2027-Appendix.pdf')
src=[p for p in sorted(paper.iterdir()) if p.suffix in ['.cls','.bib','.tex','.md'] or p.name in ['bound.pdf','datasets-plot.pdf','example.pdf']]
archive('ICME2027-Overleaf.zip',[(p,p.name) for p in src])
files=[(dist/'ICME2027-Appendix.pdf','Supplement.pdf'),(home/'study/ARTIFACT.md','README.md')]
files+=[(p,'study/'+p.name) for p in sorted((home/'study').iterdir()) if p.suffix in ['.sh','.py','.txt']]
files+=[(p,'results/'+p.name) for p in sorted((home/'results').iterdir()) if not p.name.startswith(('pilot','raw-draws')) and p.is_file()]
archive('ICME2027-Supplement.zip',files)
assert (dist/'ICME2027-Supplement.zip').stat().st_size < 20_000_000
abstract=(paper/'main.tex').read_text().split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].strip().replace(r'\%','%').replace('--','–')
title='Which Shots Came First? Measuring the Value of History in Few-Shot Image Classification'
(dist/'CMT-Title-Abstract.txt').write_text(title+'\n\n'+abstract+'\n')
print(len(abstract.split()),'words')
assert 100<=len(abstract.split())<=150
