"""Add PDF bookmarks and clickable contents in the review edition."""
from pathlib import Path
import re
import pymupdf as pdf

def run(path):
    doc=pdf.open(path)
    assert len(doc)==100
    chunks=path.with_suffix('.md').read_text(encoding='utf8').split('\n---\n')
    toc=[]
    for i,c in enumerate(chunks,1):
        title=next(x.strip('# ') for x in c.strip().splitlines() if x.startswith('#'))
        level=1 if i in (1,6,7,8,9,13,21,27,34,39,55,57,58,59,60,96,99) else 2
        toc.append([level,title,i])
    doc.set_toc(toc)
    links=0
    for p in (doc[5],doc[6]):
        for x,y,b,t,s,*_ in p.get_text('words'):
            if x>420 and y>160 and re.fullmatch(r'\d+(–\d+)?',s):
                target=int(s.split('–')[0])-1
                dest=pdf.Rect(98,y-5,497,t+5)
                if not any(l['kind']==pdf.LINK_GOTO and l['from'].intersects(dest) for l in p.get_links()):
                    p.insert_link(dict(kind=pdf.LINK_GOTO,page=target,from_=dest,**{'from':dest}))
                links+=1
    assert links==31
    tmp=path.with_suffix('.tmp.pdf')
    doc.save(tmp,garbage=4,deflate=True)
    doc.close()
    with pdf.open(tmp) as d:
        assert len(d.get_toc())==100
        assert sum(l['kind']==pdf.LINK_GOTO for i in (5,6) for l in d[i].get_links())==31
        for i,p in enumerate(d,1):
            assert i==1 or re.search(f'검토용\\s*{i:02d}\\s*/\\s*100',p.get_text())
        assert '94.25%' in d[44].get_text()
    tmp.replace(path)
    print('PASS: 31 table links, 100 bookmarks and page numbering')
if __name__=='__main__': run(Path('manuscript/TradingSystem_v2_Review.pdf'))
