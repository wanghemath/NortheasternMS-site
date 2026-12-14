"""Build the offline, TeX-typeset Applied Math explanation and proposal page.
Requires Node.js and the bundled KaTeX distribution; no network is used.
"""
from pathlib import Path
from html import escape, unescape
import base64, hashlib, itertools, json, os, re, shutil, subprocess
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/northeastern-complex'
def read(name):return json.loads((OUT/name).read_text())
def rank(columns):
    pivots={}
    for x in columns:
        while x:
            p=x.bit_length()-1
            if p in pivots:x^=pivots[p]
            else:pivots[p]=x;break
    return len(pivots)
def main():
    data=read('h2-features/program_features.json');programs={p['id']:p for p in read('programs.json')};courses={c['code']:c for c in read('courses.json')}
    snapshot=next(s for s in data['snapshots'] if s['id']==data['default_snapshot_id']);feature=next(f for f in snapshot['features'] if f['id']==data['default_feature_id'])
    ids=feature['vertex_ids'];short={'p004':'Applied Math','p009':'Artificial Intelligence','p032':'Computer Science','p127':'Statistics'};letters={'p004':'A','p009':'I','p032':'C','p127':'S'}
    sets={p:set(programs[p]['course_codes']) for p in ids};support=lambda subset:sorted(set.intersection(*(sets[p] for p in subset)))
    assert snapshot['betti_0_to_2'][2]==31 and snapshot['parameter']['value']==5
    assert feature['validation']['cycle'] and feature['validation']['nonboundary'] and feature['requires_applied_math_in_every_representative']
    rows=sorted(feature['triangle_evidence'],key=lambda r:-r['support']);assert [r['support'] for r in rows]==[8,7,6,5]
    for r in rows:assert support(r['vertices'])==sorted(r['shared_courses']) and len(support(r['vertices']))==r['support']
    common=support(ids);assert common==feature['common_courses_for_all_vertices'] and len(common)==4
    overlap=''.join('<tr><td>'+escape(' · '.join(short[p] for p in r['vertices']))+'</td><td class="count">'+str(r['support'])+'</td><td><details><summary>See course codes</summary><p>'+escape(', '.join(r['shared_courses']))+'</p></details></td></tr>' for r in rows)
    overlap+='<tr class="joint-row"><th scope="row">All four programs together</th><td class="count">4</td><td>The common set shown below</td></tr>'
    clean=lambda t:re.sub(r'\.\s*\([^)]*Hours?\)\s*$','',t).rstrip('.')
    common_html=''.join('<li><a href="'+escape(courses[c]['url'],quote=True)+'" target="_blank" rel="noopener"><strong>'+escape(c)+'</strong> '+escape(clean(courses[c]['title']))+'</a></li>' for c in common)
    legend=''.join('<li><span class="vertex-letter '+('am-letter' if p=='p004' else '')+'">'+letters[p]+'</span><a href="'+escape(programs[p]['source_urls'][0],quote=True)+'" target="_blank" rel="noopener">'+escape(programs[p]['title'])+'</a></li>' for p in ids)
    stage={}
    for q in [4,5,6]:
        simplices={k:[list(s) for s in itertools.combinations(ids,k+1) if k==0 or len(support(s))>=q] for k in range(4)}
        ranks=[0]
        for k in range(1,4):
            ix={tuple(s):i for i,s in enumerate(simplices[k-1])};columns=[]
            for s in simplices[k]:columns.append(sum(1<<ix[tuple(face)] for face in itertools.combinations(s,k)))
            ranks.append(rank(columns))
        f=[len(simplices[k]) for k in range(4)];b=[f[k]-ranks[k]-(ranks[k+1] if k<3 else 0) for k in range(4)]
        stage[str(q)]={'q':q,'fvector':f,'betti':b,'triangles':simplices[2],'tetrahedron':bool(simplices[3])}
    assert [stage[str(q)]['fvector'] for q in [4,5,6]]==[[4,6,4,1],[4,6,4,0],[4,6,3,0]]
    assert [stage[str(q)]['betti'] for q in [4,5,6]]==[[1,0,0,0],[1,0,1,0],[1,0,0,0]]
    sources=['h2-features/program_features.json','programs.json','courses.json'];provenance={'catalog_edition':'2026-2027','catalog_snapshot_date':'2026-10-05','snapshot_id':snapshot['id'],'feature_id':feature['id'],'ambient_vertices':133,'ambient_beta2':31,'coefficient_field':'F2','source_sha256':{p:hashlib.sha256((OUT/p).read_bytes()).hexdigest() for p in sources},'stage_scope':'Only the four selected program vertices; no full-complex Betti numbers are assigned to q4 or q6 here.','stages':stage,'proposal_status':'Discussion proposals; not approved curriculum or enrollment advice.'}
    katex=OUT/'assets/katex';css=(katex/'katex.min.css').read_text()
    def font(m):
        match=re.search(r'url\([\"\']?([^\)\"\']+\.woff2)[\"\']?\)',m.group(0))
        if not match:return m.group(0)
        blob=base64.b64encode((katex/match.group(1)).read_bytes()).decode();return 'src:url(data:font/woff2;base64,'+blob+') format("woff2")'
    css=re.sub(r'src:[^;}]+',font,css);assert not re.search(r'url\([\"\']?fonts/',css)
    text=(HERE/'page_template.html').read_text()
    replacements={'OVERLAP_ROWS':overlap,'COMMON_COURSES':common_html,'PROGRAM_LEGEND':legend,'STAGE_DATA':json.dumps(stage,separators=(',',':')),'PROVENANCE':json.dumps(provenance,separators=(',',':')),'KATEX_CSS':css}
    for k,v in replacements.items():text=text.replace('__'+k+'__',v)
    pattern=re.compile(r'<(span|div) class="tex( display)?" data-tex="([^\"]+)"></\1>')
    matches=list(pattern.finditer(text));math=[{'tex':unescape(m[3]),'display':bool(m[2])} for m in matches]
    node=os.environ.get('NODE_BIN') or shutil.which('node') or str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node')
    rendered=json.loads(subprocess.run([node,str(HERE/'render_math.cjs'),str(katex/'katex.min.js')],input=json.dumps(math),text=True,capture_output=True,check=True).stdout);it=iter(rendered)
    text=pattern.sub(lambda m:'<'+m[1]+' class="tex'+(' display' if m[2] else '')+'" data-tex="'+escape(unescape(m[3]),quote=True)+'">'+next(it)+'</'+m[1]+'>',text)
    assert not re.search(r'__[A-Z_]+__',text)
    path=OUT/'applied-math-curriculum.html';path.write_text(text)
    (HERE/'facts.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps({'file':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tex_expressions':len(math),'stages':stage},indent=2))
if __name__=='__main__':main()
