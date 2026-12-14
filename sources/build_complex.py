"""Reproducible Northeastern catalog complexes; run from the workspace root.

Reads cached public 2026-27 catalog extraction; no network access in this step.
Outputs both a course-witnessed complex and a weighted similarity flag model.
"""
from pathlib import Path
import sys, re, json, csv, math, hashlib, itertools
from collections import defaultdict, Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis/.deps'))
import numpy as np
import scipy.sparse as sp
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

OUT = ROOT/'output/northeastern-complex'
OUT.mkdir(parents=True, exist_ok=True)
SRC = ROOT/'analysis/catalog_web'
def read(path): return json.loads(path.read_text())
def write(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2))
def csvout(name, rows):
    if not rows: return
    with (OUT/name).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows({k: (' | '.join(map(str,v)) if isinstance(v,list) else v) for k,v in r.items()} for r in rows)

def canonical(title):
    t=re.sub(r'^MSIS-INSY-B\s*:\s*','',title)
    t=re.sub(r'\s*\([^()]*\)\s*$','',t)
    if ' / ' in t or ', MSAMBA' in t: return None, 'dual-degree page'
    if ', MSLD' in t: return None, 'Master of Sports Leadership is not MS'
    m=re.search(r',\s*(PhD|MS[A-Za-z]*)\b',t)
    if not m: return None,'not MS/PhD'
    subject=t[:m.start()].split(' with Concentration in ')[0]
    degree='PhD' if m.group(1)=='PhD' else 'MS'
    return subject+', '+degree, None

def exclusion(code,title):
    t=re.sub(r'\.\s*\([\d\s\-–]+\s+Hours?\).*$', '',title).strip().rstrip('.')
    if int(code.split()[-1])<=5000: return 'course number outside the >5000 scope'
    if re.search(r'(?i)\b(thesis|dissertation)\b',t) and not re.search(r'(?i)methods|preparation|proposal|seminar',t):
        return 'generic thesis/dissertation registration'
    if re.search(r'(?i)\bco[- ]?op\b|\bcooperative (?:education|work)\b|\bcontinuation\b',t):
        return 'co-op or continuation registration'
    if re.fullmatch(r'(?i)(?:doctoral |master.s |graduate |directed |independent )?(?:research|study|studies)(?:\s*[1-9IVX]+)?',t):
        return 'generic research/independent-study registration'
    if re.fullmatch(r'(?i)advanced research|research project|(?:doctoral )?full[- ]time research|research work experience(?: - half-time)?|experiential phd research residency',t):
        return 'generic research registration'
    if code in {'INT 6200','INT 6943'}:
        return 'generic experiential placement/preparation'
    return None

BOILER=set('northeastern university college school program programs degree degrees graduate undergraduate students student course courses master masters doctoral phd ms study studies learning learn offers opportunity opportunities boston online campus campuses credits credit hours semester requirements required complete faculty professional education'.split())
STOP=sorted(set(ENGLISH_STOP_WORDS)|BOILER)
def clean(text):
    text=re.split(r'(?i)Prerequisite\(s\)|Corequisite\(s\)', text)[0]
    text=re.sub(r'\b[A-Z]{2,5}\s*\d{4}\b',' ',text)
    text=re.sub(r'https?://\S+|\S+@\S+',' ',text)
    return re.sub(r'\s+',' ',text).strip()

raw=read(SRC/'programs.json')
course_raw=read(SRC/'courses.json')
catalog={c['code']:c for c in course_raw}
groups=defaultdict(list); excluded=[]; mapping=[]
for p in raw:
    name,reason=canonical(p['title'])
    mapping.append({'source_title':p['title'],'url':p['url'],'canonical_title':name or '', 'exclusion_reason':reason or ''})
    if reason: excluded.append(mapping[-1])
    else: groups[name].append(p)
programs=[]
for i,(title,variants) in enumerate(sorted(groups.items())):
    codes=sorted(set().union(*(set(v.get('explicit_requirement_course_codes',v['requirement_course_codes'])) for v in variants)))
    codes=[c for c in codes if int(c.split()[-1])>5000]
    excluded_codes={c:exclusion(c,catalog.get(c,{}).get('title','')) for c in codes}
    codes_use=[c for c in codes if not excluded_codes[c]]
    paragraphs=[]
    for v in variants:
        for para in v.get('description','').split('\n'):
            if para.strip() and para.strip() not in paragraphs: paragraphs.append(para.strip())
    pid='p'+str(i).zfill(3)
    programs.append({'id':pid,'index':i,'title':title,'degree':title.rsplit(', ',1)[1],
      'catalog_units':sorted(set(v['college_slug'] for v in variants)),
      'campuses':sorted(set(v.get('campus_hint','') for v in variants)),
      'source_urls':[v['url'] for v in variants], 'source_titles':[v['title'] for v in variants],
      'raw_course_codes':codes,'course_codes':codes_use,
      'excluded_courses':{c:r for c,r in excluded_codes.items() if r},
      'description':'\n'.join(paragraphs),
      'raw_course_count':len(codes),'course_count':len(codes_use),
      'variant_count':len(variants), 'description_words':len(clean(' '.join(paragraphs)).split()),
      'open_electives':any(re.search(r'(?i)(advisor|adviser).{0,60}(approv|consult)|electives? of.{0,30}choice|any.{0,30}graduate.{0,30}course',v['requirements_text']) for v in variants)})
N=len(programs); ids=[p['id'] for p in programs]
all_codes=sorted(set().union(*(set(p['course_codes']) for p in programs)))
codeidx={c:i for i,c in enumerate(all_codes)}
A=np.zeros((N,len(all_codes)))
for i,p in enumerate(programs):
    for c in p['course_codes']: A[i,codeidx[c]]=1
freq=A.sum(axis=0); idf=1+np.log((N+1)/(freq+1))
common=(A*idf)@A.T; totals=(A*idf).sum(axis=1)
union=totals[:,None]+totals[None,:]-common
J=np.divide(common,union,out=np.zeros_like(common),where=union>0)
cv=TfidfVectorizer(stop_words=STOP,ngram_range=(1,2),min_df=2,max_df=.90,sublinear_tf=True)
course_texts=[clean(catalog[c]['title']+' '+catalog[c]['description']) for c in all_codes]
CT=cv.fit_transform(course_texts)
CP=normalize(sp.csr_matrix(A)@CT)
C=(CP@CP.T).toarray()
pv=TfidfVectorizer(stop_words=STOP,ngram_range=(1,2),min_df=2,max_df=.90,sublinear_tf=True)
PT=pv.fit_transform([clean(p['description']) for p in programs])
P=(PT@PT.T).toarray()
S=.60*J+.25*C+.15*P
sets=[set(p['course_codes']) for p in programs]

pair_rows=[]
for i in range(N):
    for j in range(i+1,N):
        shared=sorted(sets[i]&sets[j]);
        pair_rows.append({'source':ids[i],'target':ids[j], 'source_title':programs[i]['title'],'target_title':programs[j]['title'],
          'shared_count':len(shared),'shared_courses':shared,
          'course_jaccard':float(J[i,j]),'course_text_cosine':float(C[i,j]),
          'program_text_cosine':float(P[i,j]),'similarity':float(S[i,j]),
          'cross_unit':not bool(set(programs[i]['catalog_units'])&set(programs[j]['catalog_units']))})

def topology(edges, triangles):
    g=nx.Graph(); g.add_nodes_from(range(N));g.add_edges_from(edges)
    edgeidx={e:k for k,e in enumerate(edges)}
    pivots={}
    for a,b,c in triangles:
        v=(1<<edgeidx[(a,b)])^(1<<edgeidx[(a,c)])^(1<<edgeidx[(b,c)])
        while v:
            pivot=v.bit_length()-1
            if pivot in pivots: v^=pivots[pivot]
            else: pivots[pivot]=v;break
    b0=nx.number_connected_components(g)
    return {'vertices':N,'edges':len(edges),'triangles':len(triangles),'beta0':b0,
      'beta1':len(edges)-N+b0-len(pivots),'boundary2_rank':len(pivots),
      'isolates':len(list(nx.isolates(g))), 'largest_component':max(map(len,nx.connected_components(g))),
      'cross_unit_edges':sum(not bool(set(programs[a]['catalog_units'])&set(programs[b]['catalog_units'])) for a,b in edges)}

def construct(kind,threshold,score=None):
    score=S if score is None else score
    e=[];adj=[set() for _ in range(N)]
    for i in range(N):
        for j in range(i+1,N):
            if (len(sets[i]&sets[j])>=threshold if kind=='witnessed' else score[i,j]>=threshold):
                e.append((i,j));adj[i].add(j)
    tris=[]
    for a,b in e:
        for c in sorted(adj[a]&adj[b]):
            if kind!='witnessed' or len(sets[a]&sets[b]&sets[c])>=threshold: tris.append((a,b,c))
    return e,tris

witnesses=[]
for c in all_codes:
    members=tuple(np.flatnonzero(A[:,codeidx[c]]).tolist())
    if len(members)>=2: witnesses.append({'course':c,'course_title':catalog[c]['title'], 'vertices':[ids[i] for i in members], 'size':len(members),'dimension':len(members)-1})
witnesses.sort(key=lambda w:(-w['size'],w['course']))
unique={tuple(w['vertices']) for w in witnesses}
maxsets=[]
for v in sorted(unique,key=lambda v:(-len(v),v)):
    if not any(set(v).issubset(x) for x in maxsets): maxsets.append(set(v))
covered=set().union(*maxsets) if maxsets else set()
facets=[{'vertices':sorted(v),'dimension':len(v)-1,'witness_courses':[w['course'] for w in witnesses if v.issubset(w['vertices'])]} for v in maxsets]
facets += [{'vertices':[v],'dimension':0,'witness_courses':[]} for v in ids if v not in covered]

sensitivity=[]; skeletons={}
for kind,thresholds in [('witnessed',[1,2,3]),('similarity',[.15,.20,.25,.30,.35,.40,.50,.60,.70])]:
    for t in thresholds:
        edges,tris=construct(kind,t)
        met=topology(edges,tris); met.update({'kind':kind,'threshold':t});sensitivity.append(met)
        print(kind,t,met,flush=True)
        if (kind,t) in [('witnessed',1),('similarity',.25)]:
            skeletons[kind]={'threshold':t,'edges':[[ids[i] for i in e] for e in edges],
                'triangles':[[ids[i] for i in tri] for tri in tris], 'metrics':met}

weight_sensitivity=[]
for label,weights in [('exact_course_only',[1,0,0]),('baseline',[.6,.25,.15]),('balanced',[.4,.3,.3]),('lexical_only',[0,.625,.375])]:
    score=weights[0]*J+weights[1]*C+weights[2]*P
    e,t=construct('similarity',.25,score)
    met=topology(e,t);met.update({'model':label,'weights':weights,'threshold':.25});weight_sensitivity.append(met)

default_e,default_t=construct('similarity',.25)
g=nx.Graph();g.add_nodes_from(range(N));g.add_weighted_edges_from((i,j,float(S[i,j])) for i,j in default_e)
pos=nx.spring_layout(g,seed=41,iterations=180,k=1.25/math.sqrt(N))
bc=nx.betweenness_centrality(g,normalized=True)
communities=list(nx.community.greedy_modularity_communities(g,weight='weight'))
community={i:k for k,c in enumerate(communities) for i in c}
for i,p in enumerate(programs):
    p.update({'x':round(float(pos[i][0]),5),'y':round(float(pos[i][1]),5),
              'similarity_degree':g.degree(i),'betweenness':round(bc[i],6),'community':community[i]})
    p['top_neighbors']=[r for r in sorted(pair_rows,key=lambda r:-r['similarity']) if p['id'] in (r['source'],r['target'])][:5]

used_raw=sorted(set().union(*(set(p['raw_course_codes']) for p in programs)))
course_out=[]
for c in used_raw:
    x=dict(catalog[c]); x['excluded_reason']=exclusion(c,x['title']);x['program_frequency']=int(freq[codeidx[c]]) if c in codeidx else 0
    course_out.append(x)

# PDF is strictly a separate historical comparison, never fills current curricula.
historical=[];hgroups=defaultdict(list)
pdfpath=ROOT/'analysis/pdf_extract/programs_historical.json'
if pdfpath.exists():
    for p in read(pdfpath):
        title=p.get('title',''); name,reason=canonical(title)
        if name: hgroups[name].append(p)
    current={p['title']:p for p in programs}
    for name in sorted(set(hgroups)|set(current)):
        old=hgroups.get(name,[]);new=current.get(name)
        row={'title':name,'status':'matched_title' if old and new else ('current_only_title' if new else 'historical_only_title'),
             'pdf_physical_pages':sorted(set(p['page_start'] for p in old)),
             'pdf_page_ranges':[[p['page_start'],p['page_end']] for p in old],
             'historical_named_codes':sorted(set().union(*(set(p['course_codes']) for p in old))) if old else [],
             'current_source_urls':new['source_urls'] if new else [],
             'note':'Title match only; differences are not validated program launches or closures. Historical codes never enter current complex.'}
        historical.append(row)
        if new:
            new['historical_pdf_pages']=row['pdf_physical_pages']
            new['historical_title_match']=bool(old)

summary={'edition':'2026-2027','retrieved_at':read(SRC/'extraction_summary.json')['retrieved_at'],
  'vertices':N,'degrees':dict(Counter(p['degree'] for p in programs)), 'candidate_pages':len(raw),
  'included_source_pages':sum(p['variant_count'] for p in programs),'excluded_pages':excluded,
  'course_scope':'Strictly greater than 5000, before all other exclusions',
  'curriculum_courses_raw':len(used_raw),'curriculum_courses_substantive':len(all_codes),
  'courses_with_descriptions':sum(bool(catalog[c]['description'].strip()) for c in all_codes),
  'missing_descriptions':[c for c in all_codes if not catalog[c]['description'].strip()],
  'programs_without_substantive_codes':[p['title'] for p in programs if not p['course_codes']],
  'programs_short_descriptions':[p['title'] for p in programs if p['description_words']<20],
  'course_witnesses':len(witnesses),'maximal_facets':len(facets),'maximum_dimension':max(f['dimension'] for f in facets),
  'sensitivity':sensitivity,'weight_sensitivity':weight_sensitivity,
  'historical_comparison':{'base_degrees':len(hgroups),'title_match_status':dict(Counter(r['status'] for r in historical))},
  'default_threshold':.25,'weights':{'course_jaccard':.60,'course_text':.25,'program_text':.15},
  'communities':[{'id':k,'size':len(c),'programs':[programs[i]['title'] for i in sorted(c)]} for k,c in enumerate(communities)],
  'top_cross_unit_pairs':sorted([r for r in pair_rows if r['cross_unit']],key=lambda r:-r['similarity'])[:25],
  'top_betweenness':[{'title':p['title'],'degree':p['similarity_degree'],'betweenness':p['betweenness']} for p in sorted(programs,key=lambda p:-p['betweenness'])[:15]]}
write('programs.json',programs);write('courses.json',course_out);write('pairs.json',pair_rows)
write('course_witnesses.json',witnesses);write('maximal_facets.json',facets)
write('complexes_2skeleton.json',skeletons);write('summary.json',summary)
write('historical_comparison.json',historical)
csvout('programs.csv',[{k:p[k] for k in ['id','title','degree','catalog_units','campuses','variant_count','course_count','raw_course_count','description_words','source_urls']} for p in programs])
csvout('source_mapping.csv',mapping);csvout('pair_scores.csv',pair_rows);csvout('threshold_sensitivity.csv',sensitivity)
csvout('course_incidence.csv',[{'program_id':p['id'],'program':p['title'],'course':c,'course_title':catalog[c]['title'],'included':c in p['course_codes'],'exclusion_reason':p['excluded_courses'].get(c,'')} for p in programs for c in p['raw_course_codes']])
# Model serialization: flag complexes are completely specified by vertices + edge weights + threshold.
write('model.json',{'course_complex':{'type':'Dowker/course-witnessed','facets_file':'maximal_facets.json','include_all_faces':True},
    'similarity_complex':{'type':'weighted flag','pairs_file':'pairs.json','rule':'A nonempty vertex subset is a simplex iff all pairs have similarity >= threshold; singleton vertices always included.','threshold':.25},
    'vertex_file':'programs.json','coefficient_field_for_betti_numbers':'F2',
    'notes':'Saved 2-skeleta suffice for beta0 and beta1; maximal facets specify the full witnessed complex. Higher similarity simplices are implicit cliques.'})
print(json.dumps({k:summary[k] for k in ['vertices','degrees','curriculum_courses_raw','curriculum_courses_substantive','missing_descriptions','programs_without_substantive_codes','programs_short_descriptions','maximum_dimension']},indent=2))
