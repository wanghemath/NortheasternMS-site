#!/usr/bin/env python3
"""Course flag topology with explicit full-range and windowed coverage.

Run ph_worker.py for both models/coordinates at density .02 and for the 58-course
Applied Mathematics subset at density 1 before this packager. All global H0 is
computed independently by Kruskal, including zero-distance merges. Higher global
homology is exact in the inclusive 2% window, with right-censored survivors.
Rank coordinates use the entire off-diagonal pair universe, not window size.
Common-cap diagram comparisons explicitly insert every remaining edge at a shared
cap; synthetic capped deaths are never substituted into the original intervals.
"""
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
import hashlib,json,math,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'analysis/.deps'),str(ROOT/'analysis/semantic')]
import numpy as np
import networkx as nx
import gudhi
from topology_compare import clique_census
sys.setrecursionlimit(10000)
BASE=ROOT/'output/northeastern-complex';OUT=BASE/'course-tda';WORK=ROOT/'analysis/course_tda'
THRESHOLDS=[.5,.6,.7,.8,.9];DENSITIES=[.001,.0025,.005,.01,.02]

def read(path):return json.loads(path.read_text())
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False))
def require(value,message):
    if not value:raise AssertionError(message)

def h0_merges(n,a,b,raw):
    parent=list(range(n));size=[1]*n;answer=[]
    def find(v):
        while parent[v]!=v:parent[v]=parent[parent[v]];v=parent[v]
        return v
    for i in np.argsort(raw,kind='stable'):
        x,y=find(int(a[i])),find(int(b[i]))
        if x==y:continue
        if size[x]<size[y]:x,y=y,x
        parent[y]=x;size[x]+=size[y];answer.append(float(raw[i]))
        if len(answer)==n-1:break
    require(len(answer)==n-1,'Complete course graph MST disconnected')
    return answer

def h0_intervals(merges,all_sorted,rank=False):
    deaths=np.searchsorted(all_sorted,merges,side='right')/len(all_sorted) if rank else merges
    rows=[{'dimension':0,'birth':0.,'death':float(d),'lifetime':float(d),'essential':False,'censored':False} for d in deaths if d>0]
    rows.append({'dimension':0,'birth':0.,'death':None,'lifetime':None,'essential':True,'censored':False})
    return rows

def statistics(rows,dimension,cutoff):
    result=[]
    for d in range(dimension+1):
        group=[r for r in rows if r['dimension']==d];finite=[r for r in group if r['death'] is not None]
        result.append({'dimension':d,'intervals':len(group),'finite':len(finite),'censored':sum(r.get('censored',False) for r in group),'essential':sum(r.get('essential') is True for r in group),'total_finite_persistence':sum(r['death']-r['birth'] for r in finite),'longest_finite_lifetime':max((r['death']-r['birth'] for r in finite),default=0.),'count_scope':'full filtration' if d==0 else f'births observed through parameter {cutoff}'})
    return result

def b_at(rows,t,dim,cutoff=math.inf):
    return [None if d>0 and t>cutoff else sum(r['dimension']==d and r['birth']<=t and (r['death'] is None or r['death']>t) for r in rows) for d in range(dim+1)]

def curve(rows,dim,cutoff,endpoint,extra=()):
    events=defaultdict(lambda:[0]*(dim+1))
    for r in rows:
        events[r['birth']][r['dimension']]+=1
        if r['death'] is not None:events[r['death']][r['dimension']]-=1
    for t in [0.,cutoff,endpoint,*extra]:events[t]
    state=[0]*(dim+1);answer=[]
    for t in sorted(events):
        for d,delta in enumerate(events[t]):state[d]+=delta
        answer.append({'t':t,'betti':[None if d>0 and t>cutoff else value for d,value in enumerate(state)]})
    return answer

def diagram(rows,d):return np.array([[r['birth'],math.inf if r['death'] is None else r['death']] for r in rows if r['dimension']==d],dtype=float).reshape(-1,2)

def cap_rows(rows,cap):
    result=[]
    for r in rows:
        if r['birth']>=cap:continue
        death=None if r.get('essential') is True else min(cap,r['death'] if r['death'] is not None else cap)
        if death is None or death>r['birth']:result.append(dict(r,death=death))
    return result

def compare(first,second,first_values,second_values,cap=None,dimensions=None):
    if cap is not None:
        first,second=cap_rows(first,cap),cap_rows(second,cap)
        first_values=np.minimum(first_values,cap);second_values=np.minimum(second_values,cap)
    maximum=max((r['dimension'] for r in first+second),default=0)
    dims=list(range(maximum+1)) if dimensions is None else dimensions
    distances=[];errors=[]
    for d in dims:
        x,y=diagram(first,d),diagram(second,d);epsilon=1e-6 if max(len(x),len(y))>2000 else 0.
        distances.append(float(gudhi.bottleneck_distance(x,y,e=epsilon)));errors.append(epsilon)
    bound=float(np.max(np.abs(np.asarray(first_values)-np.asarray(second_values))))
    require(all(v<=bound+e+1e-8 for v,e in zip(distances,errors)),'Bottleneck stability bound failed')
    return {'dimensions':dims,'distances':distances,'absolute_error_bounds':errors,'approximation_note':'Nonzero error entries request that additive tolerance; GUDHI also allows rounding in the final 2-3 mantissa bits. Zero entries use the exact algorithm.','all_distances_exact':not any(errors),'max_edge_dissimilarity_change':bound,'stability_bound_holds':True,'cap':cap,'scope':'full filtration' if cap is None else 'common capped filtration: every remaining edge is inserted at cap; this is not the unobserved full filtration','capped_deaths_are_artificial':cap is not None}

def forward_census(adjacency):
    """Alternative exact partition by least vertex; used after a primary limit."""
    started=time.monotonic();states=0
    @lru_cache(None)
    def count(active):
        nonlocal states
        states+=1
        if states>300000 or (states%256==0 and time.monotonic()-started>30):raise TimeoutError('Forward clique counter state/time limit')
        size=active.bit_count()
        if not size:return (1,)
        vertices=[];remaining=active
        while remaining:
            bit=remaining&-remaining;vertices.append(bit.bit_length()-1);remaining^=bit
        if all((adjacency[v]&active).bit_count()==size-1 for v in vertices):return tuple(math.comb(size,k) for k in range(size+1))
        result=[1];remaining=active
        for v in vertices:
            remaining^=1<<v;child=count(adjacency[v]&remaining)
            result.extend([0]*max(0,len(child)+1-len(result)))
            for k,value in enumerate(child):result[k+1]+=value
        return tuple(result)
    f=list(count((1<<len(adjacency))-1)[1:]);total=sum(f)
    return {'face_count_complete':True,'face_count_limit_reason':None,'fvector':f,'fvector_exact':list(map(str,f)),'simplex_count':total if total<2**53 else None,'simplex_count_exact':str(total),'maximum_dimension':len(f)-1,'counting':{'method':'Exact least-vertex forward-neighbor recursion with memoization and complete-subgraph shortcut','states':states,'seconds':time.monotonic()-started,'state_limit':300000,'time_limit_seconds':30}}

def main():
    OUT.mkdir(exist_ok=True);npz=BASE/'semantic/course_distances.npz';source=np.load(npz);codes=source['course_codes'].tolist();n=len(codes);a,b=np.triu_indices(n,1);m=len(a)
    distances={name:source[name+'_distance'][a,b] for name in ['baseline','semantic']}
    sorted_distances={k:np.sort(v) for k,v in distances.items()}
    ranks={k:np.searchsorted(sorted_distances[k],v,side='right')/m for k,v in distances.items()}
    models={};merges={}
    for name in distances:
        merges[name]=h0_merges(n,a,b,distances[name]);models[name]={}
        for coord in ['raw','rank']:
            worker=read(WORK/f'all-{name}-{coord}.json');meta=worker['computation'];cutoff=meta['parameter_max'];dim=meta['full_reduced_complex_dimension']
            rows=h0_intervals(merges[name],sorted_distances[name],rank=coord=='rank')+[r for r in worker['intervals'] if r['dimension']>0]
            rows.sort(key=lambda r:(r['dimension'],r['birth'],math.inf if r['death'] is None else r['death']))
            for i,r in enumerate(rows):r['id']=f'{name}-{coord}-{i:05d}'
            endpoint=max(1.,float(distances[name].max())) if coord=='raw' else 1.
            meta.update({'all_homology_degrees':False,'full_range_H0_exact':True,'higher_homology_beyond_window_unknown':True,'terminal_parameter':endpoint,'maximum_observed_nonzero_homology_dimension':max(r['dimension'] for r in rows),'statistics':statistics(rows,dim,cutoff),'zero_length_H0_intervals_omitted':n-sum(r['dimension']==0 for r in rows),'H0_method':'Exact Kruskal MST of the full pair graph, retaining zero-distance merge events before omitting zero-duration bars','coverage_by_dimension':[{'dimension':d,'parameter_max':endpoint if d==0 else cutoff,'full_filtration':d==0,'all_births_through_parameter_max_observed':True,'death_values_beyond_cutoff_unknown':d>0} for d in range(dim+1)],'window_terminal_betti':b_at(rows,cutoff,dim,cutoff)})
            # Window H0 computed from the graph must equal independent full MST H0.
            require(b_at(worker['intervals'],cutoff,0)==b_at(rows,cutoff,0),'MST H0 and window PH disagree')
            prefix='' if coord=='raw' else 'rank_';models[name][prefix+'intervals']=rows;models[name][prefix+'computation']=meta
        counts=Counter(distances[name].tolist());models[name]['rank_ties']={'tie_blocks':sum(v>1 for v in counts.values()),'largest_tie_block':max(counts.values()),'distinct_edge_scores':len(counts)}
        models[name]['score_range']=[float(1-distances[name].max()),float(1-distances[name].min())]

    census_cache={}
    def snapshot(name,threshold,requested_edges=None,distance_cutoff=None):
        t=1-threshold if distance_cutoff is None else distance_cutoff;selected=np.flatnonzero(distances[name]<=t);key=(name,len(selected),float(t));g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(zip(a[selected].tolist(),b[selected].tolist()))
        adjacency=[0]*n
        for u,v in g.edges():adjacency[u]|=1<<v;adjacency[v]|=1<<u
        triangles=sum((adjacency[u]&adjacency[v]).bit_count() for u,v in g.edges())//3
        census=clique_census(g,seconds=2,state_limit=20000,facet_seconds=2,facet_limit=100000)
        if not census['face_count_complete']:
            try:
                fallback=forward_census(adjacency);census['primary_counting_attempt']=census['counting'];census.update(fallback)
            except TimeoutError:pass
        maximum=max(models[name]['computation']['full_reduced_complex_dimension'],census['maximum_dimension'] or 0);cutoff=models[name]['computation']['parameter_max'];bv=b_at(models[name]['intervals'],t,maximum,cutoff)
        if census['face_count_complete']:
            f=census['fvector'];require(f[:min(3,len(f))]==[n,len(selected),triangles][:min(3,len(f))],'Census low-dimensional counts differ')
            chi=sum((-1)**i*v for i,v in enumerate(f));require(None in bv or chi==sum((-1)**i*v for i,v in enumerate(bv)),'Euler-Poincare mismatch')
        else:chi=None
        result={'threshold':threshold,'t':t,'vertices':n,'edges':len(selected),'triangles':triangles,'density':len(selected)/m,'betti':bv,'full_homology_exact':t<=cutoff,'homology_scope':'all degrees exact at this threshold' if t<=cutoff else 'only H0 computed at this threshold','higher_homology_unknown':t>cutoff,'euler_characteristic':chi,**census}
        if requested_edges is not None:result.update(requested_edges=requested_edges,tie_excess=len(selected)-requested_edges)
        return result,set(selected.tolist())
    def overlap(x,y):return {'shared':len(x&y),'baseline_only':len(x-y),'semantic_only':len(y-x),'jaccard':len(x&y)/len(x|y) if x|y else 1.}
    threshold_rows=[];density_rows=[]
    for threshold in THRESHOLDS:
        print('Snapshot common similarity',threshold,flush=True);x,xe=snapshot('baseline',threshold);y,ye=snapshot('semantic',threshold);threshold_rows.append({'threshold':threshold,'baseline':x,'semantic':y,'edge_overlap':overlap(xe,ye)})
    for density in DENSITIES:
        wanted=int(math.ceil(density*m));items={};sets={}
        for name in models:
            cutoff=float(sorted_distances[name][wanted-1]);items[name],sets[name]=snapshot(name,1-cutoff,wanted,distance_cutoff=cutoff)
        density_rows.append({'density':density,'requested_edges':wanted,**items,'edge_overlap':overlap(sets['baseline'],sets['semantic'])})
    for name,model in models.items():
        for coord in ['raw','rank']:
            prefix='' if coord=='raw' else 'rank_';meta=model[prefix+'computation'];extra=[r[name]['t'] if coord=='raw' else r[name]['density'] for r in threshold_rows+density_rows]
            model[prefix+'betti_curve']=curve(model[prefix+'intervals'],meta['full_reduced_complex_dimension'],meta['parameter_max'],meta['terminal_parameter'],extra)

    rawcap=min(models[name]['computation']['parameter_max'] for name in models);rankcap=.02
    comparisons={'raw_score':compare(models['baseline']['intervals'],models['semantic']['intervals'],distances['baseline'],distances['semantic'],cap=rawcap),'edge_rank':compare(models['baseline']['rank_intervals'],models['semantic']['rank_intervals'],ranks['baseline'],ranks['semantic'],cap=rankcap),'full_range_H0_raw':compare(models['baseline']['intervals'],models['semantic']['intervals'],distances['baseline'],distances['semantic'],dimensions=[0]),'full_range_H0_rank':compare(models['baseline']['rank_intervals'],models['semantic']['rank_intervals'],ranks['baseline'],ranks['semantic'],dimensions=[0])}
    # The focused subset is computed over its own complete pair universe.
    focused={'id':'p004','title':'Applied Mathematics MS: 58 listed course codes','interpretation':'Fixed catalog menu subset; it is not a cohort or a required-course pathway.','models':{},'rank_universe':'All 1,653 pairs within the 58-course subset; ranks are local to this subset.'}
    focus_values={};focus_ranks={}
    for name in models:
        focused['models'][name]={}
        for coord in ['raw','rank']:
            worker=read(WORK/f'applied_math-{name}-{coord}.json');rows=worker['intervals'];meta=worker['computation'];dim=meta['full_reduced_complex_dimension'];cutoff=meta['parameter_max']
            focused['course_codes']=worker['course_codes'];meta.update({'all_homology_degrees':True,'maximum_nonzero_homology_dimension':max(r['dimension'] for r in rows),'statistics':statistics(rows,dim,cutoff),'coverage_by_dimension':[{'dimension':d,'parameter_max':cutoff,'full_filtration':True,'death_values_beyond_cutoff_unknown':False} for d in range(dim+1)]})
            for i,r in enumerate(rows):r['id']=f'AM-{name}-{coord}-{i:04d}'
            prefix='' if coord=='raw' else 'rank_';focused['models'][name][prefix+'intervals']=rows;focused['models'][name][prefix+'computation']=meta;focused['models'][name][prefix+'betti_curve']=curve(rows,dim,cutoff,cutoff)
            require(b_at(rows,cutoff,dim)==[1]+[0]*dim,'Focused complete terminal graph not contractible')
        indices=[codes.index(c) for c in focused['course_codes']];mat=source[name+'_distance'][np.ix_(indices,indices)];aa,bb=np.triu_indices(len(indices),1);v=mat[aa,bb];focus_values[name]=v;focus_ranks[name]=np.searchsorted(np.sort(v),v,side='right')/len(v)
    focused['diagram_distances']={coord:compare(focused['models']['baseline'][prefix+'intervals'],focused['models']['semantic'][prefix+'intervals'],values['baseline'],values['semantic']) for coord,prefix,values in [('raw_score','',focus_values),('edge_rank','rank_',focus_ranks)]}
    limitations=[{'comparison':group,'model':name,'threshold':r[name]['threshold'],'face_count_complete':r[name]['face_count_complete'],'facets_complete':r[name]['facets_complete'],'reason':r[name]['face_count_limit_reason'] or r[name]['facet_count_limit_reason']} for group,rows in [('common_threshold',threshold_rows),('matched_density',density_rows)] for r in rows for name in models if not r[name]['face_count_complete'] or not r[name]['facets_complete']]
    result={'schema_version':1,'vertex_type':'course','vertex_count':n,'pair_count':m,'course_codes':codes,'software':{'gudhi':gudhi.__version__,'networkx':nx.__version__},'distance':'1 minus cosine of individual course title+description vectors: baseline TF-IDF, semantic MPNet. No shared-course Jaccard mixture applies to course-course distances.','raw_coordinate':'t=1-cosine; negative cosine is retained, so semantic t may exceed 1. All vertices enter at zero.','rank_coordinate':'Each edge enters at (# all pairs with distance <= its distance)/(all pairs); exact ties enter together at their upper cumulative fraction.','density_matching':'For each requested density rho, M=ceil(rho*pair_count); include the Mth smallest distance and all exact ties.','global_scope':'Full-range H0; all-degree higher homology exact through the inclusive 2% window (35,326 TF-IDF edges and 35,327 MPNet edges including a tie). Unknown deaths and later births are not inferred.','censoring':'death=null and censored=true means death is unknown beyond the window; essential=null distinguishes this from the single known essential H0 interval.','curve_scope':'Exact change-event curves from exported intervals; higher Betti entries are null beyond their coverage window.','full_graph_probe':{'model':'semantic','original_edges':m,'attempted_on_graduate_cohort':False,'result':'Full-range higher persistence was not attempted for this graduate-only cohort. The same 2% window is used in both populations.'},'source_npz_sha256':hashlib.sha256(npz.read_bytes()).hexdigest(),'models':models,'threshold_comparison':threshold_rows,'density_comparison':density_rows,'diagram_distances':comparisons,'focused_subset':focused,'limitations':limitations,'validation':{'status':'pass','full_MST_H0_agrees_with_window_PH':True,'all_complete_census_Euler_checks':True,'bottleneck_bounds_hold':True,'focused_full_terminal_contractible':True},'references':['https://gudhi.inria.fr/python/latest/simplex_tree_ref.html#collapse_edges','https://gudhi.inria.fr/python/latest/bottleneck_distance_user.html']}
    write(OUT/'topology_comparison.json',result)
    write(OUT/'topology_validation.json',{key:result[key] for key in ['schema_version','vertex_count','pair_count','global_scope','full_graph_probe','source_npz_sha256','limitations','validation']})
    print(json.dumps({'output':str(OUT/'topology_comparison.json'),'limitation_count':len(limitations),'global_statistics':{name:{coord:models[name][prefix+'computation']['statistics'] for coord,prefix in [('raw',''),('rank','rank_')]} for name in models},'focused_statistics':{name:focused['models'][name]['computation']['statistics'] for name in models}},indent=2),flush=True)

if __name__=='__main__':main()
