"""Embed the saved catalog locally with pinned MPNet and complete token coverage.

Use --dependencies if the Sentence Transformers packages are outside the active
environment. Download the pinned model with download_model.py first. Model
inference is offline, with trust_remote_code=False. No API or paid service is used.
"""
from pathlib import Path
import argparse, ast, hashlib, importlib.metadata, json, os, re, sys, time
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model-dir',type=Path,default=Path('/private/tmp/neu-semantic-model'))
parser.add_argument('--dependencies',type=Path,default=Path('/private/tmp/neu-semantic-deps'))
parser.add_argument('--batch-size',type=int,default=16)
parser.add_argument('--threads',type=int,default=6)
args=parser.parse_args()
if args.dependencies.exists():sys.path.insert(0,str(args.dependencies))
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
BASE=ROOT/'output/northeastern-complex';OUT=BASE/'semantic';OUT.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
# Read only the original text-cleaning function, never execute the model builder.
tree=ast.parse((ROOT/'analysis/build_complex.py').read_text())
clean_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='clean')
namespace={'re':re};exec(compile(ast.Module(body=[clean_node],type_ignores=[]),'<original-clean>','exec'),namespace)
clean=namespace['clean']
programs=sorted(read(BASE/'programs.json'),key=lambda p:p['index'])
courses={c['code']:c for c in read(BASE/'courses.json')}
codes=sorted(set().union(*(set(p['course_codes']) for p in programs)))
documents=[{'id':c,'kind':'course','text':clean(courses[c]['title']+' '+courses[c]['description'])} for c in codes]
documents += [{'id':p['id'],'kind':'program','text':clean(p['description'])} for p in programs]
manifest=read(ROOT/'analysis/semantic/model_manifest.json')
for f in manifest['files']:
    assert sha((args.model_dir/f['path']).read_bytes())==f['sha256'],f['path']
torch.manual_seed(41);torch.set_num_threads(args.threads)
model=SentenceTransformer(str(args.model_dir),device='cpu',local_files_only=True,trust_remote_code=False)
model.eval();tokenizer=model.tokenizer
content_window=320
assert content_window+tokenizer.num_special_tokens_to_add(pair=False)<=model.max_seq_length
# The pinned MPNet tokenizer uses <s> CONTENT </s> for a single sequence.
# Construct directly from token IDs so chunking never decodes/re-tokenizes.
assert tokenizer.num_special_tokens_to_add(pair=False)==2
probe='Verify the exact single-sequence MPNet token framing.'
assert tokenizer(probe,add_special_tokens=True)['input_ids']==[tokenizer.cls_token_id]+tokenizer(probe,add_special_tokens=False)['input_ids']+[tokenizer.sep_token_id]
chunks=[];doc_records=[]
for i,doc in enumerate(documents):
    token_ids=tokenizer(doc['text'],add_special_tokens=False,truncation=False)['input_ids']
    first=len(chunks)
    for j in range(0,len(token_ids),content_window):
        ids=token_ids[j:j+content_window]
        prepared={'input_ids':[tokenizer.cls_token_id]+ids+[tokenizer.sep_token_id],
                  'attention_mask':[1]*(len(ids)+2)}
        assert len(prepared['input_ids'])<=model.max_seq_length
        chunks.append({'doc':i,'weight':len(ids),'tokens':prepared})
    doc_records.append({'id':doc['id'],'kind':doc['kind'],'text_sha256':sha(doc['text'].encode()),
        'content_tokens':len(token_ids),'chunks':len(chunks)-first,'first_chunk':first,
        'would_exceed_default_window':len(token_ids)+tokenizer.num_special_tokens_to_add(pair=False)>model.max_seq_length})
assert sum(c['weight'] for c in chunks)==sum(r['content_tokens'] for r in doc_records)
order=sorted(range(len(chunks)),key=lambda k:len(chunks[k]['tokens']['input_ids']))
dimension=model.get_sentence_embedding_dimension();sums=np.zeros((len(documents),dimension),np.float64)
started=time.perf_counter()
print(json.dumps({'documents':len(documents),'chunks':len(chunks),'dimension':dimension,
    'long_documents':sum(r['would_exceed_default_window'] for r in doc_records),'device':'cpu'}),flush=True)
with torch.inference_mode():
    for start in range(0,len(order),args.batch_size):
        batch=order[start:start+args.batch_size]
        features=tokenizer.pad([chunks[k]['tokens'] for k in batch],padding=True,return_tensors='pt')
        assert features['input_ids'].shape[1]<=model.max_seq_length
        encoded=model(dict(features))['sentence_embedding']
        encoded=torch.nn.functional.normalize(encoded,p=2,dim=1).cpu().numpy()
        for k,vec in zip(batch,encoded):sums[chunks[k]['doc']]+=chunks[k]['weight']*vec
        if start%(args.batch_size*10)==0 or start+args.batch_size>=len(order):
            print(f"Embedded {min(start+args.batch_size,len(order))}/{len(order)} chunks in {time.perf_counter()-started:.1f}s",flush=True)
norms=np.linalg.norm(sums,axis=1,keepdims=True)
embeddings=np.divide(sums,norms,out=np.zeros_like(sums),where=norms>0)
assert np.all(np.isfinite(embeddings))
assert np.allclose(np.linalg.norm(embeddings[norms[:,0]>0],axis=1),1)
np.savez_compressed(OUT/'document_embeddings.npz',course_codes=np.array(codes),program_ids=np.array([p['id'] for p in programs]),
                   course_embeddings=embeddings[:len(codes)],program_embeddings=embeddings[len(codes):])
metadata={'model':manifest['model'],'revision':manifest['revision'],'dimensions':dimension,
    'model_card_url':manifest['model_card_url'],'model_files':manifest['files'],
    'catalog_edition':'2026-2027','catalog_retrieved_at':'2026-10-05','comparison_date':'2026-12-04',
    'inference':{'device':'cpu','batch_size':args.batch_size,'threads':args.threads,'seed':41,
                 'seconds':time.perf_counter()-started,'offline':True,'remote_code':False},
    'chunking':{'max_model_tokens':model.max_seq_length,'content_tokens_per_chunk':content_window,
        'stride':content_window,'overlap':0,'chunk_boundary':'contiguous tokenizer IDs, no decode/re-tokenize',
        'pooling':'Attention-mask mean pooling inside MPNet; L2-normalize each chunk. Token-count-weighted sum of chunk vectors, then L2-normalize document.',
        'truncated_tokens':0,'chunk_count':len(chunks),'token_count':sum(c['weight'] for c in chunks),
        'course_documents_longer_than_default':sum(r['would_exceed_default_window'] for r in doc_records if r['kind']=='course'),
        'program_documents_longer_than_default':sum(r['would_exceed_default_window'] for r in doc_records if r['kind']=='program')},
    'preprocessing':'Same source title+description and merged overview, same original clean() removing course-code strings, URLs/email, and prerequisite/corequisite suffixes. Semantic input retains grammatical stop words; original TF-IDF additionally removes its specified stop words during vectorization.',
    'program_course_pooling':'Unweighted sum of distinct unit course-document embeddings, followed by L2 normalization; same aggregation as the baseline.',
    'cosine_handling':'Raw cosine, including negatives; only floating-point overshoot outside [-1,1] is corrected. No clipping at zero or affine shift. Self-distance zero by convention. Missing channels remain zero, without weight renormalization.',
    'weights':{'course_jaccard':.60,'course_text':.25,'program_text':.15},
    'source_sha256':{n:sha((BASE/n).read_bytes()) for n in ['programs.json','courses.json','pairs.json']},
    'package_versions':{name:importlib.metadata.version(name) for name in ['torch','sentence-transformers','transformers','tokenizers','huggingface-hub','numpy','scipy','scikit-learn']}}
(OUT/'embedding_metadata.json').write_text(json.dumps(metadata,indent=2))
(OUT/'document_manifest.json').write_text(json.dumps(doc_records,indent=2))
(OUT/'embedded_texts.json').write_text(json.dumps(documents,ensure_ascii=False,indent=2))
print('Saved all document embeddings and complete token coverage metadata',flush=True)
