#!/usr/bin/env python3
"""Validate structured citations against successful read_patent ranges and corpus originals."""
import argparse, json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from patent_search.retrieval import load_corpus
FIELDS={'invention_title','abstract','claims'}

def validate(answer, log_path, corpus_path):
    try:
        data=json.loads(answer)
    except Exception as e:
        return {'status':'invalid_output','error':str(e),'citations':[]}
    cites=data.get('citations')
    if not isinstance(cites,list): return {'status':'invalid_output','error':'citations must be a list','citations':[]}
    reads=[]
    with open(log_path,encoding='utf-8') as stream:
        for line in stream:
            try: ev=json.loads(line)
            except: continue
            if ev.get('event')=='tool_result':
                d=ev.get('data',{})
                if d.get('toolName')=='read_patent':
                    result=d.get('result',{}).get('details')
                    if result and not d.get('isError'): reads.append(result)
    records={r['document_id']:r['raw'] for r in load_corpus(Path(corpus_path))}
    outcomes=[]
    for i,c in enumerate(cites):
        if not isinstance(c,dict) or not all(k in c for k in ('document_id','field','start','quote')):
            outcomes.append({'index':i,'status':'invalid_schema'}); continue
        doc,field,start,quote=c['document_id'],c['field'],c['start'],c['quote']
        if doc not in records:
            outcomes.append({'index':i,'status':'unknown_document'}); continue
        if field not in FIELDS or type(start) is not int or start<0 or not isinstance(quote,str) or not quote:
            outcomes.append({'index':i,'status':'invalid_fields'}); continue
        source=records[doc].get(field,'')
        # citation offset is exact quote start in original field
        if start+len(quote)>len(source) or source[start:start+len(quote)] != quote:
            outcomes.append({'index':i,'status':'offset_or_quote_mismatch'}); continue
        if not any(r['document_id']==doc and r['field']==field and r['start']<=start and start+len(quote)<=r['start']+len(r['text']) and r['text'][start-r['start']:start-r['start']+len(quote)]==quote for r in reads):
            outcomes.append({'index':i,'status':'not_read_in_this_question'}); continue
        outcomes.append({'index':i,'status':'valid'})
    return {'status':'pass' if all(x['status']=='valid' for x in outcomes) else 'fail','citations':outcomes,'read_ranges':len(reads)}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--answer',required=True);p.add_argument('--log',required=True);p.add_argument('--corpus',default=str(ROOT/'data/patent_search_pilot/patents.jsonl'));p.add_argument('--out')
 a=p.parse_args(); result=validate(Path(a.answer).read_text(encoding='utf-8'),a.log,a.corpus); text=json.dumps(result,ensure_ascii=False,indent=2); print(text)
 if a.out: Path(a.out).write_text(text+'\n',encoding='utf-8')
 sys.exit(0 if result['status']=='pass' else 1)
