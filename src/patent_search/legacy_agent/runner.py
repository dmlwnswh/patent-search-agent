#!/usr/bin/env python3
"""Run development prompts in isolated, stdin-closed Pi sessions; record immutable manifests."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--queries',default='data/patent_search_benchmark_v01/dev_queries.jsonl');ap.add_argument('--output',required=True);ap.add_argument('--provider',required=True);ap.add_argument('--model',required=True);ap.add_argument('--pi',default='/home/uos/.pi/agent/bin/pi');ap.add_argument('--python',default='/opt/patent-venv/bin/python');ap.add_argument('--timeout',type=int,default=240);ap.add_argument('--limit',type=int,default=0);args=ap.parse_args()
 out=ROOT/args.output
 if out.exists() and any(out.iterdir()): raise SystemExit(f'Output directory is non-empty; refusing overwrite: {out}')
 (out/'sessions').mkdir(parents=True,exist_ok=True);(out/'answers').mkdir(exist_ok=True);(out/'logs').mkdir(exist_ok=True);(out/'validation').mkdir(exist_ok=True)
 qfile=ROOT/args.queries; queries=[json.loads(l) for l in qfile.read_text(encoding='utf-8').splitlines() if l.strip()]
 queries=[q for q in queries if q.get('split')=='development']
 if args.limit: queries=queries[:args.limit]
 items=[]
 for q in queries:
  qid=q['query_id']; answer=out/'answers'/f'{qid}.txt'; err=out/'answers'/f'{qid}.stderr.txt'; session=out/'sessions'/qid; logdir=out/'logs'/qid; session.mkdir();logdir.mkdir()
  env=os.environ.copy();env['PATENT_PYTHON']=args.python;env['PI_PATENT_LOG_DIR']=str(logdir)
  cmd=[args.pi,'--provider',args.provider,'--model',args.model,'--print','--session-dir',str(session),'-e',str(ROOT/'src/patent_search/legacy_agent/extension.mjs'),q['text']]
  started=time.time()
  try:
   with answer.open('w',encoding='utf-8') as stdout,err.open('w',encoding='utf-8') as stderr:
    proc=subprocess.run(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,timeout=args.timeout,check=False)
   code=proc.returncode; failure=None
  except subprocess.TimeoutExpired:
   code=124;failure='timeout'
  logs=sorted(logdir.glob('*.jsonl'))
  entry={'query_id':qid,'intent_id':q.get('intent_id'),'input_type':q.get('input_type'),'question':q['text'],'provider':args.provider,'model':args.model,'exit_code':code,'failure':failure,'elapsed_seconds':round(time.time()-started,2),'session_dir':str(session.relative_to(ROOT)),'answer_path':str(answer.relative_to(ROOT)),'stderr_path':str(err.relative_to(ROOT)),'log_paths':[str(x.relative_to(ROOT)) for x in logs],'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/patent_search/legacy_agent/extension.mjs',ROOT/'src/patent_search/legacy_agent/runner.py',ROOT/'src/patent_search/legacy_agent/citation_validation.py',ROOT/'src/patent_search/source_tools.py']},'corpus_sha256':sha(ROOT/'data/patent_search_pilot/patents.jsonl'),'query_source_sha256':sha(qfile)}
  items.append(entry)
 manifest={'harness_version':'v02','provider':args.provider,'model':args.model,'source_queries':str(qfile.relative_to(ROOT)),'test_set_used':False,'human_gold_available':False,'accuracy_metrics_computed':False,'runs':items}
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(out/'manifest.json')
if __name__=='__main__':main()
