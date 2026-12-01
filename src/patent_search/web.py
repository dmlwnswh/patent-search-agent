"""Serve patent search with batch evidence review on a local web page."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

from patent_search.retrieval import BM25, load_corpus, sha256
from patent_search.settings import BM25_CONFIG, corpus_path
from patent_search.reranker.candidates import snapshots
from patent_search.reranker.runner import command, write_json
from patent_search.reranker.validation import invalid, strict_json, validate

ROOT = Path(__file__).resolve().parents[2]


class PatentSearchAgent:
    def __init__(self, corpus, output=None, pi=None):
        self.corpus = Path(corpus).resolve()
        self.output = Path(output or ROOT / 'runs/interactive').resolve()
        self.pi = pi or os.environ.get('PATENT_PI') or shutil.which('pi') or '/home/uos/.pi/agent/bin/pi'
        self.config = {**BM25_CONFIG, 'candidate_top_k': 10, 'tool_budget': 4,
                       'provider': 'openai', 'model': 'gpt-6-luna', 'thinking': 'low'}
        self.method = '배치 원문 검토 에이전트'
        self.corpus_sha256 = sha256(self.corpus)
        self.records = load_corpus(self.corpus)
        self.documents = {r['document_id']: r for r in self.records}
        self.raw = {r['document_id']: r['raw'] for r in self.records}
        print(f'Building BM25 index over {len(self.records)} patents…', flush=True)
        self.index = BM25(self.records, **BM25_CONFIG)

    def ask(self, question):
        if not isinstance(question, str) or not question.strip() or len(question.strip()) > 2000:
            raise ValueError('질문을 1~2000자로 입력해 주세요.')
        if not (shutil.which(self.pi) or Path(self.pi).is_file()):
            raise ValueError('모델 실행기를 찾지 못했습니다. Docker로 실행해 주세요.')
        question = question.strip()
        qid = 'live_' + uuid.uuid4().hex
        folder = self.output / qid
        folder.mkdir(parents=True)
        query = dict(query_id=qid, intent_id=qid, split='interactive', input_type='sentence', text=question)
        hits = self.index.search(question, top_k=10)
        candidate_run = dict(method='bm25', corpus_sha256=self.corpus_sha256,
            config={**BM25_CONFIG, 'top_k': 10}, results=[dict(query_id=qid, intent_id=qid, query=question, hits=hits)])
        candidates = snapshots(candidate_run, [query], [query], self.raw, self.corpus_sha256, BM25_CONFIG)[qid]
        candidate_path = folder / 'candidates.json'
        write_json(candidate_path, candidates)
        write_json(folder / 'query.json', query)
        logdir, session = folder / 'logs', folder / 'session'
        logdir.mkdir(); session.mkdir()
        env = os.environ.copy()
        env.update(PATENT_PYTHON=sys.executable, PATENT_CORPUS=str(self.corpus), PATENT_TOOL_BUDGET='4',
            PATENT_BM25_K1=str(BM25_CONFIG['k1']), PATENT_BM25_B=str(BM25_CONFIG['b']),
            PATENT_TOKENIZER=BM25_CONFIG['tokenizer'], PATENT_TOOL_TIMEOUT_MS='300000',
            PI_PATENT_LOG_DIR=str(logdir), PI_PATENT_QUERY_ID=qid, PATENT_CANDIDATES=str(candidate_path))
        args = SimpleNamespace(pi=self.pi, provider='openai', model='gpt-6-luna', thinking='low')
        started = time.monotonic()
        try:
            with (folder / 'answer.txt').open('w', encoding='utf-8') as stdout, \
                    (folder / 'stderr.txt').open('w', encoding='utf-8') as stderr:
                process = subprocess.run(command(args, query, session), cwd=ROOT, env=env,
                    stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, timeout=600, check=False)
            if process.returncode != 0:
                validation = invalid('execution_failure', 'nonzero_exit')
            else:
                logs = list(logdir.glob('*.jsonl'))
                if len(logs) != 1:
                    raise ValueError('Expected one isolated question log')
                events = [strict_json(s) for s in logs[0].read_text(encoding='utf-8').splitlines() if s.strip()]
                validation = validate((folder / 'answer.txt').read_text(encoding='utf-8'), events,
                    self.raw, self.corpus_sha256, query, 4, BM25_CONFIG, candidates, sha256(candidate_path))
        except subprocess.TimeoutExpired:
            validation = invalid('execution_failure', 'timeout')
        except (ValueError, TypeError, KeyError, OSError) as exc:
            validation = invalid('execution_or_validation_failure', type(exc).__name__)
        resolved = validation.pop('resolved_answer', None)
        write_json(folder / 'validation.json', validation)
        write_json(folder / 'manifest.json', dict(scope='interactive_not_benchmark', query_id=qid,
            corpus_sha256=self.corpus_sha256, config=self.config, validation_status=validation['status'],
            citation_status=validation['citations']['status'], elapsed_seconds=round(time.monotonic()-started, 3)))
        if resolved is None or validation['status'] != 'valid':
            return dict(answer='원문 검토 또는 결과 검증을 완료하지 못했습니다. 잠시 후 다시 질문해 주세요.', hits=[],
                        validation_status=validation['status'], request_id=qid)
        write_json(folder / 'resolved.json', resolved)
        recommendations = []
        for rank, doc in enumerate(resolved['ranked_document_ids'], 1):
            citations = [c for c in resolved['citations'] if c['document_id'] == doc]
            excerpt = citations[0] if citations else dict(text='이 문서의 인용은 검증되지 않았습니다. 전체 원문을 확인해 주세요.')
            if citations:
                excerpt = {**excerpt, 'text': excerpt['quote']}
            recommendations.append(dict(rank=rank, document_id=doc,
                title=self.raw[doc].get('invention_title', ''), excerpt=excerpt))
        answer = resolved['answer']
        if validation['citations']['status'] != 'pass':
            answer = '일부 인용 검증을 통과하지 못했습니다. 추천 문서의 전체 원문을 확인해 주세요.\n\n' + answer
        return dict(answer=answer, hits=recommendations, validation_status='valid',
                    citation_status=validation['citations']['status'], request_id=qid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--corpus', type=Path, default=corpus_path())
    args = parser.parse_args()
    from patent_search.web_ui import serve
    import patent_search.web_ui as demo
    demo.PAGE = demo.PAGE.replace('특허를 찾고 있습니다…', '특허 후보와 원문을 검토하고 있습니다. 보통 약 1분 걸립니다…')
    demo.PAGE = demo.PAGE.replace('<p id="status" role="status">', '<p id="status" role="status" style="white-space:pre-wrap">')
    engine = PatentSearchAgent(args.corpus)
    serve(engine, args.port, args.host)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
