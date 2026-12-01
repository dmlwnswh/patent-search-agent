"""Serve a local-only patent search demo at http://127.0.0.1:8765."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote
from threadpoolctl import threadpool_limits
from patent_search.baseline import PatentEngine
from patent_search.settings import corpus_path


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>유사 특허 탐색</title><style>
:root{font-family:'Malgun Gothic',system-ui;color:#192635;background:#f4f7fa}body{max-width:1000px;margin:50px auto;padding:0 24px}
h1{font-size:32px;margin-bottom:8px}p{line-height:1.7}.muted{color:#576778;font-size:14px}
form{display:flex;gap:10px;margin:28px 0}input{flex:1;min-width:0;padding:15px;border:1px solid #a8b8c8;border-radius:8px;font-size:16px}
button{background:#145b9e;color:white;border:0;border-radius:8px;padding:12px 24px;font-size:16px;cursor:pointer}
button:disabled{opacity:.5}article{background:white;border:1px solid #dce3eb;padding:22px;margin:16px 0;border-radius:10px}
h2{font-size:19px;line-height:1.6}blockquote{border-left:3px solid #3b80be;margin:14px 0;padding:6px 16px;line-height:1.8;background:#f5f8fc}
pre{white-space:pre-wrap;word-break:break-word;line-height:1.7}summary{cursor:pointer;color:#145b9e}code{font-size:13px}
</style><h1>유사 특허 탐색</h1><p class="muted" id="dataset">검색 데이터 확인 중…</p>
<form id="form"><input id="question" maxlength="2000" required aria-label="검색 질문" placeholder="예: 타액으로 혈관 노화 정도를 예측하는 기술을 찾아줘"><button id="submit">검색</button></form>
<p id="status" role="status"></p><section id="results"></section>
<script>
const el=id=>document.getElementById(id);function text(tag,value,cls){const n=document.createElement(tag);n.textContent=value;if(cls)n.className=cls;return n;}
fetch('/api/info').then(r=>r.json()).then(d=>{el('dataset').textContent='검색 방식: '+d.method+' · 특허 '+d.corpus_documents.toLocaleString()+'건';}).catch(()=>{el('dataset').textContent='검색 데이터 정보를 확인하지 못했습니다.';});
el('form').onsubmit=async event=>{event.preventDefault();el('submit').disabled=true;el('status').textContent='특허를 찾고 있습니다…';el('results').replaceChildren();
try{const response=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:el('question').value})});const data=await response.json();if(!response.ok)throw Error(data.error);el('status').textContent=data.answer;
for(const hit of data.hits){const article=document.createElement('article');article.append(text('h2',hit.rank+'. '+hit.title),text('code',hit.document_id),text('blockquote',hit.excerpt.text));
const details=document.createElement('details');details.append(text('summary','특허 원문 보기'));details.addEventListener('toggle',async()=>{if(!details.open||details.dataset.loaded)return;try{const response=await fetch('/api/document/'+encodeURIComponent(hit.document_id));const doc=await response.json();if(!response.ok)throw Error(doc.error);details.append(text('h3','초록'),text('pre',doc.abstract||'초록 없음'),text('h3','청구항'),text('pre',doc.claims||'청구항 없음'));details.dataset.loaded='1';}catch(e){details.append(text('p',e.message));}});article.append(details);el('results').append(article);}}
catch(error){el('status').textContent=error.message;}finally{el('submit').disabled=false;}};
</script></html>"""


def serve(engine, port, host="127.0.0.1"):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type="application/json; charset=utf-8"):
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers(); self.wfile.write(encoded)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE, "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self.send(200, json.dumps({"method": engine.method,
                    "corpus_documents": len(engine.records), "corpus_sha256": engine.corpus_sha256,
                    "config": engine.config}, ensure_ascii=False))
            elif self.path.startswith("/api/document/"):
                identifier = unquote(self.path.removeprefix("/api/document/"))
                record = engine.documents.get(identifier)
                self.send(200 if record else 404, json.dumps(record["raw"] if record else {"error": "문서를 찾을 수 없습니다."}, ensure_ascii=False))
            else:
                self.send(404, json.dumps({"error": "Not found"}))

        def do_POST(self):
            if self.path != "/api/search":
                self.send(404, json.dumps({"error": "Not found"})); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16000:
                    raise ValueError("질문 길이를 확인해 주세요.")
                payload = json.loads(self.rfile.read(length))
                question = payload.get("question")
                if not isinstance(question, str):
                    raise ValueError("질문을 입력해 주세요.")
                self.send(200, json.dumps(engine.ask(question), ensure_ascii=False))
            except (ValueError, TypeError, AttributeError) as error:
                self.send(400, json.dumps({"error": str(error)}, ensure_ascii=False))

    server = HTTPServer((host, port), Handler)
    print(f"Ready: http://127.0.0.1:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--method", choices=["patent_search.baseline", "bm25_word", "bm25_mixed", "tfidf", "lsa"], default="bm25_mixed")
    parser.add_argument("--corpus", type=Path, default=corpus_path())
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        engine = PatentEngine(args.corpus, args.selection, args.method)
        serve(engine, args.port, args.host)
