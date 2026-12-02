"""Check the running loopback-only demo. Never contacts external services."""
import argparse
import json
import os
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler


def main(start_server=False):
    base = "http://127.0.0.1:8765"
    client = build_opener(ProxyHandler({}))
    process = None
    if start_server:
        process = subprocess.Popen([sys.executable, '-m', 'patent_search.web_ui'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    try:
        for attempt in range(60):
            try:
                assert client.open(base, timeout=1).status == 200
                break
            except OSError:
                if process is None or process.poll() is not None or attempt == 59:
                    raise
                time.sleep(0.25)
        check_api(client, base)
    finally:
        if process is not None:
            process.terminate()
            process.wait(timeout=10)


def check_api(client, base):
    request = Request(base + "/api/search", data=json.dumps({"question": "타액 속 유전자로 혈관 노화를 예측하는 기술을 찾아줘"}).encode(), headers={"Content-Type": "application/json"})
    response = json.load(client.open(request, timeout=30))
    assert len(response["hits"]) == 5 and response["method"] == "bm25_mixed"
    hit = response["hits"][0]
    document = json.load(client.open(base + "/api/document/" + hit["document_id"], timeout=10))
    assert hit["excerpt"]["text"] in document[hit["excerpt"]["field"]]
    for question in ("", None):
        try:
            request = Request(base + "/api/search", data=json.dumps({"question": question}).encode(), headers={"Content-Type": "application/json"})
            client.open(request, timeout=10)
            raise AssertionError("Invalid input accepted")
        except HTTPError as error:
            assert error.code == 400
    print("Verified local page, search, raw document, literal evidence, invalid-input handling.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-server', action='store_true')
    main(parser.parse_args().start_server)
