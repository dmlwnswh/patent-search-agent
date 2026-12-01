"""Freeze AI-authored dev/test query drafts and explicit rule-based SILVER judgments."""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from patent_search.retrieval import load_corpus, sha256


# Query-writing references are never given to a retriever. Groups define a proxy,
# not patent-expert relevance; all output judgments are named silver explicitly.
DEV_RULES = [
    ["혈관", "유전자|바이오마커", "노화"],
    ["췌암|췌장암", "rna|리보핵산", "소포|엑소좀|검사|진단"],
    ["무선", "전력|전원", "과금|청구|어카운트|요금"],
    ["태양전지", "페로브스카이트", "광열화|열화|효율"],
    ["수술", "영상|화상|단층", "위치|흔들|노이즈|잡음"],
    ["연료전지", "스택|적층", "조립|체결|가압"],
    ["전지", "니켈|ni", "열안정|열적안정|용량"],
    ["비밀번호|패스워드", "통보|송신|전송", "등록|수신|재취득"],
    ["이동통신|이동단말", "암호|보안", "키|열쇠"],
    ["웨이퍼|웨이퍼", "반도체|기판", "도프|도핑|산화물"],
]
TEST = [
    ("T01", "공기 미립자 제거", "공기 미립자 소용돌이 필터 분리", "공기 흐름을 회전시키고 필터를 이용해서 아주 작은 먼지를 분리하는 장치를 찾아줘.", "jp1997535702a", ["공기", "미립자|먼지|입자", "필터|소용돌이|분리"]),
    ("T02", "뇌전극 고정", "뇌 전극 두개골 홀더 고정", "뇌의 전기 신호를 측정할 전극을 머리뼈에 고정하고 위치를 조절하는 장치를 찾아줘.", "jp2000047371a", ["뇌|두개골", "전극", "고정|홀더|스크류"]),
    ("T03", "음성 기기 제어", "음성 명령 기기 이름 사용자 인터페이스", "사용자가 기기의 이름을 부른 뒤 말로 명령해서 여러 장치를 조작하는 기술을 찾아줘.", "jp2000149638a", ["음성", "기기|장치", "이름|명령|커맨드|인터페이스"]),
    ("T04", "폐기물 건설재료", "건축 폐기물 생활 쓰레기 재활용 건설 자재", "건축 폐기물과 생활 쓰레기를 처리해서 건설에 쓰는 재료로 다시 사용하는 기술을 찾아줘.", "jp2000192156a", ["폐기물|쓰레기", "건축|건설", "재활용|재이용|골재"]),
    ("T05", "흡수되는 침술 도구", "침술 콜라겐 체내 흡수 침", "시술 후 몸 안에서 흡수되는 재료로 만든 침을 피부 아래에 넣는 도구를 찾아줘.", "jp2001105092b2", ["침술|침병|침관", "흡수|콜라겐", "피부|체내"]),
    ("T06", "의료영상 대응", "초음파 의료 영상 시계열 특징량 매칭", "서로 다른 시점에 찍은 의료 영상에서 같은 부위를 자동으로 찾아 연결하는 기술을 찾아줘.", "jp2016137987b2", ["화상|영상", "매칭|대응", "초음파|피검체|특정부위"]),
    ("T07", "뼈재생 섬유", "뼈 재생 생분해 섬유 인산 칼슘 전기방사", "몸 안에서 분해되는 섬유에 칼슘 성분을 섞어 뼈 재생용 재료를 만드는 방법을 찾아줘.", "jp2017223993b1", ["뼈|골재생", "섬유|방사|스피닝", "칼슘|생분해|plga"]),
    ("T08", "양어장 자동 급이", "양어장 먹이 자동 공급 수류 살포", "양식장에서 물의 흐름으로 먹이를 옮기고 물 위에 자동으로 뿌리는 장치를 찾아줘.", "kr19980004935b1", ["양어|양식|어류", "먹이|사료", "수류|살포|자동"]),
    ("T09", "탄소 저장 감시", "해저 이산화탄소 주입 전자 탐사 비저항", "바다 아래 지층에 넣은 이산화탄소가 어떻게 이동하는지 전기적 탐사로 관찰하는 기술을 찾아줘.", "jp2010130738a", ["이산화탄소|co2", "해저|지층|대수층", "비저항|전자탐사|csem"]),
    ("T10", "지진 엘리베이터 제어", "엘리베이터 지진 도달 시간 예측 제어", "지진파가 도착할 시간을 미리 예측해서 엘리베이터 운전을 제어하는 특허를 찾아줘.", "jp2003012101a", ["엘리베이터", "지진", "예측|도달|제어"]),
]


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).lower())


def silver_grade(raw, groups):
    text = normalized(raw.get("invention_title", "") + " " + raw.get("abstract", ""))
    matches = [bool(re.search(pattern, text)) for pattern in groups]
    grade = 2 if all(matches) else (1 if matches[0] and any(matches[1:]) else 0)
    return grade, matches


def build(corpus, dev_path, references_path, output):
    if output.exists():
        raise ValueError("Benchmark already exists; preserve frozen data and use a new directory")
    records = load_corpus(corpus)
    lookup = {r["document_id"]: r for r in records}
    dev = [json.loads(s) for s in dev_path.read_text(encoding="utf-8").splitlines()]
    refs = json.loads(references_path.read_text(encoding="utf-8"))
    specs = []
    for reference, groups in zip(refs, DEV_RULES):
        specs.append({**reference, "split": "development", "groups": groups})
    test_queries = []
    for intent, topic, words, sentence, seed, groups in TEST:
        specs.append({"intent_id": intent, "topic": topic, "seed_document_id": seed,
                      "split": "test", "groups": groups})
        for kind, text in (("keywords", words), ("sentence", sentence)):
            test_queries.append({"query_id": intent + "_" + kind, "intent_id": intent,
                                 "input_type": kind, "text": text, "split": "test",
                                 "status": "AI-authored synthetic query; human review pending"})
    for spec in specs:
        seed = lookup[spec["seed_document_id"]]
        grade, _ = silver_grade(seed["raw"], spec["groups"])
        if not grade:
            raise ValueError(f"Reference does not match its own proxy rule: {spec['intent_id']}")
    output.mkdir(parents=True)
    for name, values in (("dev_queries.jsonl", dev), ("test_queries.jsonl", test_queries)):
        (output / name).write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in values), encoding="utf-8")
    (output / "intent_specs.json").write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    columns = ["intent_id", "document_id", "relevance", "rationale", "reviewer"]
    with (output / "silver_qrels.csv").open("w", encoding="utf-8-sig", newline="") as silver, \
            (output / "human_qrels_template.csv").open("w", encoding="utf-8-sig", newline="") as human:
        sw, hw = csv.DictWriter(silver, fieldnames=columns), csv.DictWriter(human, fieldnames=columns)
        sw.writeheader(); hw.writeheader()
        for spec in specs:
            count = Counter()
            for record in records:
                grade, matches = silver_grade(record["raw"], spec["groups"])
                count[grade] += 1
                base = {"intent_id": spec["intent_id"], "document_id": record["document_id"]}
                sw.writerow({**base, "relevance": grade, "rationale": f"SILVER lexical groups matched={matches}", "reviewer": "automatic_rule_not_human"})
                hw.writerow({**base, "relevance": "", "rationale": "", "reviewer": ""})
            counts[spec["intent_id"]] = dict(count)
    manifest = {"status": "AI-authored synthetic benchmark; rule-based SILVER relevance, not human gold",
                "corpus_sha256": sha256(corpus), "corpus_documents": len(records),
                "development_intents": 10, "test_intents": 10, "queries_per_split": 20,
                "split_policy": "disjoint intent IDs and seed IDs; query variants grouped",
                "silver_rule": "title+abstract normalized; all 3 groups=2; group 1 and any other=1; else=0",
                "silver_bias": "Lexical proxy favors lexical retrieval and may miss semantic relevance. Not evidence of real prior-art search quality.",
                "counts": counts,
                "hashes": {p.name: sha256(p) for p in output.iterdir() if p.is_file()}}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"documents": len(records), "queries": 40, "silver_pairs": len(records) * 20,
                      "counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/patent_search_pilot/patents.jsonl"))
    parser.add_argument("--dev-queries", type=Path, default=Path("data/patent_search_dev/queries.jsonl"))
    parser.add_argument("--references", type=Path, default=Path("data/patent_search_dev/query_writing_references.json"))
    parser.add_argument("--output", type=Path, default=Path("data/patent_search_benchmark_v01"))
    args = parser.parse_args()
    build(args.corpus, args.dev_queries, args.references, args.output)
