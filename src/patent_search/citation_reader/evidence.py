"""Literal evidence spans: Python codepoint offsets are supplied by the tool."""
import hashlib
import json

SPAN_CHARACTERS = 240


def evidence_spans(read, corpus_hash):
    result = []
    for offset in range(0, len(read['text']), SPAN_CHARACTERS):
        quote = read['text'][offset:offset + SPAN_CHARACTERS]
        if not quote.strip():
            continue
        span = {'document_id': read['document_id'], 'field': read['field'],
                'start': read['start'] + offset, 'quote': quote}
        payload = json.dumps([corpus_hash, span], ensure_ascii=False, sort_keys=True).encode('utf-8')
        result.append({'span_id': 's_' + hashlib.sha256(payload).hexdigest()[:24], **span})
    return result
