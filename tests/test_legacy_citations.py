import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from patent_search.legacy_agent.citation_validation import validate
from patent_search.retrieval import load_corpus
class CitationValidatorTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.fixture=tempfile.TemporaryDirectory()
  cls.corpus=Path(cls.fixture.name)/'corpus.jsonl'
  cls.corpus.write_text(json.dumps({'document_id':'patent_1','raw':{'abstract':'한글 인용 위치 검증용 합성 원문입니다. 실제 특허 데이터가 아니며 충분한 길이로 구성합니다.'}},ensure_ascii=False)+'\n',encoding='utf-8')
  cls.records={r['document_id']:r['raw'] for r in load_corpus(cls.corpus)}
 @classmethod
 def tearDownClass(cls): cls.fixture.cleanup()
 def run_case(self,cite,read):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'events.jsonl'; p.write_text(json.dumps({'event':'tool_result','data':{'toolName':'read_patent','result':{'details':read}}})+'\n')
   return validate(json.dumps({'answer':'x','citations':[cite]},ensure_ascii=False),p,self.corpus)['citations'][0]['status']
 def test_valid_quote(self):
  did='patent_1'; field='abstract'; text=self.records[did][field]; quote=text[10:30]
  self.assertEqual(self.run_case({'document_id':did,'field':field,'start':10,'quote':quote},{'document_id':did,'field':field,'start':0,'text':text}), 'valid')
 def test_wrong_offset(self):
  did='patent_1'; field='abstract'; text=self.records[did][field]; quote=text[10:30]
  self.assertEqual(self.run_case({'document_id':did,'field':field,'start':11,'quote':quote},{'document_id':did,'field':field,'start':0,'text':text}), 'offset_or_quote_mismatch')
 def test_unread_document(self):
  did='patent_1'; field='abstract'; text=self.records[did][field]; quote=text[10:30]
  self.assertEqual(self.run_case({'document_id':did,'field':field,'start':10,'quote':quote},{'document_id':'jp2020010122a','field':field,'start':0,'text':'other'}), 'not_read_in_this_question')
if __name__=='__main__':unittest.main()
