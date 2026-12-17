"""Pruebas sin red: límite, reanudación, errores y protocolo inmutable."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import evaluar as e

class Limits(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)
        self.rows,self.frozen=e.check()
        self.cfg={'project':'ai-engineering-sesion-8-517520','location':'us',
                  'base':'gemini-3.1-flash-lite', 'endpoint':'projects/40116224815/locations/us/endpoints/test',
                  'claude':'claude-haiku-4-5-20251001'}
        self.calls=0
    def fake(self,url,body,headers):
        self.calls+=1
        self.assertNotIn('tools',body)
        self.assertNotIn('responseMimeType',body.get('generationConfig',{}))
        self.assertEqual(body['generationConfig']['maxOutputTokens'],180)
        return {'candidates':[{'content':{'parts':[{'text':'respuesta no JSON'}]},'finishReason':'STOP'}],
                'usageMetadata':{'promptTokenCount':250,'candidatesTokenCount':5}}
    def run_condition(self, transport=None, limit=30):
        with contextlib.redirect_stdout(io.StringIO()):
            return e.run('gemini_base',self.rows,self.cfg,self.frozen,{},self.out,transport or self.fake,limit)
    def test_exactly_30_and_no_duplicates(self):
        self.assertEqual(self.run_condition(limit=1),1)
        self.assertEqual(self.run_condition(),29)
        self.assertEqual(self.run_condition(),0)
        self.assertEqual(self.calls,30)
        saved=json.loads((self.out/'gemini_base/01.respuesta.json').read_text())
        self.assertFalse(saved['valoracion']['json_valido'])
        self.assertEqual(saved['respuesta_original'],'respuesta no JSON')
    def test_timeout_not_retried(self):
        def fail(*args):
            self.calls+=1;raise TimeoutError()
        with self.assertRaises(RuntimeError): self.run_condition(fail)
        self.assertEqual(self.calls,1)
        self.run_condition()
        self.assertEqual(self.calls,30)
        self.assertEqual(json.loads((self.out/'gemini_base/01.respuesta.json').read_text())['error'],'TimeoutError')
    def test_interruption_reservation_persists(self):
        def crash(*args):
            self.calls+=1;raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.run_condition(crash)
        self.run_condition()
        self.assertEqual(self.calls,30)
        self.assertFalse((self.out/'gemini_base/01.respuesta.json').exists())
    def test_protocol_change_blocked(self):
        self.run_condition(limit=1)
        self.rows[0]['incidencia']+=' MODIFICADO'
        with self.assertRaises(ValueError):self.run_condition()
        self.assertEqual(self.calls,1)
    def test_excess_cases_rejected(self):
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):self.run_condition()
        self.assertEqual(self.calls,0)
    def test_same_gemini_config_and_no_test_labels(self):
        a=e.request_spec('gemini_base',self.rows[0],self.cfg)[1]
        b=e.request_spec('gemini_ajustado',self.rows[0],self.cfg)[1]
        self.assertEqual(a,b)
        self.assertEqual(a['contents'],[{'role':'user','parts':[{'text':self.rows[0]['incidencia']}]}])
        c=e.request_spec('claude',self.rows[0],self.cfg)[1]
        self.assertEqual(c['messages'][-1],{'role':'user','content':self.rows[0]['incidencia']})
        self.assertEqual(c['max_tokens'],180)
    def test_no_concurrent_run(self):
        folder=self.out/'gemini_base';folder.mkdir()
        with (folder/'ejecucion.lock').open('a') as f:
            e.fcntl.flock(f,e.fcntl.LOCK_EX|e.fcntl.LOCK_NB)
            with self.assertRaises(RuntimeError):self.run_condition()
        self.assertEqual(self.calls,0)

if __name__=='__main__':unittest.main()
