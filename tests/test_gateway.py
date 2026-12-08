import sys
from pathlib import Path
import unittest
import httpx
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
from remote_server import create_app

class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.key = 'test-secret-key-not-real-123456'
        self.headers = {'Authorization': 'Bearer ' + self.key}
        self.model = 'qwen3.5:9b'
        def mock(request):
            self.assertEqual(request.url.path, '/v1/chat/completions')
            return httpx.Response(200, json={'choices': [{'message': {'content': 'Mock answer'}}]})
        self.client = TestClient(create_app(self.model, self.key, transport=httpx.MockTransport(mock)))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
    def test_requires_auth(self):
        self.assertEqual(self.client.get('/v1/models').status_code, 401)
        self.assertEqual(self.client.post('/v1/chat/completions', json={}).status_code, 401)
    def test_list_models(self):
        self.assertEqual(self.client.get('/v1/models', headers=self.headers).json()['data'][0]['id'], self.model)
    def test_wrong_model(self):
        self.assertEqual(self.client.post('/v1/chat/completions', headers=self.headers, json={'model':'other'}).status_code, 400)
    def test_stream_rejected(self):
        self.assertEqual(self.client.post('/v1/chat/completions', headers=self.headers, json={'model':self.model,'stream':True}).status_code, 400)
    def test_management_blocked(self):
        self.assertEqual(self.client.post('/api/pull', headers=self.headers, json={}).status_code, 404)
    def test_generation(self):
        r=self.client.post('/v1/chat/completions', headers=self.headers, json={'model':self.model,'messages':[{'role':'user','content':'Hi'}]})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['choices'][0]['message']['content'], 'Mock answer')
    def test_output_limit(self):
        self.assertEqual(self.client.post('/v1/chat/completions', headers=self.headers, json={'model':self.model,'max_tokens':3000}).status_code, 400)
    def test_body_limit(self):
        self.assertEqual(self.client.post('/v1/chat/completions', headers=self.headers, json={'model':self.model,'large':'a'*260000}).status_code, 413)

if __name__ == '__main__': unittest.main()
