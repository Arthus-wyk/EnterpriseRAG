import io
import json
import unittest
from urllib import error, request
from unittest.mock import patch

from src.rag_system.embedding.client import OllamaEmbeddingClient
from src.rag_system.generation.generator import Generator
from src.rag_system.http_client import urlopen_with_provider_limits


class CustomModelTest(unittest.TestCase):
    @patch('src.rag_system.generation.generator.urlopen_with_provider_limits')
    def test_openai_generation_and_rewrite_request(self, urlopen):
        message = {'choices': [{'message': {'content': '{"queries":["key","meaning"]}'}}]}
        urlopen.return_value = io.BytesIO(json.dumps(message).encode())
        generator = Generator(model='custom', base_url='https://example.test/v1', api_key='secret', provider='openai')
        self.assertEqual(generator.rewrite_queries('question'), ['key', 'meaning'])
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, 'https://example.test/v1/chat/completions')
        self.assertEqual(req.get_header('Authorization'), 'Bearer secret')
        self.assertEqual(json.loads(req.data)['response_format']['type'], 'json_object')

    @patch('src.rag_system.embedding.client.urlopen_with_provider_limits')
    def test_openai_embedding_orders_indexed_results(self, urlopen):
        payload = {'data': [{'index': 1, 'embedding': [0, 2]}, {'index': 0, 'embedding': [3, 0]}]}
        urlopen.return_value = io.BytesIO(json.dumps(payload).encode())
        client = OllamaEmbeddingClient(model='embed', base_url='https://example.test/v1', api_key='secret', provider='openai')
        self.assertEqual(client.embed_texts(['a', 'b']), [[1, 0], [0, 1]])
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, 'https://example.test/v1/embeddings')
        self.assertEqual(req.get_header('Authorization'), 'Bearer secret')

    @patch('src.rag_system.http_client.time.sleep')
    @patch('src.rag_system.http_client.request.urlopen')
    def test_urlopen_retries_read_and_connect_timeouts(self, urlopen, sleep):
        expected = io.BytesIO(b'{}')
        urlopen.side_effect = [
            TimeoutError('The read operation timed out'),
            error.URLError(TimeoutError('timed out')),
            expected,
        ]
        req = request.Request('https://example.test/v1/embeddings')
        self.assertIs(urlopen_with_provider_limits(req, provider='openai', timeout=10), expected)
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    @patch('src.rag_system.http_client.time.sleep')
    @patch('src.rag_system.http_client.request.urlopen')
    def test_urlopen_does_not_retry_non_timeout_url_error(self, urlopen, sleep):
        urlopen.side_effect = error.URLError('connection refused')
        req = request.Request('https://example.test/v1/embeddings')
        with self.assertRaises(error.URLError):
            urlopen_with_provider_limits(req, provider='openai', timeout=10)
        self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()

    @patch('src.rag_system.http_client.time.sleep')
    @patch('src.rag_system.http_client.request.urlopen')
    def test_urlopen_raises_after_exhausting_timeout_retries(self, urlopen, sleep):
        urlopen.side_effect = TimeoutError('The read operation timed out')
        req = request.Request('https://example.test/v1/embeddings')
        with self.assertRaises(TimeoutError):
            urlopen_with_provider_limits(req, provider='openai', timeout=10)
        self.assertEqual(urlopen.call_count, 4)
        self.assertEqual(sleep.call_count, 3)

    @patch('src.rag_system.retrieval.reranker.time.sleep')
    @patch('src.rag_system.retrieval.reranker.request.urlopen')
    def test_api_reranker_calls_rerank_endpoint_retries_429_and_reorders(self, urlopen, sleep):
        from src.rag_system.models import Chunk
        from src.rag_system.retrieval.reranker import BGEReranker

        payload = {
            'results': [
                {'index': 1, 'relevance_score': 0.92},
                {'index': 0, 'relevance_score': 0.15},
            ]
        }
        err_429 = error.HTTPError(
            'https://api.siliconflow.cn/v1/rerank',
            429,
            'Too Many Requests',
            hdrs={'Retry-After': '0'},
            fp=io.BytesIO(b'rate limited'),
        )
        urlopen.side_effect = [err_429, io.BytesIO(json.dumps(payload).encode())]

        reranker = BGEReranker(
            model_name='BAAI/bge-reranker-v2-m3',
            base_url='https://api.siliconflow.cn/v1',
            api_key='sk-test',
        )
        self.assertEqual(reranker.backend, 'api')

        c0 = Chunk(text='[Doc: 3M_2018_10K | Section: Overview] General text', metadata={'chunk_id': 'c0', 'title': 'Overview'})
        c1 = Chunk(text='[Doc: 3M_2018_10K | Section: Cash Flow] CapEx (1,577)', metadata={'chunk_id': 'c1', 'title': 'Cash Flow'})
        ranked = reranker.rerank('3M 2018 CapEx', [(c0, 0.9), (c1, 0.5)], top_k=2)

        self.assertEqual([c.metadata['chunk_id'] for c, _ in ranked], ['c1', 'c0'])
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(0.0)
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, 'https://api.siliconflow.cn/v1/rerank')
        self.assertEqual(req.get_header('Authorization'), 'Bearer sk-test')
        sent = json.loads(req.data)
        self.assertEqual(sent['model'], 'BAAI/bge-reranker-v2-m3')
        self.assertEqual(sent['documents'], [c0.text, c1.text])
