import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dodari_colab_runner as runner


class ColabRunnerTest(unittest.TestCase):
    def test_native_payload(self):
        schema = {'type': 'object'}
        payload = {'model': 'gemma4:12b', 'messages': [{'role': 'user', 'content': 'test'}],
                   'max_tokens': 100, 'temperature': 0.1,
                   'response_format': {'type': 'json_schema', 'json_schema': {'schema': schema}}}
        actual = runner.make_native_payload(payload, 4096)
        self.assertFalse(actual['think'])
        self.assertFalse(actual['stream'])
        self.assertEqual(actual['format'], schema)
        self.assertEqual(actual['options'], {'num_ctx': 4096, 'num_predict': 100, 'temperature': 0.1})

    def test_response(self):
        response = SimpleNamespace(ok=True, json=lambda: {'message': {'content': '번역'}, 'done_reason': 'stop'})
        with patch.object(runner.requests, 'post', return_value=response):
            actual = runner.post_native({'model': 'gemma4:12b', 'messages': []}, 4096)
        self.assertEqual(actual.json()['choices'][0]['message']['content'], '번역')

    def test_truncated_response_rejected(self):
        response = SimpleNamespace(ok=True, json=lambda: {'message': {'content': '일부'}, 'done_reason': 'length'})
        with patch.object(runner.requests, 'post', return_value=response), self.assertRaises(RuntimeError):
            runner.post_native({'model': 'gemma4:12b', 'messages': []}, 4096)

    def test_http_error(self):
        response = SimpleNamespace(ok=False, status_code=404, text='model not found')
        with patch.object(runner.requests, 'post', return_value=response), self.assertRaisesRegex(RuntimeError, '404'):
            runner.post_native({'model': 'gemma4:12b', 'messages': []}, 4096)

    def test_cache_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'book.txt'
            source.write_text('original')
            key, _ = runner.job_directory(root, source, {'batch_size': 5})
            self.assertEqual(key, runner.job_directory(root, source, {'batch_size': 5})[0])
            self.assertNotEqual(key, runner.job_directory(root, source, {'batch_size': 2})[0])
            source.write_text('changed')
            self.assertNotEqual(key, runner.job_directory(root, source, {'batch_size': 5})[0])

    def test_glossary(self):
        self.assertEqual(runner.parse_glossary('diaphragm: 횡격막'), {'diaphragm': '횡격막'})
        with self.assertRaises(ValueError):
            runner.parse_glossary('invalid')

    def test_colab_settings_and_pdf_partial(self):
        settings = {'model': 'gemma4:12b', 'batch_size': 5, 'pdf_chunk_size': 10,
                    'pdf_cpu_threads': 4, 'context_length': 4096, 'thinking': False, 'genre': '일반 문서(기본)'}
        translator = runner.create_translator(SimpleNamespace(Dodari=object), settings)
        self.assertEqual(translator.translate_workers, 1)
        self.assertEqual(translator.pdf_chunk_size, 10)
        translator._validate_pdf_conversion(SimpleNamespace(status=SimpleNamespace(name='SUCCESS')))
        with self.assertRaises(RuntimeError):
            translator._validate_pdf_conversion(SimpleNamespace(status=SimpleNamespace(name='PARTIAL_SUCCESS')))


if __name__ == '__main__':
    unittest.main()
