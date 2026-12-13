"""Dodari notebook entry point: use original translation pipeline without Gradio UI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from types import SimpleNamespace

import requests

OLLAMA_URL = 'http://127.0.0.1:11434'
CACHE_VERSION = 'colab-v1'


def make_native_payload(payload, context_length, thinking=False):
    options = {'num_ctx': context_length, 'num_predict': payload.get('max_tokens', 512)}
    for key in ('temperature', 'top_k', 'top_p'):
        if key in payload:
            options[key] = payload[key]
    native = {'model': payload['model'], 'messages': payload['messages'],
              'stream': False, 'think': thinking, 'keep_alive': '10m', 'options': options}
    response_format = payload.get('response_format', {})
    if response_format.get('type') == 'json_schema':
        native['format'] = response_format['json_schema']['schema']
    elif response_format.get('type') == 'json_object':
        native['format'] = 'json'
    return native


def post_native(payload, context_length, thinking=False, timeout=300):
    native = make_native_payload(payload, context_length, thinking)
    response = requests.post(f'{OLLAMA_URL}/api/chat', json=native, timeout=(10, max(300, timeout)))
    if not response.ok:
        raise RuntimeError(f'Ollama HTTP {response.status_code}: {response.text[:500]}')
    data = response.json()
    if data.get('done_reason') == 'length':
        raise RuntimeError('Ollama output reached token limit; reduce batch size or increase context length.')
    content = data.get('message', {}).get('content', '')
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError('Ollama returned empty translation.')
    return SimpleNamespace(raise_for_status=lambda: None,
                           json=lambda: {'choices': [{'message': {'content': content}}]})


def get_model_digest(model):
    response = requests.get(f'{OLLAMA_URL}/api/tags', timeout=10)
    response.raise_for_status()
    for item in response.json().get('models', []):
        if model in (item.get('name'), item.get('model')) and item.get('digest'):
            return item['digest']
    raise RuntimeError(f'Model not installed: {model}. Run the model download cell first.')


def job_directory(root, source, settings):
    with source.open('rb') as stream:
        source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    signature = {'version': CACHE_VERSION, 'name': source.name, 'source_hash': source_hash, **settings}
    encoded = json.dumps(signature, sort_keys=True, ensure_ascii=False).encode('utf-8')
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    stem = re.sub(r'[^\w.-]+', '_', source.stem, flags=re.UNICODE).strip('._')[:45] or 'book'
    return root / f'{stem}_{digest}', signature


class NotebookProgress:
    def __init__(self):
        self.last_desc = None

    def __call__(self, value=None, desc=None, **kwargs):
        if desc and desc != self.last_desc:
            print(f'[Progress] {desc}', flush=True)
            self.last_desc = desc

    def tqdm(self, iterable, desc=None, **kwargs):
        self(desc=desc)
        return iterable


def create_translator(core, settings):
    class ColabDodari(core.Dodari):
        def __init__(self):
            super().__init__()
            self.gemma_api_url = f'{OLLAMA_URL}/v1/chat/completions'
            self.gemma_model = settings['model']
            self.translate_batch_size = settings['batch_size']
            self.translate_workers = 1
            self.pdf_chunk_size = settings['pdf_chunk_size']
            self.pdf_cpu_threads = settings['pdf_cpu_threads']
            self.max_len = min(2048, settings['context_length'] // 2)
            self.ui_lang = 'ko'

        def _post_gemma_api(self, payload, timeout):
            return post_native(payload, settings['context_length'], settings['thinking'], timeout)

        def _local_context_limit(self):
            return settings['context_length']

        def _validate_pdf_conversion(self, result):
            status = getattr(result, 'status', None)
            if status is None:
                return
            status_name = str(getattr(status, 'name', status)).lower()
            if status_name not in ('success', 'conversionstatus.success'):
                raise RuntimeError(f'Docling conversion not complete: {status}; {str(getattr(result, "errors", []))[:800]}. '
                                   'This PDF section will not be cached. Reduce PDF_CHUNK_SIZE if memory is low.')

        def auto_detect_genre(self, filename, epub_path=None):
            self.genre_inference_failed = False
            return settings['genre']

    return ColabDodari()


def parse_glossary(text):
    glossary = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        source, sep, target = line.partition(':')
        if not sep or not source.strip() or not target.strip():
            raise ValueError(f'Glossary must use Original: Translation format: {line}')
        glossary[source.strip()] = target.strip()
    if len(glossary) > 50:
        raise ValueError('Glossary supports at most 50 entries.')
    return glossary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--jobs-dir', required=True, type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--source-lang', default='en')
    parser.add_argument('--target-lang', default='한국어')
    parser.add_argument('--genre', default='일반 문서(기본)')
    parser.add_argument('--tone', default='서술체 (~다)')
    parser.add_argument('--bilingual-order', default='번역문(원문)')
    parser.add_argument('--context-length', type=int, default=4096)
    parser.add_argument('--batch-size', type=int, default=5)
    parser.add_argument('--pdf-chunk-size', type=int, default=10)
    parser.add_argument('--pdf-cpu-threads', type=int, default=4)
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--glossary', default='')
    args = parser.parse_args()
    source = args.input.expanduser().resolve(strict=True)
    root = args.jobs_dir.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in ('.pdf', '.epub', '.txt'):
        parser.error('Input must be a PDF, EPUB or TXT file.')
    if not (2048 <= args.context_length <= 32768 and 1 <= args.batch_size <= 20
            and 1 <= args.pdf_chunk_size <= 50 and 1 <= args.pdf_cpu_threads <= 12):
        parser.error('Invalid context, batch size, PDF chunk size or thread count.')

    # Dodari reads its logo/config relative to the process directory at import time.
    os.chdir(Path(__file__).resolve().parent)
    import dodari as core
    if args.target_lang not in core.SUPPORTED_LANGUAGES or args.genre not in core.GENRE_CHOICES_KO or args.tone not in core.TONE_CHOICES_KO or args.bilingual_order not in core.BILINGUAL_CHOICES_KO:
        parser.error('Unknown language, genre, tone or bilingual order.')
    if args.source_lang != 'auto' and args.source_lang not in core.LANG_CODE_TO_NAME:
        parser.error('Unknown source language code. Use en, ko, ja, zh, etc. or auto.')
    if source.suffix.lower() == '.pdf' and not (core.DOCLING_AVAILABLE and core.FITZ_AVAILABLE):
        raise RuntimeError('PDF dependencies failed to import. Re-run installation and check the import log.')
    if not core.nltk.data.find('tokenizers/punkt_tab'):
        raise RuntimeError('NLTK tokenizer unavailable.')

    settings = {key: getattr(args, key) for key in ('model', 'source_lang', 'target_lang', 'genre', 'tone',
                 'bilingual_order', 'context_length', 'batch_size', 'pdf_chunk_size', 'pdf_cpu_threads', 'thinking')}
    settings['glossary'] = parse_glossary(args.glossary)
    settings['model_digest'] = get_model_digest(args.model)
    translator = create_translator(core, settings)
    workdir, signature = job_directory(root, source, settings)
    workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)
    Path('job_settings.json').write_text(json.dumps(signature, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Drive] Working directory: {workdir}', flush=True)
    print(f'[Settings] {settings["model"]}; context={args.context_length}; batch={args.batch_size}; PDF pages={args.pdf_chunk_size}', flush=True)
    record = workdir / 'outputs' / core.TRANSLATION_RECORD_NAME
    record_size = record.stat().st_size if record.exists() else 0
    # Keep original file name, but copy to local disk for PDF/EPUB reads.
    with tempfile.TemporaryDirectory(prefix='dodari_input_') as temp:
        local_source = Path(temp) / source.name
        shutil.copy2(source, local_source)
        file_data = {'path': str(local_source), 'orig_name': source.name, 'size': source.stat().st_size}
        translator.selected_files = [file_data]
        if args.source_lang == 'auto':
            for _ in translator.on_file_upload([file_data]):
                pass
        else:
            translator.origin_lang = args.source_lang
            translator.origin_lang_name = core.LANG_CODE_TO_NAME[args.source_lang]
        translator.user_glossary = settings['glossary']
        core._DODARI_STOP_EVENT.clear()
        output_files, message = translator.execute_translation_pipeline(
            args.genre, args.tone, args.target_lang, args.bilingual_order, progress=NotebookProgress())
    print(core.BeautifulSoup(message or '', 'html.parser').get_text(' ', strip=True), flush=True)
    for file in output_files or []:
        path = Path(file).resolve()
        if path.is_file():
            print(f'[Output] {path}', flush=True)
    if not output_files or not record.exists() or record.stat().st_size <= record_size:
        raise RuntimeError('Translation did not finish. See the log. Saved progress remains in Drive.')
    last_record = json.loads(record.read_text(encoding='utf-8').splitlines()[-1])
    if last_record.get('failures') or last_record.get('partial_files'):
        raise RuntimeError('Partial output: some sections or translations failed. Review and rerun with identical settings.')
    print('[Done] Translation completed.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n[Stopped] Completed translation chunks remain in Google Drive.', flush=True)
        raise SystemExit(130)
