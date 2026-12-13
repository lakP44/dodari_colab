# 도다리 Colab v0.1

원본 Fork (`lakP44/dodari_colab`, 기준 커밋 `495e7f4be9465639cd95b4eeed4b7e01256ea55e`)에 Colab용 노트북 실행 모드를 추가한 버전입니다. 기존 데스크톱 실행 스크립트와 기본 모델/설정은 변경하지 않았습니다. Colab에서는 Gradio 웹 UI를 실행하지 않고 원래 `execute_translation_pipeline`을 직접 사용합니다.

## 시작하기

1. `dodari_colab_ready.zip`과 `dodari_colab.ipynb`를 내려받습니다. ZIP 파일은 Drive에 그대로 올릴 용도로 사용합니다.
2. https://colab.research.google.com/ 에서 `파일 → 노트북 업로드`로 `dodari_colab.ipynb`를 엽니다.
3. `런타임 → 런타임 유형 변경`에서 T4 GPU 또는 사용 가능한 GPU를 선택합니다.
4. 1번 셀을 실행하고 Drive 연결 권한을 승인합니다. Drive에 `DodariColab/inputs`와 `DodariColab/jobs`가 만들어집니다.
5. Drive `DodariColab/`에 ZIP을 그대로 업로드하고 `inputs/`에 원본 PDF, EPUB 또는 TXT를 올립니다.
6. 2번 셀에서 GPU 확인, 의존성 및 Ollama 설치를 합니다. 3번 셀에서 모델을 고릅니다. `auto`는 VRAM 기준으로 추천 모델을 고릅니다. T4는 12B, VRAM 약 23GiB 이상은 31B를 우선합니다. 실제 모델 메모리는 양자화와 컨텍스트 길이에 따라 달라집니다.
7. 4번 셀에서 두 문장의 한국어 JSON 번역을 시험합니다. 실패하면 번역을 시작하지 말고 모델과 환경을 점검합니다.
8. 5번 셀의 `INPUT_FILE`을 실제 파일명과 확장자로 바꾸고 번역 언어 및 문체를 선택합니다. 셀 실행 후 6번을 실행합니다.
9. 번역이 완료되면 7번 셀 또는 Drive `DodariColab/jobs/<작업명>/outputs/`에서 결과를 확인합니다. `[Done] Translation completed.`가 표시되었는지 확인합니다.

## 저장 및 재개

작업 폴더는 파일명, 원본 SHA-256, 모델 digest, 문체, 언어, 용어 사전, 컨텍스트, 배치, PDF 설정 등의 해시로 분리됩니다. 동일한 원본과 설정에서 원래 도다리의 캐시를 재사용합니다. 파일명이나 모델 버전 또는 설정 변경은 새로운 작업을 시작합니다. 완료된 번역은 원래 도다리 정책에 따라 중간 캐시가 삭제될 수 있습니다. Drive의 파일 저장이 실패한 경우에는 로그를 확인하세요. 동시 실행은 지원하지 않습니다. 모델 및 가상환경은 런타임 로컬 저장소에 두므로 런타임이 폐기되면 다시 설치/다운로드해야 합니다.

## 기본값

| 항목 | Colab |
|---|---|
| 모델 | auto (T4: gemma4:12b, 충분한 VRAM: gemma4:31b) |
| 추론 엔진 | Ollama native `/api/chat`, loopback only |
| Thinking | False |
| 컨텍스트 | 4096 |
| 번역 배치 | 5문장, 1 worker |
| PDF 묶음 | 최대 10페이지 |
| Docling | CPU, 4스레드, 이미지 배율 원래 값 유지 |
| OCR | 기존의 묶음별 자동 판단 유지 |

PDF 변환의 성공 상태가 아닌 경우 그 묶음의 구조를 저장하지 않고 중단합니다. 문서 그림/레이아웃 보존 수준은 기존 도다리와 Docling의 능력에 의존하며, OCR 오류가 완전히 해결된다는 보장은 없습니다. AI 자동 용어 추출, 기존 웹 UI 및 구독 CLI는 이번 Colab 노트북에서 노출하지 않습니다. 수동 용어 사전 입력은 가능합니다.

## Fork에 반영하기

ZIP은 프로젝트 루트 기준의 소스 파일입니다. `.git`과 `.gradio` 인증서, 사용자 설정, 캐시를 포함하지 않습니다. ZIP을 임시 폴더에 풀어 `dodari.py`, `dodari_colab_runner.py`, `dodari_colab.ipynb`, `README_COLAB.ko.md`, `tests/test_colab_runner.py`를 기존 Fork에 복사하세요. 기존 `.git`을 유지하세요. GitHub에 직접 변경하지 않았습니다.

```bash
git add dodari.py dodari_colab_runner.py dodari_colab.ipynb README_COLAB.ko.md tests/test_colab_runner.py
git diff --cached --stat
git commit -m "Add Colab notebook runtime with Ollama"
git push origin main
```

`python -m unittest discover -s tests -v`로 Colab 어댑터의 모의 단위 테스트를 실행할 수 있습니다. 실제 Colab GPU 및 PDF/EPUB 통합 테스트는 아직 수행하지 않았습니다.

참고: [Colab FAQ](https://research.google.com/colaboratory/faq.html?hl=ko), [Ollama API](https://github.com/ollama/ollama/blob/main/docs/api.md), [Gemma Ollama 안내](https://gemma.ai/deployment/ollama/).
