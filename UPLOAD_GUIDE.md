# GitHub 웹 업로드 가이드

이 패키지는 GitHub 웹에서 업로드하기 쉽게 대용량 모델과 원본 데이터를 제외한 버전입니다.

## 가장 쉬운 방법

1. `structure-aware-ocean-observation-ai_github-ready.zip`을 다운로드합니다.
2. Windows에서 ZIP을 **압축 해제**합니다.
3. 이미 만든 GitHub repository로 이동합니다.
4. `Add file` → `Upload files`를 누릅니다.
5. 압축 해제한 폴더 안의 파일/폴더 전체를 업로드 영역으로 드래그합니다.
   - `README.md`, `docs`, `repro`, `poster`, `figures` 등이 repository 최상단에 보여야 합니다.
   - ZIP 파일 자체를 업로드하는 것이 아닙니다.
6. 아래 Commit message를 사용해도 됩니다.

```text
Initialize research archive and reproducibility source
```

7. `Commit changes`를 누릅니다.

## 업로드 후 확인

repository 첫 화면에서 다음이 보이는지 확인합니다.

- README의 한국어 요약
- P1/P2/P3 결과 표
- `docs/`
- `repro/`
- `CODE_MAP.md`
- `REPRODUCIBILITY.md`

## 모델 파일은 왜 없나요?

원본 private repro package에는 Q1 2개, Q2 42개, Q3 72개의 LightGBM booster가 있습니다.
일부 booster는 GitHub 웹 단일 파일 업로드 제한보다 크고, binary weights를 일반 Git history에 넣으면 repository가 불필요하게 무거워집니다.

따라서 현재 repository에는 source/configuration/provenance만 올리고, exact replay가 필요하면 나중에 GitHub **Releases**의 asset으로 model bundle을 별도 업로드하는 방식을 권장합니다.

## 원본 데이터

주최측 데이터는 재배포 권한을 별도로 확인하기 전에는 공개 repository에 올리지 않습니다.
