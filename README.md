# jasosupporter-ml

JasoSupporter ML 학습 파이프라인: QLoRA SFT + PPFT privacy-preserving fine-tuning.

본체 [JASOSUPPORTER](https://github.com/rlatkdwns575/JASOSUPPORTER)와 분리된 별도 레포입니다.

## 구조

```
schemas/          JSON Schema (Experience, SFT, Research, PII)
preprocessing/    데이터 전처리 (fact_extractor, pii_encoder, dataset_builder, split)
datasets/         학습 데이터 (experiences, sft, research, privacy)
sft/              QLoRA SFT 학습
ppft/             PPFT 모듈 (encoder, pooling, noise, projection, train)
eval/             평가 (fact, structure, evidence, privacy)
configs/          YAML 학습 설정
ollama/           Modelfile
```

## 설치

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

CUDA GPU: [pytorch.org](https://pytorch.org/get-started/locally/)에서 torch 설치 명령을 확인하세요.

## 본체 연동

학습된 LoRA adapter는 Ollama Modelfile을 통해 JASOSUPPORTER backend에 전달합니다.
