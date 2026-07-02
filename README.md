# Torch 기반 스마트 번역기 Streamlit 프로젝트

핵심 흐름은 다음과 같습니다.

- 번역 데이터 구축
- 문자 사전 생성
- 인코더 입력, 디코더 입력, 디코더 출력 데이터 구성
- **Transformer(Self-Attention 기반 Encoder-Decoder) 모델 구현**
- 손실 함수와 옵티마이저를 이용한 지도 학습 (Teacher Forcing)
- 학습된 모델로 새 문장 번역 (Greedy Autoregressive Decoding)
- 반복 학습 수, 최적화 함수, 손실 함수, d_model/head 수/레이어 수 등을 조절하는 최적화

> 이 프로젝트는 원래 GRU 기반 Seq2Seq 모델이었으나, `nn.Transformer`를 사용한
> Self-Attention / Cross-Attention 기반 구조로 교체되었습니다. 모델 구조가 바뀌었기
> 때문에 기존 `.pt` 가중치는 재사용할 수 없고, `python -m src.train`으로 반드시
> 다시 학습해야 합니다.

## 프로젝트 구조
```text
smart_translator_torch_streamlit_project/
├─ app/
│  └─ streamlit_app.py
├─ data/
│  └─ translation_pairs.csv
├─ models/
├─ src/
│  ├─ config.py
│  ├─ data_utils.py
│  ├─ model.py
│  ├─ predict.py
│  └─ train.py
├─ .gitignore
├─ README.md
└─ requirements.txt
```

## 설치
```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## 모델 학습
```bash
python -m src.train
```

학습이 완료되면 다음 파일이 생성됩니다.
```text
models/smart_translator.pt
models/translator_meta.pt
```

## Streamlit 실행
```bash
streamlit run app/streamlit_app.py
```

## 사용 예시
영어 입력:
```text
hello
thank you
i am a student
what are you doing
```

한국어 입력:
```text
안녕하세요
감사합니다
나는 학생입니다
무엇을 하고 있나요
```

## 모델 구조 (Seq2Seq -> Transformer 변경 사항)

| 구분 | 기존 (Seq2Seq) | 변경 후 (Transformer) |
| --- | --- | --- |
| 인코더 | GRU, 마지막 hidden 하나로 문장 압축 | Multi-Head Self-Attention 인코더 스택, 입력 길이만큼의 memory 시퀀스 생성 |
| 디코더 | GRU, 이전 hidden + 이전 글자만 참조 | Self-Attention(생성된 문자들) + Cross-Attention(인코더 memory 전체) |
| 순서 정보 | RNN 구조 자체에 내장 | Positional Encoding(sin/cos)을 임베딩에 더해서 주입 |
| 학습 방식 | 매 시점 순차 계산 | Teacher Forcing으로 전체 시점을 병렬 계산 |
| 추론(생성) | 이전 hidden 1개만 유지하며 한 글자씩 생성 | 지금까지 생성된 전체 시퀀스로 매번 재계산하며 한 글자씩 생성 (Greedy Decoding) |
| 주요 하이퍼파라미터 | `EMBED_SIZE`, `HIDDEN_SIZE` | `D_MODEL`, `NUM_HEADS`, `NUM_ENCODER_LAYERS`, `NUM_DECODER_LAYERS`, `DIM_FEEDFORWARD`, `DROPOUT`, `MAX_SEQ_LEN` |

`src/config.py`에서 위 하이퍼파라미터를 조절할 수 있습니다. `D_MODEL`은 반드시
`NUM_HEADS`로 나누어떨어져야 합니다 (기본값: 128 / 4 = 32).

## 참고
이 예제는 문자 단위 Transformer(Encoder-Decoder) 모델입니다.
데이터가 36개 문장 쌍으로 매우 적기 때문에, 학습 데이터에 있는 문장은
`predict.py`의 정확 매칭 딕셔너리를 통해 그대로 반환되고, 학습 데이터에 없는
새로운 문장은 모델이 직접 생성합니다(품질이 제한적일 수 있음).
실제 상용 번역기 수준의 품질을 원한다면 더 많은 병렬 말뭉치, SentencePiece/BPE
같은 서브워드 토크나이저, Beam Search 디코딩, BLEU/chrF 평가 등을 추가해야 합니다.
