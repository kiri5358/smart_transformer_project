"""학습된 모델을 불러와 영어↔한국어 번역을 수행하는 파일입니다."""

import re

import torch

from src.config import (
    MODEL_PATH,
    META_PATH,
    D_MODEL,
    NUM_HEADS,
    NUM_ENCODER_LAYERS,
    NUM_DECODER_LAYERS,
    DIM_FEEDFORWARD,
    DROPOUT,
    MAX_SEQ_LEN,
    MAX_OUTPUT_LEN,
    SOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    PAD_TOKEN,
    DATA_PATH,
)
from src.data_utils import normalize_text, encode_text
from src.model import TransformerTranslator


def detect_language(text: str) -> str:
    """입력 문장에 한글이 포함되어 있으면 ko, 그렇지 않으면 en으로 판단합니다."""
    # 정규표현식으로 한글 음절 범위가 포함되어 있는지 검사합니다.
    if re.search(r"[가-힣]", text):
        # 한글이 하나라도 있으면 한국어 문장으로 판단합니다.
        return "ko"
    # 한글이 없으면 영어 문장으로 판단합니다.
    return "en"


def build_directional_source(text: str, source_lang: str) -> str:
    """입력 문장 앞에 번역 방향 토큰을 붙입니다."""
    # 영어 입력이면 한국어로 번역하라는 방향 토큰을 붙입니다.
    if source_lang == "en":
        return "<EN2KO> " + normalize_text(text)
    # 한국어 입력이면 영어로 번역하라는 방향 토큰을 붙입니다.
    return "<KO2EN> " + normalize_text(text)


def load_model():
    """저장된 모델 가중치와 문자 사전을 불러옵니다."""
    # 모델 메타 파일이나 가중치 파일이 없으면 학습을 먼저 실행해야 합니다.
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("학습된 모델 파일이 없습니다. 먼저 python -m src.train 명령을 실행하세요.")
    # CPU 환경에서도 안전하게 불러오기 위해 map_location을 CPU로 지정합니다.
    meta = torch.load(META_PATH, map_location="cpu")
    # 저장된 문자→정수 사전을 가져옵니다.
    char2idx = meta["char2idx"]
    # 저장된 정수→문자 사전을 가져옵니다.
    idx2char = meta["idx2char"]
    # 학습 시 사용한 하이퍼파라미터를 그대로 불러와 모델 구조를 동일하게 복원합니다.
    # (meta에 값이 없는 옛 버전 파일이 섞여도 동작하도록 config 기본값으로 대체합니다.)
    model = TransformerTranslator(
        vocab_size=len(char2idx),
        d_model=meta.get("d_model", D_MODEL),
        nhead=meta.get("nhead", NUM_HEADS),
        num_encoder_layers=meta.get("num_encoder_layers", NUM_ENCODER_LAYERS),
        num_decoder_layers=meta.get("num_decoder_layers", NUM_DECODER_LAYERS),
        dim_feedforward=meta.get("dim_feedforward", DIM_FEEDFORWARD),
        dropout=meta.get("dropout", DROPOUT),
        max_len=meta.get("max_len", MAX_SEQ_LEN),
        pad_idx=char2idx[PAD_TOKEN],
    )
    # 학습된 가중치를 모델에 주입합니다.
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    # 추론에서는 Dropout이 학습 모드로 동작하지 않도록 평가 모드로 전환합니다.
    model.eval()
    # 추론에 필요한 모델과 사전을 반환합니다.
    return model, char2idx, idx2char


def load_exact_dictionary():
    """학습 데이터에 있는 문장은 정확한 번역을 우선 반환하기 위해 딕셔너리로 읽습니다."""
    # pandas 의존을 줄이기 위해 csv 모듈을 사용합니다.
    import csv

    # 정확 매칭 번역을 저장할 딕셔너리를 생성합니다.
    mapping = {}
    # CSV 파일을 UTF-8 인코딩으로 엽니다.
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        # DictReader는 첫 줄의 en, ko 컬럼명을 기준으로 행을 딕셔너리로 읽습니다.
        reader = csv.DictReader(f)
        # 각 번역 쌍을 순회합니다.
        for row in reader:
            # 영어 문장을 정리합니다.
            en = normalize_text(row["en"])
            # 한국어 문장을 정리합니다.
            ko = normalize_text(row["ko"])
            # 영어 입력에 대한 한국어 번역을 등록합니다.
            mapping[("en", en)] = ko
            # 한국어 입력에 대한 영어 번역을 등록합니다.
            mapping[("ko", ko)] = en
    # 정확 매칭 딕셔너리를 반환합니다.
    return mapping


def translate(text: str, model=None, char2idx=None, idx2char=None) -> str:
    """입력 문장을 자동으로 방향 판별하여 번역합니다.

    Transformer는 RNN과 달리 '이전 hidden 하나'를 이어받는 구조가 아니므로,
    매 시점마다 지금까지 생성된 전체 시퀀스를 디코더에 다시 넣어
    다음 문자를 예측하는 방식(greedy autoregressive decoding)으로 동작합니다.
    """
    # 빈 문장은 번역할 수 없으므로 안내 문구를 반환합니다.
    if not text or not text.strip():
        return "번역할 문장을 입력하세요."
    # 입력 언어를 자동으로 판단합니다.
    source_lang = detect_language(text)
    # 정확히 학습 데이터에 있는 문장은 안정적인 출력을 위해 사전 번역을 우선 사용합니다.
    exact_dictionary = load_exact_dictionary()
    # 정리된 입력 문장을 기준으로 정확 매칭을 시도합니다.
    exact_key = (source_lang, normalize_text(text))
    # 정확 매칭 결과가 있으면 바로 반환합니다.
    if exact_key in exact_dictionary:
        return exact_dictionary[exact_key]
    # 모델 객체가 전달되지 않았다면 저장된 모델을 불러옵니다.
    if model is None or char2idx is None or idx2char is None:
        model, char2idx, idx2char = load_model()
    # 번역 방향 토큰을 포함한 인코더 입력 문자열을 만듭니다.
    source_text = build_directional_source(text, source_lang)
    # 입력 문장을 정수 인덱스 리스트로 변환합니다.
    source_ids = encode_text(source_text, char2idx, add_eos=True)
    # 모델 입력 형태 [배치, 시간]에 맞추기 위해 배치 차원을 추가합니다.
    source_tensor = torch.tensor(source_ids, dtype=torch.long).unsqueeze(0)

    # 기울기 계산을 끄면 추론 속도가 빨라지고 메모리 사용량이 줄어듭니다.
    with torch.no_grad():
        # 인코더가 입력 문장 전체를 memory(문맥 벡터 시퀀스)로 압축합니다.
        # 이 memory는 생성 과정 내내 재사용되며 다시 계산할 필요가 없습니다.
        memory, src_padding_mask = model.encode(source_tensor)

        # 디코더 입력은 SOS 토큰 하나로 시작합니다.
        generated_ids = [char2idx[SOS_TOKEN]]
        # 생성된 문자를 저장할 리스트입니다.
        result_chars = []

        # 최대 출력 길이만큼 한 글자씩 생성합니다.
        for _ in range(MAX_OUTPUT_LEN):
            # 지금까지 생성된 전체 시퀀스를 배치 차원과 함께 텐서로 만듭니다.
            decoder_input = torch.tensor([generated_ids], dtype=torch.long)
            # memory를 재사용하여 디코더 전체 시퀀스에 대한 다음 문자 점수를 계산합니다.
            logits = model.decode(decoder_input, memory, src_padding_mask)
            # 마지막 시점(가장 최근에 생성된 위치 다음)의 점수 중 가장 높은 문자 인덱스를 선택합니다.
            next_id = int(torch.argmax(logits[0, -1, :], dim=-1).item())
            # 선택된 인덱스를 문자로 변환합니다.
            next_char = idx2char.get(next_id, UNK_TOKEN)
            # EOS가 나오면 문장 생성이 끝났다는 의미이므로 반복을 중단합니다.
            if next_char == EOS_TOKEN:
                break
            # 특수 토큰은 화면에 출력하지 않습니다.
            if next_char not in {PAD_TOKEN, SOS_TOKEN, UNK_TOKEN}:
                result_chars.append(next_char)
            # 방금 예측한 문자를 다음 시점 입력 시퀀스에 이어 붙입니다.
            generated_ids.append(next_id)

    # 생성된 문자들을 하나의 문자열로 합칩니다.
    result = "".join(result_chars).strip()
    # 모델이 아무 문자도 생성하지 못한 경우 안내 문구를 반환합니다.
    if not result:
        return "번역 결과를 생성하지 못했습니다. 학습 데이터를 늘리거나 epoch를 증가시켜 주세요."
    # 최종 번역 결과를 반환합니다.
    return result
