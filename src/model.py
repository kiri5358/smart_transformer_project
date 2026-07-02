"""PyTorch 기반 문자 단위 Transformer 번역 모델을 정의하는 파일입니다.

기존 GRU 기반 Seq2Seq(Encoder-Decoder + 마지막 hidden 전달) 구조를
Self-Attention / Cross-Attention 기반의 Transformer Encoder-Decoder 구조로 대체했습니다.
"""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Transformer는 RNN과 달리 순서 정보를 내장하지 않으므로,
    각 위치(position)마다 고유한 sin/cos 패턴을 임베딩에 더해 순서 정보를 주입합니다."""

    def __init__(self, d_model, max_len, dropout=0.1):
        # 부모 클래스(nn.Module)의 초기화 기능을 실행합니다.
        super().__init__()
        # 임베딩에 위치 정보를 더한 뒤 과적합 방지를 위해 드롭아웃을 적용합니다.
        self.dropout = nn.Dropout(dropout)

        # 0부터 max_len-1까지의 위치 인덱스를 [max_len, 1] 형태로 만듭니다.
        position = torch.arange(max_len).unsqueeze(1)
        # 짝수 차원마다 다른 주기를 갖도록 하는 스케일 값입니다. (Attention is All You Need 논문 공식)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        # [max_len, d_model] 크기의 위치 인코딩 테이블을 0으로 초기화합니다.
        pe = torch.zeros(max_len, d_model)
        # 짝수 인덱스 차원에는 sin 함수를 사용합니다.
        pe[:, 0::2] = torch.sin(position * div_term)
        # 홀수 인덱스 차원에는 cos 함수를 사용합니다.
        pe[:, 1::2] = torch.cos(position * div_term)
        # 배치 차원을 추가하여 [1, max_len, d_model] 형태로 만듭니다.
        pe = pe.unsqueeze(0)
        # 학습되지 않는 상수 버퍼로 등록합니다. (모델 저장/로드 시 함께 저장됨)
        self.register_buffer("pe", pe)

    def forward(self, token_embeddings):
        # token_embeddings: [배치, 시퀀스길이, d_model]
        # 입력 길이만큼 위치 인코딩을 잘라서 임베딩에 더합니다.
        seq_len = token_embeddings.size(1)
        token_embeddings = token_embeddings + self.pe[:, :seq_len, :]
        # 드롭아웃을 적용한 결과를 반환합니다.
        return self.dropout(token_embeddings)


class TransformerTranslator(nn.Module):
    """Self-Attention 기반 인코더-디코더로 구성된 번역 모델입니다.

    기존 Seq2SeqTranslator와의 차이점:
    - Encoder: GRU로 문장을 하나의 hidden 벡터로 압축 -> Self-Attention으로
      모든 위치가 서로를 직접 참조하며 문맥을 구성 (장거리 의존성 처리에 유리)
    - Decoder: 이전 hidden 하나에 의존 -> Self-Attention(지금까지 생성한 문자들) +
      Cross-Attention(인코더 출력 전체)을 통해 매 시점 필요한 인코더 위치에
      직접 접근 가능 (RNN의 정보 병목 문제 완화)
    """

    def __init__(
        self,
        vocab_size,
        d_model,
        nhead,
        num_encoder_layers,
        num_decoder_layers,
        dim_feedforward,
        dropout=0.1,
        max_len=120,
        pad_idx=0,
    ):
        # 부모 클래스(nn.Module)의 초기화 기능을 실행합니다.
        super().__init__()
        # 스케일링(√d_model)에 사용하기 위해 저장해 둡니다.
        self.d_model = d_model
        # PAD 토큰 인덱스를 저장합니다. (config 기준으로 항상 0)
        self.pad_idx = pad_idx

        # 인코더(원문)와 디코더(번역문) 입력을 벡터로 바꾸는 임베딩입니다.
        # 하나의 문자 사전을 양방향(en<->ko)에 공용으로 사용하므로 임베딩도 공유합니다.
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        # 임베딩에 순서 정보를 더해주는 위치 인코딩 계층입니다.
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        # PyTorch가 제공하는 표준 Transformer(Encoder+Decoder) 모듈입니다.
        # batch_first=True로 입력 텐서 형태를 [배치, 시퀀스, 차원]으로 통일합니다.
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        # 디코더 출력 벡터를 문자 사전 크기의 점수(logits)로 변환하는 선형 계층입니다.
        self.fc_out = nn.Linear(d_model, vocab_size)

    def _make_padding_mask(self, token_ids):
        """PAD 위치를 True로 표시하는 마스크를 만듭니다.
        Attention 계산 시 True인 위치는 무시(주목하지 않음)하게 됩니다."""
        return token_ids == self.pad_idx

    def encode(self, source_ids):
        """입력 문장 전체를 Self-Attention으로 인코딩합니다.

        RNN의 '마지막 hidden 하나'와 달리, 여기서는 입력 길이와 동일한
        [배치, 시퀀스길이, d_model] 크기의 memory(문맥 벡터 시퀀스)를 반환합니다.
        디코더는 이 memory 전체를 Cross-Attention으로 참조합니다.
        """
        # PAD 위치를 인코더 Self-Attention에서 제외하기 위한 마스크입니다.
        src_padding_mask = self._make_padding_mask(source_ids)
        # 문자 인덱스를 임베딩 벡터로 변환한 뒤, 관례적으로 √d_model을 곱해 스케일을 맞춥니다.
        src_embedded = self.token_embedding(source_ids) * math.sqrt(self.d_model)
        # 순서 정보를 더합니다.
        src_embedded = self.positional_encoding(src_embedded)
        # Transformer 인코더 스택을 통과시켜 문맥이 반영된 표현(memory)을 얻습니다.
        memory = self.transformer.encoder(src_embedded, src_key_padding_mask=src_padding_mask)
        # 디코더에서 재사용할 수 있도록 memory와 padding mask를 함께 반환합니다.
        return memory, src_padding_mask

    def decode(self, decoder_input_ids, memory, src_padding_mask):
        """지금까지 생성된(혹은 정답) 디코더 입력 시퀀스를 받아 다음 문자 점수를 계산합니다.

        - Self-Attention: 디코더 입력 시퀀스 내부에서 '미래 위치를 보지 못하도록'
          causal mask(하삼각 마스크)를 적용합니다. (Teacher Forcing 학습 시 필수)
        - Cross-Attention: 인코더의 memory 전체를 참조하여 어느 원문 위치에
          주목할지 학습합니다.
        """
        # 디코더 입력의 PAD 위치를 Self-Attention에서 제외하기 위한 마스크입니다.
        tgt_padding_mask = self._make_padding_mask(decoder_input_ids)
        # 현재 디코더 입력 길이입니다.
        tgt_len = decoder_input_ids.size(1)
        # 미래 시점을 미리 보지 못하도록 하는 하삼각(causal) 마스크를 생성합니다.
        # padding mask(bool)와 타입을 맞추기 위해 float(-inf) 대신 bool 마스크를 직접 만듭니다.
        # True인 위치(대각선 위쪽, 아직 생성되지 않은 미래 시점)는 Attention 계산에서 제외됩니다.
        causal_mask = torch.triu(
            torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=decoder_input_ids.device),
            diagonal=1,
        )
        # 디코더 입력 문자 인덱스를 임베딩 벡터로 변환하고 스케일을 맞춥니다.
        tgt_embedded = self.token_embedding(decoder_input_ids) * math.sqrt(self.d_model)
        # 순서 정보를 더합니다.
        tgt_embedded = self.positional_encoding(tgt_embedded)
        # Transformer 디코더 스택을 통과시킵니다.
        # (Self-Attention with causal mask) -> (Cross-Attention with encoder memory) -> FeedForward
        decoder_output = self.transformer.decoder(
            tgt_embedded,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        # 각 시점의 디코더 출력을 문자별 점수(logits)로 변환합니다.
        logits = self.fc_out(decoder_output)
        # 학습에는 logits가 필요하고, 다음 단계 생성에는 memory를 계속 재사용합니다.
        return logits

    def forward(self, source_ids, decoder_input_ids):
        """학습(Teacher Forcing) 시 사용하는 순전파입니다.
        기존 Seq2SeqTranslator.forward와 동일한 시그니처를 유지하여
        train.py의 손실 계산 코드를 그대로 재사용할 수 있도록 했습니다."""
        # 인코더가 입력 문장 전체를 문맥 벡터 시퀀스(memory)로 변환합니다.
        memory, src_padding_mask = self.encode(source_ids)
        # 디코더가 정답 문장의 이전 글자들을 한 번에 입력받아(Teacher Forcing)
        # 모든 시점의 다음 글자 점수를 병렬로 예측합니다. (RNN처럼 한 글자씩 반복할 필요 없음)
        logits = self.decode(decoder_input_ids, memory, src_padding_mask)
        # 문자별 점수 텐서를 반환합니다.
        return logits
