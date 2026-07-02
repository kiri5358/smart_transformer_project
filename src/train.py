"""번역 모델을 학습하고 모델 파일을 저장하는 실행 파일입니다."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    DATA_PATH,
    MODEL_PATH,
    META_PATH,
    D_MODEL,
    NUM_HEADS,
    NUM_ENCODER_LAYERS,
    NUM_DECODER_LAYERS,
    DIM_FEEDFORWARD,
    DROPOUT,
    MAX_SEQ_LEN,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
)
from src.data_utils import load_translation_pairs, build_vocab, TranslationDataset, collate_batch
from src.model import TransformerTranslator


def train_model(epochs=EPOCHS):
    """CSV 번역 데이터를 사용하여 Transformer 번역 모델을 학습합니다."""
    # CUDA GPU를 사용할 수 있으면 GPU를 사용하고, 없으면 CPU를 사용합니다.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # CSV 파일에서 양방향 번역 학습 쌍을 읽습니다.
    pairs = load_translation_pairs(DATA_PATH)
    # 학습 데이터에 등장하는 문자 기반 사전을 생성합니다.
    char2idx, idx2char = build_vocab(pairs)
    # 문자 사전 크기를 계산합니다.
    vocab_size = len(char2idx)
    # PyTorch Dataset 객체를 생성합니다.
    dataset = TranslationDataset(pairs, char2idx)
    # DataLoader는 데이터를 배치 단위로 섞어서 모델에 공급합니다.
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)

    # Transformer 번역 모델을 생성하고 연산 장치로 이동합니다.
    model = TransformerTranslator(
        vocab_size=vocab_size,
        d_model=D_MODEL,
        nhead=NUM_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        max_len=MAX_SEQ_LEN,
        pad_idx=char2idx["<PAD>"],
    ).to(device)

    # PAD 토큰은 실제 정답 문자가 아니므로 손실 계산에서 제외합니다.
    criterion = nn.CrossEntropyLoss(ignore_index=char2idx["<PAD>"])
    # Adam 옵티마이저는 학습률을 자동 보정하며 안정적으로 학습되는 편입니다.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)

    # 지정한 epoch 수만큼 반복 학습합니다.
    for epoch in range(1, epochs + 1):
        # 모델을 학습 모드로 전환합니다. (Dropout이 활성화됩니다.)
        model.train()
        # epoch별 손실 합계를 저장할 변수를 초기화합니다.
        total_loss = 0.0
        # DataLoader에서 미니배치를 하나씩 가져옵니다.
        for source_ids, decoder_input_ids, decoder_target_ids in loader:
            # 입력 텐서를 연산 장치로 이동합니다.
            source_ids = source_ids.to(device)
            # 디코더 입력 텐서를 연산 장치로 이동합니다.
            decoder_input_ids = decoder_input_ids.to(device)
            # 디코더 정답 텐서를 연산 장치로 이동합니다.
            decoder_target_ids = decoder_target_ids.to(device)
            # 이전 배치에서 계산된 기울기를 초기화합니다.
            optimizer.zero_grad()
            # 모델이 각 위치의 다음 문자를 예측하도록 순전파를 실행합니다.
            # (Teacher Forcing: 디코더 입력 전체를 한 번에 넣어 모든 시점을 병렬로 예측)
            logits = model(source_ids, decoder_input_ids)
            # CrossEntropyLoss는 [배치*시간, 클래스수] 형태의 입력을 기대하므로 형태를 변경합니다.
            loss = criterion(logits.reshape(-1, logits.size(-1)), decoder_target_ids.reshape(-1))
            # 손실값을 기준으로 역전파를 수행하여 기울기를 계산합니다.
            loss.backward()
            # Transformer는 학습 초반 기울기가 크게 튀는 경우가 있어 클리핑이 특히 중요합니다.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # 옵티마이저가 모델 가중치를 업데이트합니다.
            optimizer.step()
            # 현재 배치 손실을 누적합니다.
            total_loss += loss.item()
        # 20 epoch마다 학습 손실을 출력하여 학습 상황을 확인합니다.
        if epoch == 1 or epoch % 20 == 0:
            print(f"Epoch {epoch:03d}/{epochs} | loss={total_loss / len(loader):.4f}")

    # 모델 저장 폴더가 없으면 생성합니다.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # 학습된 모델 가중치를 저장합니다.
    torch.save(model.state_dict(), MODEL_PATH)
    # 추론에 필요한 문자 사전과 하이퍼파라미터를 함께 저장합니다.
    # (모델 구조를 그대로 복원하려면 학습 때 사용한 하이퍼파라미터가 모두 필요합니다.)
    torch.save(
        {
            "char2idx": char2idx,
            "idx2char": idx2char,
            "d_model": D_MODEL,
            "nhead": NUM_HEADS,
            "num_encoder_layers": NUM_ENCODER_LAYERS,
            "num_decoder_layers": NUM_DECODER_LAYERS,
            "dim_feedforward": DIM_FEEDFORWARD,
            "dropout": DROPOUT,
            "max_len": MAX_SEQ_LEN,
        },
        META_PATH,
    )
    # 저장 완료 메시지를 출력합니다.
    print(f"모델 저장 완료: {MODEL_PATH}")
    # 학습된 모델 객체와 메타 정보를 반환합니다.
    return model, char2idx, idx2char


if __name__ == "__main__":
    # 이 파일을 직접 실행할 때 모델 학습을 시작합니다.
    train_model()
