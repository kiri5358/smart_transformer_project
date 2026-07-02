"""프로젝트 전체에서 공통으로 사용하는 설정값을 관리하는 파일입니다."""

from pathlib import Path

# 현재 config.py 파일의 상위 폴더(src)의 상위 폴더를 프로젝트 루트로 지정합니다.
# 예: smart_translator_project/src/config.py -> smart_translator_project 폴더 저장 처리
BASE_DIR = Path(__file__).resolve().parent.parent

# 학습 데이터 CSV 파일 경로를 지정합니다.
DATA_PATH = BASE_DIR / "data" / "translation_pairs.csv"

# 학습된 PyTorch 모델 파일이 저장될 경로를 지정합니다.
MODEL_PATH = BASE_DIR / "models" / "smart_translator.pt"

# 문자 사전, 문장 최대 길이, 하이퍼파라미터 등 메타 정보를 함께 저장할 경로입니다.
META_PATH = BASE_DIR / "models" / "translator_meta.pt"

# ------------------------------------------------------
# Transformer 모델 하이퍼파라미터
# (기존 Seq2Seq의 EMBED_SIZE, HIDDEN_SIZE를 대체합니다.)
# ------------------------------------------------------

# 인코더/디코더 내부에서 토큰을 표현하는 벡터 차원입니다.
# Multi-Head Attention의 head 수(NUM_HEADS)로 나누어떨어져야 합니다.
D_MODEL = 128

# Multi-Head Attention에서 사용할 head 개수입니다.
# D_MODEL을 여러 개의 작은 부분공간으로 나누어 서로 다른 관점에서 문맥을 봅니다.
NUM_HEADS = 4

# 인코더 레이어를 몇 겹 쌓을지 결정합니다.
NUM_ENCODER_LAYERS = 3

# 디코더 레이어를 몇 겹 쌓을지 결정합니다.
NUM_DECODER_LAYERS = 3

# Feed-Forward 서브레이어의 은닉 차원입니다. 보통 D_MODEL의 2~4배로 설정합니다.
DIM_FEEDFORWARD = 256

# 과적합을 줄이기 위한 드롭아웃 비율입니다. 학습 데이터가 적을수록 중요합니다.
DROPOUT = 0.1

# Positional Encoding이 지원해야 하는 최대 시퀀스 길이입니다.
# 방향 토큰(<EN2KO> 등)이 붙은 입력 문장과 MAX_OUTPUT_LEN을 모두 넉넉히 포함해야 합니다.
MAX_SEQ_LEN = 120

# 학습 반복 횟수입니다.
# Transformer는 RNN보다 데이터당 정보량이 적게 전달되는 경향이 있어
# 작은 데이터셋에서는 기존보다 epoch를 늘려 충분히 학습시키는 것이 좋습니다.
EPOCHS = 300

# 한 번에 학습할 데이터 묶음 크기입니다.
# 작은 데이터셋이므로 16 정도로 설정하여 빠르게 학습되도록 합니다.
BATCH_SIZE = 16

# 학습률입니다.
# 옵티마이저가 가중치를 얼마나 크게 수정할지 결정합니다.
# Transformer는 RNN보다 학습이 불안정해지기 쉬워 기존보다 낮은 값을 사용합니다.
LEARNING_RATE = 0.0005

# 번역 결과를 생성할 때 최대 몇 글자까지 만들지 결정합니다.
MAX_OUTPUT_LEN = 60

# 특수 토큰입니다.
# PAD는 길이를 맞추기 위한 빈 칸, SOS는 디코더 시작, EOS는 문장 종료, UNK는 사전에 없는 문자입니다.
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
