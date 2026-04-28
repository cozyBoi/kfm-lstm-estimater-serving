import torch
import torch.nn as nn
import torch.nn.functional as F

class AlphaAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(AlphaAttention, self).__init__()

        # 가중치를 계산하기 위한 신경망
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output):
        # lstm_output size: (batch_size, seq_len, hidden_dim)

        # 1. 각 타임스텝에 대한 점수(score) 계산
        attn_weights = self.attn(lstm_output) # (batch_size, seq_len, 1)

        # 2. 소프트맥스를 통해 가중치 합이 1이 되도록 정규화
        attn_weights = F.softmax(attn_weights, dim=1)

        # 3. 가중치를 원래 출력에 곱하여 합산 (Context Vector 생성)
        context_vector = torch.sum(attn_weights * lstm_output, dim=1)

        return context_vector, attn_weights

class GaitLSTM(nn.Module):
    def __init__(self, dynamic_input_size, static_input_size=2, hidden_size=128, num_layers=2, dropout=0.3):
        super(GaitLSTM, self).__init__()

        # 1. IMU 데이터(12개)를 처리할 LSTM
        self.lstm = nn.LSTM(
            input_size=dynamic_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.attention = AlphaAttention(hidden_size * 2)
        self.bn = nn.BatchNorm1d(hidden_size * 2)

        # 2. FC 레이어: (LSTM 출력 + 신체조건 2개)를 입력으로 받음
        # 입력 차원: (hidden_size * 2) + 2
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2 + static_input_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x_dynamic, x_static):
        # x_dynamic: (batch, seq_len, 12) -> IMU 데이터
        # x_static: (batch, 2) -> Height, Weight

        # LSTM 및 Attention 처리
        lstm_out, _ = self.lstm(x_dynamic)
        context_vector, weights = self.attention(lstm_out)
        out = self.bn(context_vector)

        # 결합 (Concatenate): 움직임 정보와 신체 정보를 합침
        # out: (batch, hidden_size * 2 + 2)
        combined = torch.cat((out, x_static), dim=1)

        # 최종 예측
        final_out = self.fc(combined)
        return final_out