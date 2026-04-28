import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

ENV_WINDOW_SIZE = 40

class GaitInferenceDataset(Dataset):
    def __init__(self, df_x, df_y=None, window_size=ENV_WINDOW_SIZE):
        # 1. Feature 추출 (Header 제외)
        self.x = df_x.drop(columns=['Header']).values.astype('float32')
        self.window_size = window_size

        # 2. Header 저장 (인퍼런스 후 시간축 정렬용)
        self.headers = df_x['Header'].values

        # 3. Label 처리 (있을 수도, 없을 수도 있음)
        self.y = None
        if df_y is not None:
            # df_y에 Header가 있다면 제거하고 값만 추출
            if 'Header' in df_y.columns:
                self.y = df_y.drop(columns=['Header']).values.astype('float32')
            else:
                self.y = df_y.values.astype('float32')

        # 4. 유효 인덱스 계산 (Gap 필터링)
        # 인퍼런스에서도 데이터가 끊긴 구간을 가로질러 윈도우를 만들면 안 됩니다.
        time_diffs = self.headers[window_size - 1:] - self.headers[:-window_size + 1]
        self.valid_indices = np.where(time_diffs < (window_size * 0.005 + 0.01))[0]

        print(f"🚀 인퍼런스 데이터 준비 완료: 총 {len(self.valid_indices)}개 윈도우")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        start_idx = self.valid_indices[idx]
        window = self.x[start_idx : start_idx + self.window_size]

        # 인퍼런스 시점의 타임스탬프 (윈도우의 마지막 프레임 기준)
        current_time = self.headers[start_idx + self.window_size - 1]

        # 정답이 있는 경우 (테스트용)
        if self.y is not None:
            label = self.y[start_idx + self.window_size - 1]
            return torch.FloatTensor(window), torch.FloatTensor(label), current_time

        # 정답이 없는 경우 (순수 예측용)
        return torch.FloatTensor(window), current_time