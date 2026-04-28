from pathlib import Path
import pandas as pd
import numpy as np
import sys
import json
import torch
import joblib
import os

sensor_cols = [
    'Header',
    'thigh_Accel_X', 'thigh_Accel_Y', 'thigh_Accel_Z',
    'thigh_Gyro_X', 'thigh_Gyro_Y', 'thigh_Gyro_Z',
    'trunk_Accel_X', 'trunk_Accel_Y', 'trunk_Accel_Z',
    'trunk_Gyro_X', 'trunk_Gyro_Y', 'trunk_Gyro_Z',
]

feature_cols = sensor_cols + [
    'Height', 'Weight'
]

in_cols = [
    'Time(s)',
    'Thigh acc X(m/s^2)', 'Thigh acc Y(m/s^2)', 'Thigh acc Z(m/s^2)',
    'Thigh gyro X(deg/s)', 'Thigh gyro Y(deg/s)', 'Thigh gyro Z(deg/s)',
    'Pelvis acc X(m/s^2)', 'Pelvis acc Y(m/s^2)', 'Pelvis acc Z(m/s^2)',
    'Pelvis gyro X(deg/s)','Pelvis gyro Y(deg/s)','Pelvis gyro Z(deg/s)',
]

def main():
    argv = sys.argv
    print(f"sys.argv={sys.argv}")
    if len(sys.argv) < 3:
        print("[Error] too few arguments, usage: serving.py <<model base directory>> <<input file>>")
        return

    ## 모델 로드
    import torch
    from model import GaitLSTM
    model_base_dir = Path(argv[1])

    scaler_x = joblib.load(model_base_dir / 'scaler_x_v5.joblib')
    scaler_y = joblib.load(model_base_dir / 'scaler_y_v5.joblib')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GaitLSTM(dynamic_input_size=12, static_input_size=2).to(device)
    model.load_state_dict(torch.load(model_base_dir / 'gait_lstm_v5.pth', map_location=device))
    model.eval()

    ## 센서 데이터 불러오기, rename column
    data_base_dir = Path(argv[2])

    try: 
        df_imu = pd.read_csv(data_base_dir, dtype=np.float32)        
        df_imu = df_imu[in_cols]
    except Exception as e:
        print(f"error occurs {e}")
        return

    df_imu.columns = sensor_cols

    print(df_imu.head())
    ## ----------------------------------


    ## 몸무게 반영
    with open('config.json', 'r') as file:
        data = json.load(file)
        df_imu['Height'] = [data['Height']] * len(df_imu['thigh_Accel_X'])
        df_imu['Weight'] = [data['Weight']] * len(df_imu['thigh_Accel_X'])
    ## ----------------------------------

    ## low pass filter
    from filter import apply_lowpass_filter

    for col in sensor_cols:
        df_imu[col] = apply_lowpass_filter(df_imu[col].values, cutoff=10)
    ## ----------------------------------


    ## 인퍼런스 데이터 세트 준비 및 예측
    from torch.utils.data import Dataset, DataLoader
    from dataset import GaitInferenceDataset
    BATCH_SIZE = 128

    ### 스케일러 적용 (헤더 제외)
    actual_features = [col for col in feature_cols if col != 'Header']
    df_imu[actual_features] = scaler_x.transform(df_imu[actual_features])
    inference_dataset = GaitInferenceDataset(df_imu)
    test_loader = DataLoader(inference_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model.eval()
    results = []

    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 3:
                inputs, labels, times = batch
            else:
                ### 인퍼런스용은 여기
                inputs, times = batch

            inputs = inputs.to(device)
            x_dynamic = inputs[:, :, :12]
            x_static = inputs[:, -1, 12:]
            ### 모델 예측
            outputs = model(x_dynamic, x_static)

            ### 결과 저장 (시간, 예측값)
            for t, p in zip(times.numpy(), outputs.cpu().numpy()):
                results.append({'Time': t, 'Prediction': p[0]})
    ## ----------------------------------


    ## 결과 분석 및 시각화
    import matplotlib.pyplot as plt

    ### 데이터 추출
    preds_scaled = np.array([r['Prediction'] for r in results]).reshape(-1, 1)
    times = np.array([r['Time'] for r in results])
    
    ### 역스케일링 및 물리 값 복구 (KFM/KAM)
    weight_val = float(data['Weight'])
    height_val = float(data['Height'])
    
    ### scaler_y로 정규화 해제 후, 사용자 키/몸무게 반영
    preds_unscaled = scaler_y.inverse_transform(preds_scaled).flatten()
    preds_physical = preds_unscaled * weight_val * height_val

    ### 통계치 계산
    stats = {
        "Mean (평균)": np.mean(preds_physical),
        "Max (최대)": np.max(preds_physical),
        "Min (최소)": np.min(preds_physical),
        "Var (분산)": np.var(preds_physical)
    }

    ### 터미널 출력
    print("\n" + "="*30)
    print("📊 Inference Result Statistics")
    print("="*30)
    for key, val in stats.items():
        print(f"{key}: {val:.4f}")
    print("="*30)

    ### 그래프 생성
    plt.figure(figsize=(12, 6))
    plt.plot(times, preds_physical, label='Predicted KFM', color='#2ecc71', linewidth=2)
    
    ### 그래프 꾸미기
    plt.title(f'Gait Analysis Result (Weight: {weight_val}kg, Height: {height_val}m)', fontsize=15)
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('KFM (Nm)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    ### 결과 저장 및 출력
    output_path = "inference_result.png"
    plt.savefig(output_path)
    print(f"✅ 그래프가 '{output_path}'로 저장되었습니다.")
    ## ----------------------------------

if __name__ == "__main__":
    main()