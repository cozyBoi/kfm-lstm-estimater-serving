from scipy import signal

def apply_lowpass_filter(data, cutoff=10, fs=200, order=4):
    """
    data: 필터링할 데이터 (Series 또는 Array)
    cutoff: 차단 주파수 (Hz)
    fs: 샘플링 주파수 (Hz)
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)

    # filtfilt는 위상 지연(Phase shift)을 없애기 위해 앞뒤로 두 번 필터링함
    filtered_data = signal.filtfilt(b, a, data)
    return filtered_data