"""
CCA AAD - 支持HRTF双声道 + 多EEG lag参数测试
"""

import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt
from sklearn.cross_decomposition import CCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path


def bandpass_filter(data, lowcut=1.0, highcut=9.0, fs=64.0, order=4):
    """1-9 Hz bandpass filter for linear AAD methods"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=0)


def load_subject_data_hrtf(mat_file, fs=64.0):
    """
    加载HRTF双声道数据

    wavA/wavB 可能是:
    - (3200, 1) 单声道
    - (3200, 2) HRTF双声道 (左耳, 右耳)

    处理方式: 双声道平均成单声道
    """
    data = sio.loadmat(mat_file, struct_as_record=False, squeeze_me=True)
    data_struct = data['data']

    def process_audio(trial):
        """处理音频：如果是双声道则平均"""
        if trial.ndim == 1:
            return trial.reshape(-1, 1)
        elif trial.ndim == 2:
            if trial.shape[1] == 2:
                # HRTF双声道 -> 平均成单声道
                return ((trial[:, 0] + trial[:, 1]) / 2).reshape(-1, 1)
            elif trial.shape[1] == 1:
                return trial
            else:
                # 多于2个声道，取平均
                return np.mean(trial, axis=1, keepdims=True)
        return trial.reshape(-1, 1)

    def preprocess_eeg(trial_list):
        """预处理EEG"""
        processed = []
        for trial in trial_list:
            t = trial.reshape(-1, 1) if trial.ndim == 1 else trial

            # 滤波 (1-9 Hz)
            t = bandpass_filter(t, lowcut=1.0, highcut=9.0, fs=fs)

            # 异常值裁剪
            for ch in range(t.shape[1]):
                p1 = np.percentile(t[:, ch], 1)
                p99 = np.percentile(t[:, ch], 99)
                t[:, ch] = np.clip(t[:, ch], p1, p99)

            # 标准化
            t = (t - np.mean(t, axis=0)) / (np.std(t, axis=0) + 1e-8)

            processed.append(t)
        return processed

    def preprocess_audio(trial_list):
        """预处理音频（含双声道处理）"""
        processed = []
        for trial in trial_list:
            # 处理双声道
            t = process_audio(trial)

            # 滤波 (1-9 Hz)
            t = bandpass_filter(t, lowcut=1.0, highcut=9.0, fs=fs)

            # 标准化
            t = (t - np.mean(t, axis=0)) / (np.std(t, axis=0) + 1e-8)

            processed.append(t)
        return processed

    # 加载数据
    if np.ndim(data_struct.eeg) == 0:
        eeg_list = [data_struct.eeg]
        wavA_list = [data_struct.wavA]
        wavB_list = [data_struct.wavB]
    else:
        eeg_list = list(data_struct.eeg)
        wavA_list = list(data_struct.wavA)
        wavB_list = list(data_struct.wavB)

    # 打印原始音频形状（调试用）
    if len(wavA_list) > 0:
        sample_wavA = wavA_list[0]
        if hasattr(sample_wavA, 'shape'):
            print(f"    原始wavA形状: {sample_wavA.shape}", end="")
            if len(sample_wavA.shape) == 2 and sample_wavA.shape[1] == 2:
                print(" -> HRTF双声道，将平均处理")
            else:
                print(" -> 单声道")

    eeg = preprocess_eeg(eeg_list)
    wavA = preprocess_audio(wavA_list)
    wavB = preprocess_audio(wavB_list)

    return eeg, wavA, wavB


def build_hankel_anticausal(signal, n_lags):
    """用于EEG decoder - 使用未来样本"""
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)

    n_samples, n_channels = signal.shape
    n_valid = n_samples - n_lags + 1

    hankel_list = []
    for lag in range(n_lags):
        hankel_list.append(signal[lag:lag + n_valid, :])

    return np.hstack(hankel_list)


def build_hankel_causal(signal, n_lags):
    """用于Audio encoder - 使用过去样本"""
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)

    n_samples, n_channels = signal.shape
    n_valid = n_samples - n_lags + 1

    hankel_list = []
    for lag in range(n_lags):
        start_idx = n_lags - 1 - lag
        end_idx = start_idx + n_valid
        hankel_list.append(signal[start_idx:end_idx, :])

    return np.hstack(hankel_list)


def train_cca_model(train_eeg_list, train_attended_env_list,
                    n_lags_eeg=16, n_lags_audio=80,
                    n_pca_components=60, n_cca_components=5, verbose=True):
    """训练CCA模型"""
    train_eeg_hankel_all = []
    train_env_hankel_all = []

    for eeg, env in zip(train_eeg_list, train_attended_env_list):
        eeg_hankel = build_hankel_anticausal(eeg, n_lags_eeg)
        env_hankel = build_hankel_causal(env, n_lags_audio)

        offset = n_lags_audio - n_lags_eeg
        if offset > 0:
            eeg_hankel = eeg_hankel[offset:, :]
        elif offset < 0:
            env_hankel = env_hankel[-offset:, :]

        min_len = min(len(eeg_hankel), len(env_hankel))
        train_eeg_hankel_all.append(eeg_hankel[:min_len])
        train_env_hankel_all.append(env_hankel[:min_len])

    train_eeg_concat = np.vstack(train_eeg_hankel_all)
    train_env_concat = np.vstack(train_env_hankel_all)

    if verbose:
        print(f"    训练数据: EEG={train_eeg_concat.shape}, Env={train_env_concat.shape}")

    scaler_eeg = StandardScaler()
    scaler_env = StandardScaler()
    train_eeg_scaled = scaler_eeg.fit_transform(train_eeg_concat)
    train_env_scaled = scaler_env.fit_transform(train_env_concat)

    actual_n_pca = min(n_pca_components, train_eeg_scaled.shape[1], train_eeg_scaled.shape[0])
    pca = PCA(n_components=actual_n_pca)
    train_eeg_pca = pca.fit_transform(train_eeg_scaled)

    if verbose:
        print(f"    PCA: {train_eeg_scaled.shape[1]} -> {actual_n_pca} (解释方差: {sum(pca.explained_variance_ratio_) * 100:.1f}%)")

    actual_n_cca = min(n_cca_components, train_eeg_pca.shape[1], train_env_scaled.shape[1])
    cca = CCA(n_components=actual_n_cca, max_iter=1000)
    cca.fit(train_eeg_pca, train_env_scaled)

    return cca, scaler_eeg, scaler_env, pca, n_lags_eeg, n_lags_audio


def get_cca_correlations(cca, scaler_eeg, scaler_env, pca,
                         n_lags_eeg, n_lags_audio,
                         eeg, audio_env):
    """计算EEG和audio之间的CCA相关系数"""
    eeg_hankel = build_hankel_anticausal(eeg, n_lags_eeg)
    env_hankel = build_hankel_causal(audio_env, n_lags_audio)

    offset = n_lags_audio - n_lags_eeg
    if offset > 0:
        eeg_hankel = eeg_hankel[offset:, :]
    elif offset < 0:
        env_hankel = env_hankel[-offset:, :]

    min_len = min(len(eeg_hankel), len(env_hankel))
    if min_len < 10:
        return np.zeros(cca.n_components)

    eeg_hankel = eeg_hankel[:min_len]
    env_hankel = env_hankel[:min_len]

    eeg_scaled = scaler_eeg.transform(eeg_hankel)
    env_scaled = scaler_env.transform(env_hankel)
    eeg_pca = pca.transform(eeg_scaled)

    proj_eeg = eeg_pca @ cca.x_weights_
    proj_env = env_scaled @ cca.y_weights_

    correlations = []
    for i in range(cca.n_components):
        std_eeg = np.std(proj_eeg[:, i])
        std_env = np.std(proj_env[:, i])

        if std_eeg > 1e-10 and std_env > 1e-10:
            corr = np.corrcoef(proj_eeg[:, i], proj_env[:, i])[0, 1]
            correlations.append(corr if not np.isnan(corr) else 0.0)
        else:
            correlations.append(0.0)

    return np.array(correlations)


def train_lda_classifier(cca, scaler_eeg, scaler_env, pca,
                         n_lags_eeg, n_lags_audio,
                         train_eeg_list, train_wavA_list, train_wavB_list, verbose=True):
    """训练LDA分类器"""
    X_lda = []
    y_lda = []

    for eeg, wavA, wavB in zip(train_eeg_list, train_wavA_list, train_wavB_list):
        rho_A = get_cca_correlations(cca, scaler_eeg, scaler_env, pca,
                                     n_lags_eeg, n_lags_audio, eeg, wavA)
        rho_B = get_cca_correlations(cca, scaler_eeg, scaler_env, pca,
                                     n_lags_eeg, n_lags_audio, eeg, wavB)

        feature_diff = rho_A - rho_B

        X_lda.append(feature_diff)
        y_lda.append(1)

        X_lda.append(-feature_diff)
        y_lda.append(0)

    X_lda = np.array(X_lda)
    y_lda = np.array(y_lda)

    lda = LinearDiscriminantAnalysis()
    lda.fit(X_lda, y_lda)

    train_acc = np.mean(lda.predict(X_lda) == y_lda)
    if verbose:
        print(f"    LDA训练准确率: {train_acc * 100:.1f}%")

    return lda


def test_trial(cca, lda, scaler_eeg, scaler_env, pca,
               n_lags_eeg, n_lags_audio,
               test_eeg, test_wavA, test_wavB,
               window_size_sec=None, fs=64):
    """测试单个trial"""
    if window_size_sec is None:
        rho_A = get_cca_correlations(cca, scaler_eeg, scaler_env, pca,
                                     n_lags_eeg, n_lags_audio, test_eeg, test_wavA)
        rho_B = get_cca_correlations(cca, scaler_eeg, scaler_env, pca,
                                     n_lags_eeg, n_lags_audio, test_eeg, test_wavB)

        feature_diff = rho_A - rho_B
        decision = lda.predict(feature_diff.reshape(1, -1))[0]
        return [decision]

    window_samples = int(window_size_sec * fs)
    n_samples = test_eeg.shape[0]
    decisions = []

    for start in range(0, n_samples - window_samples + 1, window_samples):
        end = start + window_samples

        rho_A = get_cca_correlations(cca, scaler_eeg, scaler_env, pca,
                                     n_lags_eeg, n_lags_audio,
                                     test_eeg[start:end], test_wavA[start:end])
        rho_B = get_cca_correlations(cca, scaler_eeg, scaler_env, pca,
                                     n_lags_eeg, n_lags_audio,
                                     test_eeg[start:end], test_wavB[start:end])

        feature_diff = rho_A - rho_B
        decision = lda.predict(feature_diff.reshape(1, -1))[0]
        decisions.append(decision)

    return decisions


def run_single_subject(eeg_all, wavA_all, wavB_all, subj_idx,
                       n_lags_eeg, n_lags_audio, n_pca, n_cca,
                       window_size_sec, fs=64, verbose=False):
    """对单个subject运行LOSO-CV"""
    subj_decisions = []

    for test_idx in range(len(eeg_all)):
        train_eeg = [x for i, x in enumerate(eeg_all) if i != test_idx]
        train_wavA = [x for i, x in enumerate(wavA_all) if i != test_idx]
        train_wavB = [x for i, x in enumerate(wavB_all) if i != test_idx]

        cca, s_eeg, s_env, pca_model, _, _ = train_cca_model(
            train_eeg, train_wavA,
            n_lags_eeg=n_lags_eeg, n_lags_audio=n_lags_audio,
            n_pca_components=n_pca, n_cca_components=n_cca,
            verbose=verbose
        )

        lda = train_lda_classifier(
            cca, s_eeg, s_env, pca_model,
            n_lags_eeg, n_lags_audio,
            train_eeg, train_wavA, train_wavB,
            verbose=verbose
        )

        decisions = test_trial(
            cca, lda, s_eeg, s_env, pca_model,
            n_lags_eeg, n_lags_audio,
            eeg_all[test_idx], wavA_all[test_idx], wavB_all[test_idx],
            window_size_sec, fs
        )

        subj_decisions.extend(decisions)

        if verbose and (test_idx + 1) % 20 == 0:
            current_acc = np.mean(subj_decisions) * 100
            print(f"    Trial {test_idx + 1}/{len(eeg_all)}: {current_acc:.1f}%")

    return np.mean(subj_decisions)


def run_multi_lag_test(data_dir, n_subjects=18, window_size_sec=None,
                       eeg_lags_list=[12, 14, 16], n_lags_audio=80,
                       n_pca=80, n_cca=5, file_suffix='_data_preproc_HRTF.mat'):
    """
    对每个subject测试多个EEG lag值

    参数:
        eeg_lags_list: 要测试的n_lags_eeg值列表
        file_suffix: 文件后缀，如 '_data_preproc_HRTF.mat' 或 '_data_preproc.mat'
    """
    data_dir = Path(data_dir)
    fs = 64

    print(f"\n{'=' * 70}")
    print(f"CCA AAD - HRTF双声道 + 多EEG Lag参数测试")
    print(f"{'=' * 70}")
    print(f"参数:")
    print(f"  - 文件后缀: {file_suffix}")
    print(f"  - EEG lags 测试值: {eeg_lags_list} samples")
    print(f"  - Audio lags: {n_lags_audio} samples ({n_lags_audio / fs * 1000:.0f}ms)")
    print(f"  - PCA: {n_pca}, CCA: {n_cca}")
    print(f"  - Decision window: {window_size_sec}s" if window_size_sec else "  - Decision window: 整个trial")
    print(f"{'=' * 70}\n")

    # 存储所有结果
    all_results = {lag: {} for lag in eeg_lags_list}

    for subj_idx in range(1, n_subjects + 1):
        file_path = data_dir / f'S{subj_idx}{file_suffix}'

        if not file_path.exists():
            print(f"跳过 S{subj_idx}: 文件不存在 ({file_path.name})")
            continue

        print(f"\n{'=' * 50}")
        print(f"处理 S{subj_idx}...")
        print(f"{'=' * 50}")

        eeg_all, wavA_all, wavB_all = load_subject_data_hrtf(file_path)
        print(f"  加载: {len(eeg_all)} trials, EEG={eeg_all[0].shape}, Audio={wavA_all[0].shape}")

        for n_lags_eeg in eeg_lags_list:
            print(f"\n  测试 n_lags_eeg={n_lags_eeg} ({n_lags_eeg / fs * 1000:.0f}ms)...")

            acc = run_single_subject(
                eeg_all, wavA_all, wavB_all, subj_idx,
                n_lags_eeg, n_lags_audio, n_pca, n_cca,
                window_size_sec, fs, verbose=False
            )

            all_results[n_lags_eeg][subj_idx] = acc
            print(f"    准确率: {acc * 100:.2f}%")

    # 打印汇总结果
    print(f"\n\n{'=' * 70}")
    print(f"汇总结果")
    print(f"{'=' * 70}")

    # 表头
    header = "Subject |"
    for lag in eeg_lags_list:
        header += f" lag={lag:2d} |"
    print(header)
    print("-" * len(header))

    # 每个subject的结果
    all_subj_ids = sorted(set().union(*[r.keys() for r in all_results.values()]))

    for subj_idx in all_subj_ids:
        row = f"  S{subj_idx:2d}   |"
        for lag in eeg_lags_list:
            if subj_idx in all_results[lag]:
                acc = all_results[lag][subj_idx] * 100
                row += f" {acc:5.1f}% |"
            else:
                row += f"   N/A  |"
        print(row)

    # 平均值
    print("-" * len(header))
    avg_row = " 平均    |"
    for lag in eeg_lags_list:
        accs = list(all_results[lag].values())
        if accs:
            avg_acc = np.mean(accs) * 100
            avg_row += f" {avg_acc:5.1f}% |"
        else:
            avg_row += f"   N/A  |"
    print(avg_row)

    print(f"{'=' * 70}\n")

    # 保存结果到CSV
    import pandas as pd

    # 构建DataFrame
    rows = []
    for subj_idx in all_subj_ids:
        row_data = {'Subject': f'S{subj_idx}'}
        for lag in eeg_lags_list:
            if subj_idx in all_results[lag]:
                row_data[f'lag_{lag}'] = all_results[lag][subj_idx] * 100
            else:
                row_data[f'lag_{lag}'] = None
        rows.append(row_data)

    # 添加平均行
    avg_row = {'Subject': '平均'}
    for lag in eeg_lags_list:
        accs = list(all_results[lag].values())
        avg_row[f'lag_{lag}'] = np.mean(accs) * 100 if accs else None
    rows.append(avg_row)

    df = pd.DataFrame(rows)

    # 保存CSV
    csv_path = data_dir / 'CCA_AAD_results.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig', float_format='%.2f')
    print(f"✓ 结果已保存到: {csv_path}")

    return all_results


if __name__ == '__main__':
    # 修改为你的数据路径
    DATA_PATH = Path(r'Y:\students\Li_Zhaoyang\Data for DTU KUL\Data for DTU\DTU\DATA_prepared_Li')

    # 测试多个EEG lag值
    results = run_multi_lag_test(
        DATA_PATH,
        n_subjects=18,
        window_size_sec=30,           # 用整个trial
        eeg_lags_list=[12, 14, 16],     # 测试这3个值
        n_lags_audio=80,
        n_pca=80,
        n_cca=5,
        file_suffix='_data_preproc_HRTF.mat'  # HRTF文件后缀
    )