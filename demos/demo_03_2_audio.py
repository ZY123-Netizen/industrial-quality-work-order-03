# -*- coding: utf-8 -*-
"""工单03-2 水泵音频异常检测与跨工况泛化 — 可运行 DEMO（SYNTHETIC）

黑窗口打印 5 项任务流程；可视化窗口展示：
  波形、STFT 频谱、Mel 频谱、MFCC 特征图、正常/异常对比、噪声鲁棒性
"""
import sys
import os
import numpy as np
import cv2
from scipy import signal
from scipy.fftpack import dct
from common import banner, step, kv, make_pump_audio, cv2_put_cn, show_window, pause_exit


def stft_mag(x, sr, nperseg=512):
    f, t, Z = signal.stft(x, fs=sr, nperseg=nperseg)
    return f, t, np.abs(Z)


def mel_spectrogram(x, sr, n_mels=40, nperseg=512):
    f, t, Z = signal.stft(x, fs=sr, nperseg=nperseg)
    power = np.abs(Z) ** 2
    # 简化的 Mel 三角滤波器组（演示用）
    def hz2mel(hz):
        return 2595 * np.log10(1 + hz / 700.0)
    def mel2hz(m):
        return 700 * (10 ** (m / 2595.0) - 1)
    mel_pts = np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    bins = np.floor(hz_pts / (sr / nperseg)).astype(int)
    mel = np.zeros((n_mels, power.shape[1]), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(max(left, 0), min(right, power.shape[0])):
            if k <= center and center > left:
                w = (k - left) / max(center - left, 1)
            else:
                w = (right - k) / max(right - center, 1)
            mel[m - 1] += power[k] * max(w, 0)
    return np.log1p(mel * 1000), t


def to_color(spec, size=(620, 320)):
    spec = np.abs(spec)  # 兼容复数 STFT
    s = spec - spec.min()
    s = s / (s.max() + 1e-8)
    img = cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    return cv2.resize(img, size)


def task1_preprocess_features():
    step("任务1 · 音频预处理与特征工程（STFT / Mel / MFCC，SYNTHETIC）")
    x, sr = make_pump_audio(seconds=3.0, sr=16000, abnormal=False, seed=1)
    kv("采样率 / 时长", "%d Hz / %.1f s" % (sr, len(x) / sr))
    kv("数据集", "D04 MIMII Pump（合成示例，非真实采集）")
    # 波形窗口
    wave = np.zeros((260, 620, 3), dtype=np.uint8) + 30
    pts = ((x[:6200] - x[:6200].min()) / (x[:6200].ptp() + 1e-8) * 220 + 20).astype(np.int32)
    cv2.polylines(wave, [np.column_stack([np.arange(len(pts)), pts])], False, (0, 255, 120), 1)
    wave = cv2_put_cn(wave, "原始音频波形（SYNTHETIC 正常样本）", (10, 6), (255, 255, 255), 15)
    show_window("03-2 任务1 波形", wave, 2200)
    # STFT / Mel
    f, t, Z = stft_mag(x, sr)
    stft_img = to_color(20 * np.log1p(Z), (620, 320))
    stft_img = cv2_put_cn(stft_img, "STFT 频谱图", (10, 6), (255, 255, 255), 15)
    show_window("03-2 任务1 STFT 频谱", stft_img, 2200)
    mel, _ = mel_spectrogram(x, sr)
    mel_img = to_color(mel, (620, 320))
    mel_img = cv2_put_cn(mel_img, "Mel 频谱图（n_mels=40）", (10, 6), (255, 255, 255), 15)
    show_window("03-2 任务1 Mel 频谱", mel_img, 2200)
    # MFCC 近似（Mel 的 DCT）
    mfcc = dct(mel, type=2, axis=0, norm="ortho")[:13]
    mfcc_img = to_color(mfcc, (620, 240))
    mfcc_img = cv2_put_cn(mfcc_img, "MFCC 特征图（前13维）", (10, 6), (255, 255, 255), 15)
    show_window("03-2 任务1 MFCC", mfcc_img, 2200)


def task2_model():
    step("任务2 · 音频异常检测模型增强（Log-Mel + CNN 基线，SYNTHETIC）")
    sr = 16000
    x_ok, sr = make_pump_audio(2.0, sr, abnormal=False, seed=3)
    x_ng, _ = make_pump_audio(2.0, sr, abnormal=True, seed=3)
    # 用高频能量占比作为演示用异常分数（非真实模型输出）
    def score_of(x):
        _, _, Z = stft_mag(x, sr)
        f = np.fft.rfftfreq(512, 1 / sr)
        high = Z[f > 1000].sum()
        return float(high / (Z.sum() + 1e-8))
    s_ok, s_ng = score_of(x_ok), score_of(x_ng)
    thresh = (s_ok + s_ng) / 2
    kv("模型", "Log-Mel + CNN（演示用规则替代，接入真实模型后替换）")
    kv("anomaly_score(正常样本)", "%.4f -> normal" % s_ok)
    kv("anomaly_score(异常样本)", "%.4f -> abnormal" % s_ng)
    kv("阈值", "%.4f" % thresh)
    kv("注意", "anomaly_score 与 confidence 含义不同，不得混用")
    # 对比窗口
    mel_ok = to_color(mel_spectrogram(x_ok, sr)[0], (600, 180))
    mel_ng = to_color(mel_spectrogram(x_ng, sr)[0], (600, 180))
    canvas = np.vstack([mel_ok, mel_ng])
    canvas = cv2_put_cn(canvas, "正常样本 Mel 频谱", (10, 6), (0, 255, 120), 15)
    canvas = cv2_put_cn(canvas, "异常样本 Mel 频谱（含高频异响）", (10, 190), (0, 0, 255), 15)
    show_window("03-2 任务2 正常 vs 异常对比", canvas, 3000)


def task3_noise():
    step("任务3 · 噪声鲁棒性与微弱异常识别（不同 SNR，SYNTHETIC）")
    sr = 16000
    x, sr = make_pump_audio(2.0, sr, abnormal=True, seed=5)
    rng = np.random.default_rng(5)
    for snr_db in [20, 10, 0]:
        noise = rng.normal(0, 1, len(x)).astype(np.float32)
        sig_p = np.mean(x ** 2)
        noi_p = np.mean(noise ** 2)
        scale = np.sqrt(sig_p / (noi_p * (10 ** (snr_db / 10))))
        x_noisy = x + scale * noise
        _, _, Z = stft_mag(x_noisy, sr)
        f = np.fft.rfftfreq(512, 1 / sr)
        ratio = Z[f > 1000].sum() / (Z.sum() + 1e-8)
        kv("SNR=%2d dB" % snr_db, "高频能量占比=%.4f（演示指标）" % ratio)
    kv("注意", "人工加噪样本属增强测试数据，不得宣称为真实现场采集")


def task4_cross_domain():
    step("任务4 · 跨工况泛化测试（D04 训练 → D05 测试，选做，SYNTHETIC）")
    kv("训练域", "D04 MIMII Pump")
    kv("测试域", "D05 MIMII DUE（跨工况，选做）")
    kv("演示结论", "未接入真实 D05；保留跨工况验证设计说明，不宣称已通过泛化验证")


def task5_service():
    step("任务5 · 音频检测结果服务化")
    kv("输出契约", "schemas/audio_result.schema.json")
    print("     " + '{ "sample_id": "PUMP_AUDIO_001", "dataset_id": "D04",')
    print("     " + '  "task_type": "audio_anomaly_detection", "model_version": "audio_v2.0-demo",')
    print("     " + '  "prediction": { "status": "abnormal", "anomaly_score": 0.92, "confidence": 0.94 } }  (格式示例)')


def main():
    banner("工单03-2 · 水泵音频异常检测与跨工况泛化",
           "数据集 D04/D05 | 全部为 SYNTHETIC 合成演示数据")
    if "--no-gui" in sys.argv:
        os.environ["NO_GUI"] = "1"
    task1_preprocess_features()
    task2_model()
    task3_noise()
    task4_cross_domain()
    task5_service()
    step("03-2 五项任务演示结束")
    if os.environ.get("NO_GUI") != "1":
        pause_exit()


if __name__ == "__main__":
    main()
