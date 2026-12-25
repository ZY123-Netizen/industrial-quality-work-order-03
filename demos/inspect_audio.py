# -*- coding: utf-8 -*-
"""读取真实音频 -> 波形 / STFT / Mel / MFCC + 演示异常分数

用法：
    D:\anaconda3\python.exe inspect_audio.py <音频路径>
或把音频直接拖到 "拖音频检测.bat" 上。

支持 wav（原生）；mp3/flac/m4a 若本机有 ffmpeg 会自动转 wav 后读取。
重要说明：读取的是你提供的真实音频，做的是真实信号处理；
异常分数为高频能量占比等【规则演示】，不是已训练 CNN/AST 模型输出。
"""
import sys
import os
import subprocess
import tempfile
import numpy as np
import cv2
from scipy import signal
from scipy.fftpack import dct
from scipy.io import wavfile
from common import banner, step, kv, cv2_put_cn, show_window, pause_exit
from demo_03_2_audio import mel_spectrogram, to_color


def load_audio(path):
    """读取音频，返回 (mono float32, sr)。非 wav 尝试用 ffmpeg 转码。"""
    ext = os.path.splitext(path)[1].lower()
    tmp = None
    if ext != ".wav":
        # 找 ffmpeg
        ff = None
        for cand in ["ffmpeg", r"D:\anaconda3\Library\bin\ffmpeg.exe"]:
            try:
                r = subprocess.run([cand, "-version"], capture_output=True, timeout=3)
                if r.returncode == 0:
                    ff = cand
                    break
            except Exception:
                pass
        if ff is None:
            return None, None, "未找到 ffmpeg，暂只能直接读 .wav（可先用工具转成 wav）"
        tmp = os.path.join(tempfile.gettempdir(), "demo_inspect.wav")
        r = subprocess.run([ff, "-y", "-i", path, "-ac", "1", "-ar", "16000", tmp],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return None, None, "ffmpeg 转码失败：%s" % r.stderr[-300:]
        path = tmp
    sr, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    x = data.astype(np.float32)
    if np.issubdtype(data.dtype, np.integer):
        x = x / (np.iinfo(data.dtype).max + 1e-8)
    return x, sr, tmp


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    banner("03-2 真实音频检测（信号处理演示，非训练模型）",
           "支持拖入音频：wav（原生）/ mp3,flac,m4a（需 ffmpeg）")
    if not path or not os.path.isfile(path):
        print("  用法：把音频拖到本窗口，或运行：")
        print("      D:\\anaconda3\\python.exe inspect_audio.py <音频路径>")
        pause_exit()
        return

    x, sr, tmp = load_audio(path)
    if x is None:
        print("  读取失败：" + str(tmp))
        pause_exit()
        return

    kv("文件", os.path.basename(path))
    kv("采样率 / 时长", "%d Hz / %.2f s" % (sr, len(x) / sr))
    kv("文件大小", "%.1f KB" % (os.path.getsize(path) / 1024))
    # 取前 6 秒做展示
    x_show = x[: int(sr * 6)]
    if os.environ.get("NO_GUI") != "1":
        # 波形
        wave = np.zeros((240, 720, 3), dtype=np.uint8) + 25
        seg = x_show[:720]
        pts = ((seg - seg.min()) / (seg.ptp() + 1e-8) * 200 + 20).astype(np.int32)
        cv2.polylines(wave, [np.column_stack([np.arange(len(pts)), pts])], False, (0, 255, 120), 1)
        wave = cv2_put_cn(wave, "真实音频波形", (10, 6), (255, 255, 255), 15)
        show_window("读真实音频 · 波形", wave, 0, destroy=False)
        # STFT / Mel / MFCC
        f, t, Z = signal.stft(x_show, fs=sr, nperseg=512)
        stft_img = cv2_put_cn(to_color(20 * np.log1p(Z), (720, 300)), "STFT 频谱图", (10, 6), (255, 255, 255), 15)
        show_window("读真实音频 · STFT", stft_img, 0, destroy=False)
        mel, _ = mel_spectrogram(x_show, sr)
        mel_img = cv2_put_cn(to_color(mel, (720, 300)), "Mel 频谱图", (10, 6), (255, 255, 255), 15)
        show_window("读真实音频 · Mel", mel_img, 0, destroy=False)
        mfcc = dct(mel, type=2, axis=0, norm="ortho")[:13]
        mfcc_img = cv2_put_cn(to_color(mfcc, (720, 220)), "MFCC 特征（前13维）", (10, 6), (255, 255, 255), 15)
        show_window("读真实音频 · MFCC", mfcc_img, 0, destroy=False)

    # 演示用异常分数：高频能量占比（规则，非模型）
    f = np.fft.rfftfreq(512, 1 / sr)
    Zm = np.abs(Z)
    high = float(Zm[f > 1000].sum() / (Zm.sum() + 1e-8))
    kv("高频能量占比(演示分数)", "%.4f" % high)
    kv("说明", "规则演示分数，非 anomaly_score/confidence；不得作为真实判定")
    step("分析完成。", delay=0)
    if tmp and os.path.exists(tmp):
        os.remove(tmp)
    if os.environ.get("NO_GUI") != "1":
        print("  窗口已打开，按任意键关闭...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        pause_exit("按 Enter 退出：")


if __name__ == "__main__":
    main()
