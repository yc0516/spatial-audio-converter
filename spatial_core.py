"""ステレオ音源 -> 擬似空間オーディオ変換のコア処理（numpy のみ使用）

  st : ステレオ（そのまま）
  hp : ヘッドホン用  L/R を前方左右の仮想音源にしてバイノーラル化
  sp : スピーカー用  hp にクロストーク補正（CTC）を加える

CLI:  python spatial_core.py 入力.wav 出力.wav --mode sp --virtual 30 --speaker 15
自己テスト: python spatial_core.py --selftest
"""
import argparse
import wave
import numpy as np

A, CS = 0.0875, 343.0   # 頭部半径[m], 音速[m/s]
N, D = 2048, 256        # IR 長, 因果性確保のための遅延[samples]


def ear(az, s, f):
    """球形頭部モデル（Woodworth ITD + Brown-Duda 頭部陰影）。
    az: 音源方位[deg](右が正), s: 耳(-1=左,+1=右), f: 周波数配列[Hz]"""
    r = np.radians(az)
    lat = np.arcsin(np.sin(r))
    beta = np.degrees(np.arccos(np.clip(s * np.sin(r), -1, 1)))
    tau = -(A / CS) * abs(np.sin(lat)) if s * lat >= 0 else (A / CS) * abs(lat)
    al = 1.05 + 0.95 * np.cos(min(beta, 150) / 150 * np.pi)
    x = 2 * np.pi * f / (2 * CS / A)
    h = ((1 + al * x * x) + 1j * (al * x - x)) / (1 + x * x)
    return h * np.exp(-2j * np.pi * f * tau)


def make_irs(sr, virtual=30, speaker=15, strength=4, ctc=False):
    """(同側IR, 反対側IR) を返す。左入力->左出力=ii, 左入力->右出力=ic"""
    f = np.maximum(np.arange(N // 2 + 1) * sr / N, 1.0)
    bi, bc = ear(-virtual, -1, f), ear(-virtual, 1, f)
    ws, wd = bi + bc, bi - bc                       # 和・差モードに分解
    if ctc:
        hi, hc = ear(-speaker, -1, f), ear(-speaker, 1, f)
        be = 0.5 * 0.5 ** strength * (1 + (f / 5000) ** 4) * (1 + (150 / f) ** 2)
        rg = lambda b, h: b * np.conj(h) / (abs(h) ** 2 + be)   # 正則化逆行列
        ws, wd = rg(ws, hi + hc), rg(wd, hi - hc)
    pk = min(2.0, max(1e-3, abs(ws).max(), abs(wd).max()))  # 補正で持ち上がる分は最終段のピーク正規化で吸収
    ph = np.exp(-2j * np.pi * np.arange(N // 2 + 1) * D / N)
    wi, wc = (ws + wd) / (2 * pk) * ph, (ws - wd) / (2 * pk) * ph
    win = np.ones(N)
    win[N // 2:] = 0.5 * (1 + np.cos(np.pi * np.arange(N // 2) / (N // 2)))
    return np.fft.irfft(wi, N) * win, np.fft.irfft(wc, N) * win


def process(x, sr, mode="hp", virtual=30, speaker=15, strength=4):
    """x: (n,2) float。戻り値: (n+N-1,2) float（ピークが1を超えたら正規化）"""
    if mode == "st":
        return x.copy()
    ii, ic = make_irs(sr, virtual, speaker, strength, ctc=(mode == "sp"))
    n = len(x)
    nf = 1 << int(np.ceil(np.log2(n + N - 1)))
    fl, fr = np.fft.rfft(x[:, 0], nf), np.fft.rfft(x[:, 1], nf)
    fi, fc = np.fft.rfft(ii, nf), np.fft.rfft(ic, nf)
    out = np.stack([np.fft.irfft(fl * fi + fr * fc, nf),
                    np.fft.irfft(fl * fc + fr * fi, nf)], axis=1)[: n + N - 1]
    pk = np.abs(out).max()
    return out / pk * 0.98 if pk > 0.98 else out


def test_signal(sr, seconds=6):
    """左 -> 右 -> 中央 のピンクノイズバースト"""
    n = sr * seconds
    sp = np.fft.rfft(np.random.randn(n))
    sp /= np.sqrt(np.maximum(np.arange(len(sp)), 1))
    p = np.fft.irfft(sp, n)
    p = p / np.abs(p).max() * 0.5
    t = np.arange(n) / sr
    env = np.clip(np.minimum(t % 1, 1 - t % 1) * 40, 0, 1)
    x = np.zeros((n, 2))
    x[(t < 1), 0] = (p * env)[t < 1]
    x[(t >= 1) & (t < 2), 1] = (p * env)[(t >= 1) & (t < 2)]
    m = (t >= 2) & (t < 3.5)
    e2 = np.clip(np.minimum(t - 2, 3.5 - t) * 40, 0, 1)
    x[m, 0] = x[m, 1] = (p * e2)[m]
    return x


def read_audio(path):
    """WAV(16/24/32bit整数, 32bit float) を (n,2) float と sr で返す。
    soundfile があれば flac/ogg/mp3 なども読める"""
    try:
        import soundfile as sf
        x, sr = sf.read(path, always_2d=True)
    except ImportError:
        with wave.open(path, "rb") as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 2:
            x = np.frombuffer(raw, "<i2") / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
            v = b[:, 0].astype(np.int32) | b[:, 1].astype(np.int32) << 8 | b[:, 2].astype(np.int32) << 16
            x = np.where(v >= 1 << 23, v - (1 << 24), v) / 8388608.0
        elif sw == 4:
            x = np.frombuffer(raw, "<i4") / 2147483648.0
        else:
            raise ValueError("未対応のWAV形式です（soundfile を入れると多くの形式に対応）")
        x = x.reshape(-1, ch)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return np.ascontiguousarray(x[:, :2], dtype=np.float64), int(sr)


def write_wav(path, x, sr):
    """16bit PCM で保存"""
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def selftest():
    sr = 48000
    f = np.arange(N // 2 + 1) * sr / N
    ph = np.exp(-2j * np.pi * np.arange(N // 2 + 1) * D / N)
    band = (f > 300) & (f < 3000)
    # 1) ヘッドホン: IR が仮想音源のバイノーラル応答と一致するか
    ii, ic = make_irs(sr, 30, 15, 4, ctc=False)
    wi, wc = np.fft.rfft(ii) / ph, np.fft.rfft(ic) / ph
    r = abs(wc[band] / wi[band]) / abs(ear(-30, 1, f[band]) / ear(-30, -1, f[band]))
    print("HP  反対耳/同側耳の比 (理想=1):", round(float(r.mean()), 3))
    # 2) スピーカー: スピーカー->耳の伝達を通した後に目標と一致するか（クロストーク除去）
    for strength in (4, 8):
        ii, ic = make_irs(sr, 30, 15, strength, ctc=True)
        wi, wc = np.fft.rfft(ii) / ph, np.fft.rfft(ic) / ph
        hi, hc = ear(-15, -1, f), ear(-15, 1, f)
        le = hi * wi + hc * wc          # 左入力のみ: 左耳
        re = hc * wi + hi * wc          # 左入力のみ: 右耳
        target = ear(-30, 1, f) / ear(-30, -1, f)
        err = abs(re[band] / le[band] - target[band]) / abs(target[band])
        print(f"SP  強さ={strength}: 耳での左右比の相対誤差 平均 {err.mean():.3f}")
    # 3) 実信号で動作確認
    x = test_signal(sr)
    for m in ("st", "hp", "sp"):
        y = process(x, sr, m)
        assert np.isfinite(y).all() and np.abs(y).max() <= 1.0
        print(f"{m}: 出力 {y.shape}, ピーク {np.abs(y).max():.3f}")
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?"); ap.add_argument("dst", nargs="?")
    ap.add_argument("--mode", choices=["st", "hp", "sp"], default="hp")
    ap.add_argument("--virtual", type=float, default=30, help="仮想音源の角度(片側,deg)")
    ap.add_argument("--speaker", type=float, default=15, help="スピーカーの開き(片側,deg)")
    ap.add_argument("--strength", type=float, default=4, help="CTC補正の強さ 1-10")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not (a.src and a.dst):
        selftest()
    else:
        x, sr = read_audio(a.src)
        write_wav(a.dst, process(x, sr, a.mode, a.virtual, a.speaker, a.strength), sr)
        print("saved:", a.dst)
