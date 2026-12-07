"""擬似空間オーディオ変換 デスクトップアプリ（Windows / macOS）
起動:  python app.py        必要: pip install numpy sounddevice  (任意: soundfile)
"""
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import sounddevice as sd

import spatial_core as sc

MODES = [("st", "① ステレオ（そのまま）"),
         ("hp", "② ヘッドホン用 擬似空間"),
         ("sp", "③ スピーカー用 擬似空間（クロストーク補正）")]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("擬似空間オーディオ変換")
        self.geometry("460x470")
        self.x = self.sr = self.out = None
        self.mode = tk.StringVar(value="hp")
        self.v = tk.DoubleVar(value=30)
        self.sp = tk.DoubleVar(value=15)
        self.st = tk.DoubleVar(value=4)
        self.vol = tk.DoubleVar(value=40)
        p = ttk.Frame(self, padding=12)
        p.pack(fill="both", expand=True)

        row = ttk.Frame(p); row.pack(fill="x")
        ttk.Button(row, text="音源を開く", command=self.open_file).pack(side="left")
        ttk.Button(row, text="テスト音", command=self.use_test).pack(side="left", padx=6)
        self.name = ttk.Label(p, text="未選択"); self.name.pack(anchor="w", pady=4)

        box = ttk.LabelFrame(p, text="モード", padding=8); box.pack(fill="x", pady=6)
        for k, t in MODES:
            ttk.Radiobutton(box, text=t, value=k, variable=self.mode).pack(anchor="w")

        self.slider(p, "仮想音源の角度（片側）[°]", self.v, 10, 120)
        self.slider(p, "スピーカーの開き（片側）[°]  ※③のみ", self.sp, 5, 45)
        self.slider(p, "クロストーク補正の強さ  ※③のみ", self.st, 1, 10)
        self.slider(p, "音量 [%]", self.vol, 0, 100)

        row = ttk.Frame(p); row.pack(fill="x", pady=10)
        ttk.Button(row, text="▶ 変換して再生", command=self.play).pack(side="left")
        ttk.Button(row, text="■ 停止", command=sd.stop).pack(side="left", padx=6)
        ttk.Button(row, text="WAV保存", command=self.save).pack(side="left")
        self.status = ttk.Label(p, text="", foreground="gray"); self.status.pack(anchor="w")

    def slider(self, p, text, var, lo, hi):
        f = ttk.Frame(p); f.pack(fill="x", pady=2)
        ttk.Label(f, text=text).pack(anchor="w")
        s = tk.Scale(f, from_=lo, to=hi, orient="horizontal", variable=var, resolution=1)
        s.pack(fill="x")

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("音声", "*.wav *.flac *.ogg *.mp3"), ("すべて", "*.*")])
        if not path:
            return
        try:
            self.x, self.sr = sc.read_audio(path)
            self.name.config(text=path.split("/")[-1].split("\\")[-1])
        except Exception as e:
            messagebox.showerror("読み込みエラー", str(e))

    def use_test(self):
        self.sr = 48000
        self.x = sc.test_signal(self.sr)
        self.name.config(text="テスト音（左→右→中央）")

    def render(self, done):
        if self.x is None:
            messagebox.showinfo("音源なし", "先に音源またはテスト音を選んでください")
            return
        args = (self.x, self.sr, self.mode.get(), self.v.get(), self.sp.get(), self.st.get())
        self.status.config(text="変換中…")

        def job():
            out = sc.process(*args)
            self.after(0, lambda: (self.status.config(text="完了"), done(out)))
        threading.Thread(target=job, daemon=True).start()

    def play(self):
        def go(out):
            self.out = out
            sd.stop()
            sd.play((out * self.vol.get() / 100).astype("float32"), self.sr)
        self.render(go)

    def save(self):
        def go(out):
            path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")])
            if path:
                sc.write_wav(path, out, self.sr)
        self.render(go)


if __name__ == "__main__":
    App().mainloop()
