#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import threading
import tempfile
import subprocess
import json
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# ====== 基礎環境設定（放最前面）=========================================
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))

# 讓 HuggingFace 快取使用程式旁資料夾，並關閉連結（避免 WinError 1314）
os.environ.setdefault("HF_HOME", os.path.join(BASE_DIR, "hf-cache"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.environ["HF_HOME"])
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_HARD_LINKS", "1")

# 讓 ffmpeg/ffprobe 容易被找到：同夾或 ./bin/
for cand in [os.path.join(BASE_DIR, "ffmpeg.exe"),
             os.path.join(BASE_DIR, "bin", "ffmpeg.exe")]:
    if os.path.exists(cand):
        os.environ["PATH"] = os.path.dirname(cand) + os.pathsep + os.environ.get("PATH", "")
        break

# ====== 依賴套件 ========================================================
from faster_whisper import WhisperModel           # pip install faster-whisper
from huggingface_hub import snapshot_download     # pip install huggingface_hub


# ====== 小工具函式 ======================================================
def have_cmd(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def get_duration_seconds(path: str) -> float:
    """優先用 ffprobe 取得秒數，失敗則回傳 0（仍可轉錄，只是沒百分比）"""
    if not have_cmd("ffprobe"):
        return 0.0
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_entries", "format=duration", path],
            text=True
        )
        return float(json.loads(out)["format"]["duration"])
    except Exception:
        return 0.0

def strip_silence(in_path: str) -> str:
    """用 ffmpeg 移除長段靜音，回傳暫存輸出檔路徑；若 ffmpeg 不可用就回傳原檔"""
    if not have_cmd("ffmpeg"):
        return in_path
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp.close()
    # -40dB、靜音 >= 1s 視為移除
    cmd = [
        "ffmpeg", "-y", "-i", in_path,
        "-af", "silenceremove=stop_periods=-1:stop_duration=1:stop_threshold=-40dB",
        tmp.name
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return tmp.name
    except Exception:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass
        return in_path


# ====== GUI 主體 ========================================================
class MP3ToTextGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("MP3轉文字工具（離線 faster-whisper）")
        self.root.geometry("760x560")
        self.root.resizable(True, True)

        self.selected_file = None
        self.output_file = None
        self.temp_audio_to_cleanup = None

        # 語言選擇變數
        self.lang_var = tk.StringVar(value="zh")

        self._build_ui()

    # ---------------- UI ----------------
    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(6, weight=1)

        # 1) 檔案
        lf1 = ttk.LabelFrame(main, text="1. 選擇MP3檔案", padding=10)
        lf1.grid(row=0, column=0, columnspan=3, sticky="we", pady=(0, 10))
        lf1.columnconfigure(1, weight=1)
        ttk.Label(lf1, text="選擇的檔案：").grid(row=0, column=0, sticky="w")
        self.file_var = tk.StringVar(value="尚未選擇檔案")
        ttk.Label(lf1, textvariable=self.file_var, foreground="gray").grid(row=0, column=1, sticky="we", padx=(8, 0))
        self.btn_browse = ttk.Button(lf1, text="瀏覽", command=self.on_browse)
        self.btn_browse.grid(row=0, column=2, padx=(8, 0))

        # 2) 模型管理
        lf2 = ttk.LabelFrame(main, text="2. 模型管理", padding=10)
        lf2.grid(row=1, column=0, columnspan=3, sticky="we", pady=(0, 10))
        lf2.columnconfigure(1, weight=1)
        ttk.Label(lf2, text="選擇模型：").grid(row=0, column=0, sticky="w")

        self.model_var = tk.StringVar(value="distil-large-v3")  # 推薦：準確度/速度平衡
        self.model_combo = ttk.Combobox(
            lf2, textvariable=self.model_var, state="readonly",
            values=["base", "small", "medium", "distil-large-v3", "large-v3"]
        )
        self.model_combo.grid(row=0, column=1, sticky="we", padx=(8, 0))

        self.btn_check = ttk.Button(lf2, text="檢查模型", command=self.on_check_model)
        self.btn_check.grid(row=0, column=2, padx=(8, 0))
        self.btn_download = ttk.Button(lf2, text="下載模型", command=self.on_download_model)
        self.btn_download.grid(row=0, column=3, padx=(8, 0))
        self.model_status = tk.StringVar(value="尚未檢查")
        ttk.Label(lf2, textvariable=self.model_status, foreground="blue").grid(row=1, column=0, columnspan=4, sticky="w", pady=(6,0))

        # 3) 推論參數
        lf3 = ttk.LabelFrame(main, text="3. 轉錄設定", padding=10)
        lf3.grid(row=2, column=0, columnspan=3, sticky="we", pady=(0, 10))
        lf3.columnconfigure(3, weight=1)

        self.mode_var = tk.StringVar(value="fast")
        ttk.Radiobutton(lf3, text="⚡ 極速模式", value="fast", variable=self.mode_var).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(lf3, text="🎯 高準確模式", value="accurate", variable=self.mode_var).grid(row=0, column=1, sticky="w", padx=(12,0))

        self.vad_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf3, text="啟用 VAD 靜音過濾", variable=self.vad_var).grid(row=0, column=2, sticky="w", padx=(16,0))

        self.ctx_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf3, text="啟用上下文關聯", variable=self.ctx_var).grid(row=0, column=3, sticky="w", padx=(16,0))

        ttk.Label(lf3, text="Beam Size:").grid(row=1, column=0, sticky="w", pady=(8,0))
        self.beam_var = tk.IntVar(value=1)
        self.beam_spin = ttk.Spinbox(lf3, from_=1, to=10, textvariable=self.beam_var, width=5)
        self.beam_spin.grid(row=1, column=1, sticky="w", pady=(8,0))

        self.temp_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf3, text="啟用溫度回退", variable=self.temp_var).grid(row=1, column=2, sticky="w", pady=(8,0))

        self.strip_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf3, text="轉錄前先去靜音（ffmpeg）", variable=self.strip_var).grid(row=1, column=3, sticky="w", pady=(8,0))

        ttk.Label(lf3, text="初始提示：").grid(row=2, column=0, sticky="w", pady=(8,0))
        self.prompt_var = tk.StringVar(value="以下為中文逐字稿，請盡量加入標點符號與段落。")
        ttk.Entry(lf3, textvariable=self.prompt_var).grid(row=2, column=1, columnspan=3, sticky="we", padx=(8,0), pady=(8,0))

        ttk.Label(lf3, text="轉錄語言：").grid(row=3, column=0, sticky="w", pady=(8,0))
        lang_combo = ttk.Combobox(lf3, textvariable=self.lang_var, state="readonly",
                                  values=["auto", "zh", "en", "ja", "ko"])
        lang_combo.grid(row=3, column=1, sticky="w", padx=(8,0), pady=(8,0))


        # 4) 開始
        lf4 = ttk.LabelFrame(main, text="4. 開始轉錄", padding=10)
        lf4.grid(row=3, column=0, columnspan=3, sticky="we", pady=(0, 10))
        self.btn_start = ttk.Button(lf4, text="開始轉錄", command=self.on_start, state="disabled")
        self.btn_start.pack(side="left")
        self.progress_var = tk.StringVar(value="模型載入/參數就緒後開始轉錄…")
        ttk.Label(lf4, textvariable=self.progress_var).pack(side="left", padx=(16,0))
        self.progress_bar = ttk.Progressbar(lf4, mode="determinate", maximum=100)
        self.progress_bar.pack(side="right", fill="x", expand=True, padx=(16,0))

        # 5) 結果
        lf5 = ttk.LabelFrame(main, text="5. 轉錄結果", padding=10)
        lf5.grid(row=6, column=0, columnspan=3, sticky="nsew")
        lf5.rowconfigure(0, weight=1); lf5.columnconfigure(0, weight=1)
        self.text = tk.Text(lf5, wrap="word", height=16)
        self.text.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(lf5, orient="vertical", command=self.text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=sb.set)

        btn_save = ttk.Button(main, text="保存為TXT檔案", command=self.on_save, state="disabled")
        btn_save.grid(row=7, column=2, sticky="e", pady=(10,0))
        self.btn_save = btn_save

        # 大小調整
        main.rowconfigure(6, weight=1)

    # ---------------- 事件 ----------------
    def on_browse(self):
        path = filedialog.askopenfilename(
            title="選擇MP3檔案",
            filetypes=[("音訊檔", "*.mp3;*.wav;*.m4a;*.aac;*.flac;*.ogg"), ("所有檔案", "*.*")]
        )
        if not path:
            return
        self.selected_file = path
        self.file_var.set(os.path.basename(path))
        self.btn_start.configure(state="normal")
        self.text.delete("1.0", tk.END)
        self.btn_save.configure(state="disabled")
        self.progress_var.set("就緒，按下「開始轉錄」。")

    def on_check_model(self):
        name = self.model_var.get()
        cache_dir = os.environ["HF_HOME"]
        snap_glob = os.path.join(cache_dir, f"models--Systran--faster-whisper-{name}", "snapshots")
        exists = os.path.isdir(snap_glob) and any(os.scandir(snap_glob))
        self.model_status.set(("✅ 已安裝：" + snap_glob) if exists else f"❌ 未安裝：{snap_glob}")

    def on_download_model(self):
        name = self.model_var.get()
        self.model_status.set(f"⬇️ 正在下載 {name} …（首次會較久）")
        self.btn_download.configure(state="disabled")

        def worker():
            try:
                snapshot_download(
                    repo_id=f"Systran/faster-whisper-{name}",
                    local_dir=os.path.join(os.environ["HF_HOME"], f"models--Systran--faster-whisper-{name}"),
                    local_dir_use_symlinks=False
                )
                self.model_status.set(f"✅ {name} 下載完成")
            except Exception as e:
                self.model_status.set(f"下載失敗：{e}")
            finally:
                self.btn_download.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()

    def on_start(self):
        if not self.selected_file:
            messagebox.showerror("錯誤", "請先選擇音訊檔案")
            return

        # 清空結果
        self.text.delete("1.0", tk.END)
        self.btn_start.configure(state="disabled"); self.btn_browse.configure(state="disabled")
        self.progress_bar["value"] = 0
        self.progress_var.set("模型載入中…")

        # 是否先去靜音
        self.temp_audio_to_cleanup = None
        src = self.selected_file
        if self.strip_var.get():
            self.progress_var.set("正在去靜音（ffmpeg）…")
            cleaned = strip_silence(self.selected_file)
            if cleaned != self.selected_file:
                self.temp_audio_to_cleanup = cleaned
                src = cleaned

        # 開執行緒轉錄
        threading.Thread(target=self._run_transcribe, args=(src,), daemon=True).start()

    def _run_transcribe(self, audio_path: str):
        try:
            # 1. 取得模型名稱
            name = self.model_var.get()

            # 2. 嘗試用 CUDA（如失敗自動回 CPU+int8）
            device, compute_type = "cuda", "float16"
            try:
                _ = WhisperModel(name, device=device, compute_type=compute_type)
            except Exception:
                device, compute_type = "cpu", "int8"

            # 3. 正式建模（避免前面的試建占資源）
            model = WhisperModel(
                name, device=device, compute_type=compute_type,
                cpu_threads=max(1, os.cpu_count() or 4), num_workers=1
            )

            # 4. 準備轉錄參數
            #    加入抑制重複/幻聽的關鍵閾值
            transcribe_options = {
                "task": "transcribe",
                "word_timestamps": False,
                "no_speech_threshold": 0.5,
                "log_prob_threshold": -0.5,
                "compression_ratio_threshold": 2.4,
                "suppress_blank": True,
            }

            # 語言
            lang_code = self.lang_var.get()
            transcribe_options["language"] = None if lang_code == "auto" else lang_code

            # 模式決策
            mode = self.mode_var.get()
            if mode == "fast":
                # 極速模式（止血設定）：強制使用最穩定的參數，忽略部分UI設定
                transcribe_options.update({
                    "beam_size": 1,
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                    "vad_filter": False,
                    "initial_prompt": None,
                    "chunk_length": 15,
                })
            else: # 高準確模式
                transcribe_options.update({
                    "beam_size": max(3, self.beam_var.get()),
                    "temperature": [0.0, 0.2] if self.temp_var.get() else 0.0,
                    "condition_on_previous_text": self.ctx_var.get(),
                    "vad_filter": self.vad_var.get(),
                    "initial_prompt": (self.prompt_var.get() or "").strip() or None,
                    "chunk_length": None,
                })

            # 5. 計算總長度（用於百分比）
            total = get_duration_seconds(audio_path)
            if total <= 0:
                total = 1.0  # 避免除以 0

            # 6. 開始轉錄
            self._set_status(f"轉錄中… 0%  |  模型={name}, 裝置={device}/{compute_type}")

            parts = []
            done_sec = 0.0

            segments, info = model.transcribe(audio_path, **transcribe_options)

            for seg in segments:
                if seg.text and seg.text.strip():
                    parts.append(seg.text.strip())
                done_sec = seg.end or done_sec
                pct = max(0, min(100, int(done_sec / total * 100)))
                self._update_progress(pct)

            text = "\n".join(parts).strip()
            if text:
                self._done(text, True)
            else:
                self._done("未取得有效文字（可能為靜音或音質太差）。", False)

        except Exception as e:
            import traceback
            print(traceback.format_exc())
            self._done(f"處理失敗：{e}", False)
        finally:
            # 收掉暫存去靜音檔
            if self.temp_audio_to_cleanup and os.path.exists(self.temp_audio_to_cleanup):
                try:
                    os.unlink(self.temp_audio_to_cleanup)
                except Exception:
                    pass
            self.temp_audio_to_cleanup = None

    def _set_status(self, msg: str):
        self.root.after(0, lambda: self.progress_var.set(msg))

    def _update_progress(self, pct: int):
        def _upd():
            self.progress_bar["value"] = pct
            self.progress_var.set(f"轉錄中… {pct}%")
        self.root.after(0, _upd)

    def _done(self, result: str, success: bool):
        def _finish():
            self.progress_bar["value"] = 100 if success else 0
            self.btn_start.configure(state="normal"); self.btn_browse.configure(state="normal")
            if success:
                self.text.delete("1.0", tk.END)
                self.text.insert(tk.END, result)
                self.progress_var.set("轉換完成！")
                self.btn_save.configure(state="normal")
            else:
                self.progress_var.set("轉換失敗")
                messagebox.showerror("轉換失敗", result)
        self.root.after(0, _finish)

    def on_save(self):
        content = self.text.get("1.0", tk.END).strip()
        if not content:
            messagebox.showwarning("警告", "沒有文字內容可以保存")
            return
        if self.selected_file:
            base = os.path.splitext(os.path.basename(self.selected_file))[0]
            default = f"{base}_轉錄.txt"
        else:
            default = "轉錄文字.txt"
        path = filedialog.asksaveasfilename(
            title="保存文字檔案", defaultextension=".txt", initialfile=default,
            filetypes=[("文字檔案", "*.txt"), ("所有檔案", "*.*")]
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            self.output_file = path
            messagebox.showinfo("成功", f"文字已保存至：\n{path}")
        except Exception as e:
            messagebox.showerror("錯誤", f"保存檔案失敗：{e}")


# ====== 入口點 ==========================================================
def main():
    root = tk.Tk()
    app = MP3ToTextGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()