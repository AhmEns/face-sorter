#!/usr/bin/env python3
"""
Face Sorter -- desktop GUI.

A small, modern front-end over sorter.py built with customtkinter. Lets you
pick a source folder, a reference photo, an output folder, tune the match
threshold with a slider, and run the scan with a live progress bar and log --
all fully offline.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from sorter import DEFAULT_EXTENSIONS, FaceSorterError, setup_logging, sort_photos

ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")


class FaceSorterApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        self.title("Face Sorter -- Offline Photo Matcher")
        self.geometry("640x620")
        self.minsize(560, 560)

        self.source_var = tk.StringVar()
        self.target_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(Path.cwd() / "matched_photos"))
        self.threshold_var = tk.DoubleVar(value=0.40)
        self.model_var = tk.StringVar(value="Facenet512")
        self.detector_var = tk.StringVar(value="opencv")
        self.move_var = tk.BooleanVar(value=False)

        self._worker_thread: threading.Thread | None = None
        self._events: "queue.Queue[tuple]" = queue.Queue()

        self._build_layout()
        self.after(100, self._poll_events)

    # ------------------------------------------------------------------ UI

    def _build_layout(self) -> None:
        pad = {"padx": 16, "pady": 8}

        header = ctk.CTkLabel(
            self, text="Face Sorter", font=ctk.CTkFont(size=22, weight="bold")
        )
        header.pack(anchor="w", **pad)

        subtitle = ctk.CTkLabel(
            self,
            text="100% offline -- photos and faces never leave this computer.",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        )
        subtitle.pack(anchor="w", padx=16)

        self._build_path_row("Source folder", self.source_var, self._pick_source, **pad)
        self._build_path_row("Reference photo", self.target_var, self._pick_target, is_file=True, **pad)
        self._build_path_row("Output folder", self.output_var, self._pick_output, **pad)

        options_frame = ctk.CTkFrame(self, fg_color="transparent")
        options_frame.pack(fill="x", **pad)

        model_menu = ctk.CTkOptionMenu(
            options_frame, variable=self.model_var,
            values=["Facenet512", "Facenet", "VGG-Face", "ArcFace", "SFace"],
        )
        ctk.CTkLabel(options_frame, text="Model").grid(row=0, column=0, sticky="w")
        model_menu.grid(row=1, column=0, sticky="ew", padx=(0, 8))

        detector_menu = ctk.CTkOptionMenu(
            options_frame, variable=self.detector_var,
            values=["opencv", "retinaface", "mtcnn", "ssd", "yunet"],
        )
        ctk.CTkLabel(options_frame, text="Detector").grid(row=0, column=1, sticky="w")
        detector_menu.grid(row=1, column=1, sticky="ew", padx=(0, 8))

        move_switch = ctk.CTkSwitch(options_frame, text="Move instead of copy", variable=self.move_var)
        move_switch.grid(row=1, column=2, sticky="w", padx=(8, 0))

        options_frame.grid_columnconfigure((0, 1, 2), weight=1)

        threshold_frame = ctk.CTkFrame(self, fg_color="transparent")
        threshold_frame.pack(fill="x", **pad)

        self.threshold_label = ctk.CTkLabel(threshold_frame, text=self._threshold_text())
        self.threshold_label.pack(anchor="w")

        threshold_slider = ctk.CTkSlider(
            threshold_frame, from_=0.10, to=0.70, number_of_steps=60,
            variable=self.threshold_var, command=self._on_threshold_change,
        )
        threshold_slider.pack(fill="x", pady=(4, 0))

        self.run_button = ctk.CTkButton(self, text="Start Sorting", command=self._start_sort, height=40)
        self.run_button.pack(fill="x", padx=16, pady=(4, 8))

        self.progress_bar = ctk.CTkProgressBar(self)
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", padx=16, pady=(0, 8))

        self.status_label = ctk.CTkLabel(self, text="Ready.")
        self.status_label.pack(anchor="w", padx=16)

        self.log_box = ctk.CTkTextbox(self, height=220)
        self.log_box.pack(fill="both", expand=True, padx=16, pady=(8, 16))
        self.log_box.configure(state="disabled")

    def _build_path_row(self, label: str, var: tk.StringVar, command, is_file: bool = False, **pad) -> None:
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="x", **pad)
        ctk.CTkLabel(frame, text=label, width=130, anchor="w").pack(side="left")
        entry = ctk.CTkEntry(frame, textvariable=var)
        entry.pack(side="left", fill="x", expand=True, padx=8)
        ctk.CTkButton(frame, text="Browse", width=90, command=command).pack(side="left")

    def _threshold_text(self) -> str:
        return f"Match threshold: {self.threshold_var.get():.2f} (lower = stricter)"

    def _on_threshold_change(self, _value: float) -> None:
        self.threshold_label.configure(text=self._threshold_text())

    # -------------------------------------------------------------- pickers

    def _pick_source(self) -> None:
        path = filedialog.askdirectory(title="Select folder with photos to scan")
        if path:
            self.source_var.set(path)

    def _pick_target(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a reference photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if path:
            self.target_var.set(path)

    def _pick_output(self) -> None:
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.output_var.set(path)

    # ------------------------------------------------------------ run logic

    def _log(self, message: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", message + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _start_sort(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return

        source = self.source_var.get().strip()
        target = self.target_var.get().strip()
        output = self.output_var.get().strip()

        if not source or not target or not output:
            messagebox.showwarning("Missing input", "Please select a source folder, reference photo, and output folder.")
            return

        self.run_button.configure(state="disabled", text="Sorting...")
        self.progress_bar.set(0)
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")
        self.status_label.configure(text="Starting...")

        self._worker_thread = threading.Thread(
            target=self._run_worker,
            args=(source, target, output, self.threshold_var.get(), self.model_var.get(), self.detector_var.get(), self.move_var.get()),
            daemon=True,
        )
        self._worker_thread.start()

    def _run_worker(self, source, target, output, threshold, model, detector, move) -> None:
        def progress_callback(index: int, total: int, filename: str, status: str) -> None:
            self._events.put(("progress", index, total, filename, status))

        try:
            setup_logging(verbose=False)
            result = sort_photos(
                source=source,
                target_face=target,
                output=output,
                threshold=threshold,
                model_name=model,
                detector_backend=detector,
                extensions=DEFAULT_EXTENSIONS,
                move=move,
                progress_callback=progress_callback,
                use_tqdm=False,
            )
            self._events.put(("done", result))
        except FaceSorterError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:  # noqa: BLE001 - surface any unexpected failure to the UI instead of crashing silently
            self._events.put(("error", f"Unexpected error: {exc}"))

    def _poll_events(self) -> None:
        try:
            while True:
                event = self._events.get_nowait()
                self._handle_event(event)
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _handle_event(self, event: tuple) -> None:
        kind = event[0]

        if kind == "progress":
            _, index, total, filename, status = event
            self.progress_bar.set(index / total if total else 0)
            self.status_label.configure(text=f"[{index}/{total}] {filename}")
            symbol = {"matched": "MATCH", "unmatched": "no match", "error": "ERROR"}[status]
            self._log(f"[{index}/{total}] {symbol:9s} {filename}")

        elif kind == "done":
            result = event[1]
            self.progress_bar.set(1)
            self.status_label.configure(
                text=f"Done -- {result.matched}/{result.total} matched ({result.errors} error(s))."
            )
            self._log(f"\nFinished: {result.matched}/{result.total} photo(s) matched, {result.errors} error(s).")
            self.run_button.configure(state="normal", text="Start Sorting")

        elif kind == "error":
            self.status_label.configure(text="Failed.")
            self._log(f"ERROR: {event[1]}")
            messagebox.showerror("Face Sorter", event[1])
            self.run_button.configure(state="normal", text="Start Sorting")


def main() -> None:
    app = FaceSorterApp()
    app.mainloop()


if __name__ == "__main__":
    main()
