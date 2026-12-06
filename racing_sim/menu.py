from __future__ import annotations

from pathlib import Path
import shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox


def show_race_menu(project_root: Path):
    """Show a compact, scrollable launcher for the Magnetic 1v1 campaign only."""
    project_root = Path(project_root)
    tracks_dir = project_root / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"value": None}

    root = tk.Tk()
    root.title("Magnetic Racing Lab — 1v1 Diagnostic Setup")
    root.configure(bg="#f4f6f8")

    # Fit the window to the usable display. Keep the action buttons outside the
    # scroll area so Start/Exit are always visible, even with Windows scaling.
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    window_w = min(900, max(620, screen_w - 48))
    window_h = min(650, max(500, screen_h - 96))
    x = max(0, (screen_w - window_w) // 2)
    y = max(0, (screen_h - window_h) // 2)
    root.geometry(f"{window_w}x{window_h}+{x}+{y}")
    root.minsize(min(600, window_w), min(460, window_h))
    root.resizable(True, True)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("Title.TLabel", font=("Segoe UI", 17, "bold"), background="#f4f6f8")
    style.configure("Sub.TLabel", font=("Segoe UI", 9), background="#f4f6f8", foreground="#44515d")
    style.configure("Go.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 7))

    scroll_shell = ttk.Frame(root)
    scroll_shell.pack(side="top", fill="both", expand=True)
    canvas = tk.Canvas(scroll_shell, background="#f4f6f8", highlightthickness=0)
    scrollbar = ttk.Scrollbar(scroll_shell, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    content = ttk.Frame(canvas, padding=16)
    content_window = canvas.create_window((0, 0), window=content, anchor="nw")

    def update_scroll_region(_event=None):
        canvas.configure(scrollregion=canvas.bbox("all"))

    def fit_content_width(event):
        canvas.itemconfigure(content_window, width=event.width)

    content.bind("<Configure>", update_scroll_region)
    canvas.bind("<Configure>", fit_content_width)

    def on_mousewheel(event):
        if getattr(event, "delta", 0):
            units = int(-event.delta / 120)
            if units == 0:
                units = -1 if event.delta > 0 else 1
            canvas.yview_scroll(units, "units")
            return "break"

    root.bind_all("<MouseWheel>", on_mousewheel)
    root.bind_all("<Button-4>", lambda _event: canvas.yview_scroll(-1, "units"))
    root.bind_all("<Button-5>", lambda _event: canvas.yview_scroll(1, "units"))

    ttk.Label(content, text="Magnetic 1v1 Diagnostic Campaign", style="Title.TLabel").pack(anchor="w")
    ttk.Label(
        content,
        text="Compare the original Magnetic controller head-to-head against each eligible racing algorithm.",
        style="Sub.TLabel", wraplength=790,
    ).pack(anchor="w", pady=(3, 14))

    settings = ttk.LabelFrame(content, text="Simulation settings", padding=12)
    settings.pack(fill="x", pady=(0, 10))
    settings.columnconfigure(1, weight=1)

    track_var = tk.StringVar()
    track_combo = ttk.Combobox(settings, textvariable=track_var, state="readonly", width=42)
    track_combo.grid(row=0, column=1, sticky="ew", padx=8, pady=5)
    ttk.Label(settings, text="Track file").grid(row=0, column=0, sticky="w", pady=5)

    def refresh_tracks(select_name: str | None = None):
        paths = sorted(
            p for p in tracks_dir.iterdir()
            if p.suffix.lower() in (".json", ".csv") and p.name != "track_template.json"
        )
        names = [p.name for p in paths]
        track_combo["values"] = names
        if select_name and select_name in names:
            track_var.set(select_name)
        elif names and track_var.get() not in names:
            track_var.set(names[0])
        elif not names:
            track_var.set("")

    def add_track():
        filename = filedialog.askopenfilename(
            parent=root,
            title="Add a closed-loop track file",
            filetypes=[("Track files", "*.json *.csv"), ("JSON", "*.json"), ("CSV", "*.csv")],
        )
        if not filename:
            return
        source = Path(filename)
        destination = tracks_dir / source.name
        if destination.exists():
            messagebox.showerror("Track already exists", f"A file named {source.name} is already in tracks.", parent=root)
            return
        try:
            shutil.copy2(source, destination)
            refresh_tracks(destination.name)
        except OSError as exc:
            messagebox.showerror("Could not add track", str(exc), parent=root)

    ttk.Button(settings, text="Add track…", command=add_track).grid(row=0, column=2, padx=5)

    laps_var = tk.IntVar(value=3)
    ttk.Label(settings, text="Laps per heat").grid(row=1, column=0, sticky="w", pady=5)
    ttk.Spinbox(settings, from_=1, to=100, textvariable=laps_var, width=8).grid(
        row=1, column=1, sticky="w", padx=8, pady=5
    )

    pose_var = tk.StringVar(value="ground_truth")
    ttk.Label(settings, text="Pose input").grid(row=2, column=0, sticky="w", pady=5)
    ttk.Combobox(
        settings, textvariable=pose_var, state="readonly",
        values=("ground_truth", "slam"), width=18,
    ).grid(row=2, column=1, sticky="w", padx=8, pady=5)
    ttk.Label(
        settings,
        text="ground_truth isolates controller behaviour; slam tests estimated-pose behaviour.",
        style="Sub.TLabel", wraplength=640,
    ).grid(row=3, column=1, columnspan=2, sticky="w", padx=8, pady=(0, 4))

    speed_frame = ttk.Frame(settings)
    speed_frame.grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))
    ttk.Label(speed_frame, text="Shared vehicle speed ceiling:").pack(side="left")
    ttk.Label(speed_frame, text="5.0 m/s", font=("Segoe UI", 10, "bold")).pack(side="left", padx=5)
    ttk.Label(speed_frame, text="(identical limit for both cars)", style="Sub.TLabel").pack(side="left")

    campaign_speed_var = tk.StringVar(value="1x — real time")
    ttk.Label(settings, text="Simulation speed").grid(row=5, column=0, sticky="w", pady=(9, 2))
    ttk.Combobox(
        settings, textvariable=campaign_speed_var, state="readonly", width=22,
        values=("1x — real time", "2x — smooth", "5x — fast", "10x — very fast", "20x — maximum"),
    ).grid(row=5, column=1, sticky="w", padx=8, pady=(9, 2))
    ttk.Label(
        settings,
        text="Batches physics steps between screen refreshes; physics and controller timing are preserved.",
        style="Sub.TLabel", wraplength=620,
    ).grid(row=6, column=1, columnspan=2, sticky="w", padx=8, pady=(0, 3))

    history = ttk.LabelFrame(content, text="Keep your previous solo results", padding=12)
    history.pack(fill="x", pady=(0, 10))
    previous_results_var = tk.StringVar(value=str(project_root / "results" / "campaigns"))
    ttk.Label(history, text="Previous results folder").grid(row=0, column=0, sticky="w", pady=4)
    history_entry = ttk.Entry(history, textvariable=previous_results_var, width=55)
    history_entry.grid(row=0, column=1, sticky="ew", padx=8, pady=4)
    history.columnconfigure(1, weight=1)

    def browse_previous_results():
        initial = Path(previous_results_var.get()).expanduser()
        if not initial.exists():
            initial = project_root / "results"
        chosen_folder = filedialog.askdirectory(
            parent=root,
            title="Choose the previous results folder or a campaign folder",
            initialdir=str(initial if initial.exists() else project_root),
        )
        if chosen_folder:
            previous_results_var.set(chosen_folder)

    ttk.Button(history, text="Browse…", command=browse_previous_results).grid(row=0, column=2, padx=5)
    ttk.Label(
        history,
        text="Select the old results/campaigns folder (or a campaign folder containing participant_results.csv or historical_solo_results.csv). Files are imported read-only; no new solo races are started.",
        style="Sub.TLabel", wraplength=760,
    ).grid(row=1, column=0, columnspan=3, sticky="w", padx=2, pady=(3, 0))

    policy = ttk.LabelFrame(content, text="Fixed campaign lineup", padding=12)
    policy.pack(fill="x", pady=(0, 10))
    ttk.Label(
        policy,
        text=(
            "6 visible races — all strictly 1v1. Original Magnetic faces Pure Pursuit, Stanley, "
            "Follow-the-Gap, Hybrid, Wall Follow and MPC-Lite once each."
        ),
        style="Sub.TLabel", wraplength=760,
    ).pack(anchor="w")
    ttk.Label(
        policy,
        text=(
            "Magnetic Assist is excluded. No new solo races and no 3+ car races can be launched "
            "from this menu. Crash screenshots, LiDAR surroundings, magnetic force diagnostics "
            "and per-race results are saved automatically."
        ),
        style="Sub.TLabel", wraplength=760,
    ).pack(anchor="w", pady=(5, 0))

    buttons = ttk.Frame(root, padding=(12, 7))
    buttons.pack(side="bottom", fill="x")
    ttk.Label(
        buttons, text="Setup scrolls when needed • Start and Exit remain visible",
        style="Sub.TLabel",
    ).pack(side="left", padx=(2, 8))

    def start():
        if not track_var.get():
            messagebox.showwarning("No track selected", "Add or select a track file.", parent=root)
            return
        try:
            laps = int(laps_var.get())
            if not 1 <= laps <= 100:
                raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showwarning("Invalid lap count", "Enter a lap count from 1 to 100.", parent=root)
            return

        track_path = tracks_dir / track_var.get()
        try:
            from .track import Track
            Track.from_file(track_path)
        except Exception as exc:
            messagebox.showerror("Invalid track file", f"Could not load {track_path.name}:\n{exc}", parent=root)
            return

        speed_lookup = {
            "1x — real time": 1.0,
            "2x — smooth": 2.0,
            "5x — fast": 5.0,
            "10x — very fast": 10.0,
            "20x — maximum": 20.0,
        }
        result["value"] = {
            "track": str(track_path),
            "laps": laps,
            "pose_source": pose_var.get(),
            "campaign": True,
            "campaign_speed_multiplier": speed_lookup.get(campaign_speed_var.get(), 1.0),
            "previous_campaigns_root": previous_results_var.get().strip(),
        }
        root.destroy()

    ttk.Button(buttons, text="Exit", command=root.destroy).pack(side="right")
    ttk.Button(
        buttons, text="Start Magnetic 1v1 campaign", style="Go.TButton", command=start,
    ).pack(side="right", padx=8)

    refresh_tracks()
    root.mainloop()
    return result["value"]
