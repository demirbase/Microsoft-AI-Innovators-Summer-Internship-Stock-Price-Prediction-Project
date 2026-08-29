"""
Tkinter desktop GUI for the Stock Price Prediction (LSTM vs GRU) project.

Left panel: a live-updating chart of actual vs. predicted close price on the
test set. Right panel: dataset/model info, a model selector, a PLAY/STOP
button pair, live epoch/loss readout during training, and a results table
(MSE / RMSE / training time) once a model finishes.

This is a thin UI layer on top of the existing pipeline in src/ — it reuses
prepare_data(), LSTMModel/GRUModel, train_model(), and evaluate_model()
unchanged, so the GUI and the notebook/run_all.py always produce identical
results for identical hyperparameters.

Run with:
    python gui_app.py
"""
import os
import sys
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import torch
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.baselines import naive_last_value_forecast
from src.config import Config
from src.data_prep import prepare_data
from src.models import build_model
from src.train_eval import train_model, evaluate_model

# Hyperparameters come from the shared config, so the GUI, run_all.py and the
# notebook always train the identical model.
CFG = Config()
LIVE_UPDATE_EVERY = 5  # redraw the chart every N epochs during training

MODEL_COLORS = {"LSTM": "tab:blue", "GRU": "tab:orange"}

COLORS = {
    "app_bg": "#0f1b2d",
    "panel": "#f7f9fc",
    "card": "#ffffff",
    "ink": "#172235",
    "muted": "#65748b",
    "line": "#dbe3ed",
    "accent": "#10a6a6",
    "accent_dark": "#087d82",
    "danger": "#d9685f",
    "chart_grid": "#d7e1ea",
}


class StockPredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Stock Price Prediction — LSTM vs GRU")
        self.root.geometry("1150x680")
        self.root.minsize(950, 600)

        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        self._configure_styles(style)
        self.root.configure(bg=COLORS["app_bg"])

        self.data = prepare_data(
            CFG.csv_path, lookback=CFG.lookback, train_frac=CFG.train_frac,
            fit_scaler_on=CFG.fit_scaler_on,
        )
        self.test_true = self.data["scaler"].inverse_transform(
            self.data["y_test"].numpy()
        ).flatten()
        # Scored once up front: the "repeat today's price" forecast every
        # trained model has to beat to be worth anything.
        self.baseline = naive_last_value_forecast(
            self.data["X_test"], self.data["y_test"], self.data["scaler"]
        )

        self.msg_queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.training_thread = None
        self.pred_lines = {}
        self.last_metrics = {}

        self._build_layout()
        self._init_plot()
        self.root.after(100, self._poll_queue)

    def _configure_styles(self, style):
        """Set a consistent visual language without changing widget behavior."""
        style.configure("App.TFrame", background=COLORS["app_bg"])
        style.configure("Panel.TFrame", background=COLORS["panel"])
        style.configure("Card.TFrame", background=COLORS["card"])
        style.configure(
            "Title.TLabel", background=COLORS["panel"], foreground=COLORS["ink"],
            font=("Avenir Next", 18, "bold"),
        )
        style.configure(
            "Subtitle.TLabel", background=COLORS["panel"], foreground=COLORS["muted"],
            font=("Avenir Next", 10),
        )
        style.configure(
            "Body.TLabel", background=COLORS["panel"], foreground=COLORS["muted"],
            font=("Avenir Next", 10),
        )
        style.configure(
            "Panel.TLabel", background=COLORS["panel"], foreground=COLORS["ink"],
            font=("Avenir Next", 10, "bold"),
        )
        style.configure(
            "Status.TLabel", background=COLORS["panel"], foreground=COLORS["accent_dark"],
            font=("Avenir Next", 10, "bold"),
        )
        style.configure(
            "Card.TLabelframe", background=COLORS["card"], foreground=COLORS["ink"],
            bordercolor=COLORS["line"], relief="solid", borderwidth=1,
        )
        style.configure(
            "Card.TLabelframe.Label", background=COLORS["card"], foreground=COLORS["ink"],
            font=("Avenir Next", 10, "bold"),
        )
        style.configure(
            "TCombobox", fieldbackground=COLORS["card"], background=COLORS["card"],
            foreground=COLORS["ink"], bordercolor=COLORS["line"], padding=6,
        )
        style.configure(
            "Accent.TButton", background=COLORS["accent"], foreground="white",
            borderwidth=0, padding=(12, 9), font=("Avenir Next", 10, "bold"),
        )
        style.map("Accent.TButton", background=[("active", COLORS["accent_dark"]), ("disabled", "#a9cfd0")])
        style.configure(
            "Stop.TButton", background=COLORS["danger"], foreground="white",
            borderwidth=0, padding=(12, 9), font=("Avenir Next", 10, "bold"),
        )
        style.map("Stop.TButton", background=[("active", "#b94f49"), ("disabled", "#e5b6b2")])
        style.configure(
            "Treeview", background=COLORS["card"], fieldbackground=COLORS["card"],
            foreground=COLORS["ink"], rowheight=29, borderwidth=0,
            font=("Avenir Next", 9),
        )
        style.configure(
            "Treeview.Heading", background="#edf2f7", foreground=COLORS["muted"],
            relief="flat", font=("Avenir Next", 9, "bold"),
        )
        style.map("Treeview", background=[("selected", "#d6f0ef")], foreground=[("selected", COLORS["ink"])])

    # ---------------------------------------------------------------- layout
    def _build_layout(self):
        main = ttk.Frame(self.root, padding=18, style="App.TFrame")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, style="Panel.TFrame", padding=16)
        left.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(main, width=340, style="Panel.TFrame", padding=(20, 18, 18, 18))
        right.pack(side="right", fill="y", padx=(12, 0))
        right.pack_propagate(False)

        # --- chart (left) ---
        ttk.Label(left, text="LIVE FORECAST", style="Panel.TLabel").pack(anchor="w")
        ttk.Label(left, text="Actual close price against model predictions", style="Subtitle.TLabel").pack(
            anchor="w", pady=(2, 12)
        )
        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # --- info + controls (right) ---
        ttk.Label(
            right, text="Stock Price Prediction", style="Title.TLabel"
        ).pack(anchor="w")
        ttk.Label(
            right, text="LSTM vs GRU  /  PyTorch", style="Subtitle.TLabel"
        ).pack(anchor="w", pady=(0, 10))

        info = (
            f"Dataset: AMZN, 2006–2017 (Kaggle)\n"
            f"Lookback window: {CFG.lookback} days\n"
            f"Hidden units: {CFG.hidden_dim} | Layers: {CFG.num_layers}\n"
            f"Epochs: {CFG.epochs} | LR: {CFG.lr}\n"
            f"Naive baseline RMSE: ${self.baseline['rmse']:.2f}"
        )
        ttk.Label(right, text=info, justify="left", style="Body.TLabel").pack(
            anchor="w", pady=(0, 12)
        )

        ttk.Label(right, text="MODEL TO TRAIN", style="Panel.TLabel").pack(anchor="w")
        self.model_var = tk.StringVar(value="Both (LSTM + GRU)")
        ttk.Combobox(
            right,
            textvariable=self.model_var,
            values=["LSTM", "GRU", "Both (LSTM + GRU)"],
            state="readonly",
        ).pack(fill="x", pady=(2, 12))

        btn_row = ttk.Frame(right)
        btn_row.pack(fill="x", pady=(0, 10))
        self.play_btn = ttk.Button(btn_row, text="▶  PLAY", style="Accent.TButton", command=self.start_training)
        self.play_btn.pack(side="left", expand=True, fill="x")
        self.stop_btn = ttk.Button(
            btn_row, text="■  STOP", style="Stop.TButton", command=self.stop_training, state="disabled"
        )
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=(6, 0))

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(right, textvariable=self.status_var, wraplength=300, style="Status.TLabel").pack(
            anchor="w", pady=(0, 10)
        )

        progress_box = ttk.LabelFrame(right, text="Training progress", style="Card.TLabelframe", padding=10)
        progress_box.pack(fill="x", pady=(0, 10))
        self.epoch_var = tk.StringVar(value="Epoch: —")
        self.loss_var = tk.StringVar(value="Train loss (scaled): —")
        ttk.Label(progress_box, textvariable=self.epoch_var, style="Body.TLabel").pack(anchor="w")
        ttk.Label(progress_box, textvariable=self.loss_var, style="Body.TLabel").pack(anchor="w")

        results_box = ttk.LabelFrame(right, text="Results (test set)", style="Card.TLabelframe", padding=10)
        results_box.pack(fill="both", expand=True, pady=(0, 10))
        columns = ("model", "mse", "rmse", "time")
        self.tree = ttk.Treeview(results_box, columns=columns, show="headings", height=5)
        headers = [("model", "Model", 55), ("mse", "MSE", 85), ("rmse", "RMSE", 75), ("time", "Time (s)", 70)]
        for col, label, width in headers:
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width, anchor="center")
        self.tree.pack(fill="both", expand=True)

        self.save_btn = ttk.Button(
            right, text="↓  Save results (PNG + JSON)", style="Accent.TButton",
            command=self.save_results, state="disabled"
        )
        self.save_btn.pack(fill="x")

    def _init_plot(self):
        self.ax.clear()
        self.pred_lines = {}
        self.fig.patch.set_facecolor(COLORS["panel"])
        self.ax.set_facecolor(COLORS["card"])
        self.ax.plot(self.test_true, color=COLORS["ink"], linewidth=1.5, label="Actual")
        self.ax.set_title("Actual vs Predicted Close Price (test period)")
        self.ax.set_xlabel("Test day index")
        self.ax.set_ylabel("Price ($)")
        self.ax.grid(True, color=COLORS["chart_grid"], linewidth=0.7, alpha=0.75)
        self.ax.set_axisbelow(True)
        for spine in self.ax.spines.values():
            spine.set_color(COLORS["line"])
        self.ax.tick_params(colors=COLORS["muted"], labelsize=8)
        self.ax.xaxis.label.set_color(COLORS["muted"])
        self.ax.yaxis.label.set_color(COLORS["muted"])
        self.ax.title.set_color(COLORS["ink"])
        self.ax.legend()
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # -------------------------------------------------------------- training
    def start_training(self):
        if self.training_thread and self.training_thread.is_alive():
            return
        self.stop_flag.clear()
        self.play_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.save_btn.config(state="disabled")
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.last_metrics = {}
        self._init_plot()

        choice = self.model_var.get()
        model_names = ["LSTM", "GRU"] if choice.startswith("Both") else [choice]

        self.training_thread = threading.Thread(
            target=self._train_worker, args=(model_names,), daemon=True
        )
        self.training_thread.start()

    def stop_training(self):
        self.stop_flag.set()
        self.status_var.set("Stopping after current epoch…")

    def _train_worker(self, model_names):
        """Runs on a background thread; only ever talks to the GUI via msg_queue."""
        for name in model_names:
            self.msg_queue.put(("status", f"Training {name}…"))
            torch.manual_seed(CFG.seed)
            model = build_model(
                name, hidden_dim=CFG.hidden_dim, num_layers=CFG.num_layers, dropout=CFG.dropout
            )

            def on_epoch(epoch, total, loss_val, name=name, model=model):
                if epoch % LIVE_UPDATE_EVERY == 0 or epoch == 1 or epoch == total:
                    model.eval()
                    with torch.no_grad():
                        pred_scaled = model(self.data["X_test"])
                    pred = self.data["scaler"].inverse_transform(
                        pred_scaled.numpy()
                    ).flatten()
                    model.train()
                    self.msg_queue.put(("epoch", name, epoch, total, loss_val, pred))

            history, train_time = train_model(
                model,
                self.data["X_train"],
                self.data["y_train"],
                num_epochs=CFG.epochs,
                lr=CFG.lr,
                print_every=0,
                on_epoch=on_epoch,
                should_stop=lambda: self.stop_flag.is_set(),
            )
            metrics = evaluate_model(model, self.data["X_test"], self.data["y_test"], self.data["scaler"])
            self.msg_queue.put(("done_model", name, metrics, train_time))
            if self.stop_flag.is_set():
                break
        self.msg_queue.put(("all_done",))

    # -------------------------------------------------------------- GUI side
    def _poll_queue(self):
        try:
            while True:
                item = self.msg_queue.get_nowait()
                kind = item[0]
                if kind == "status":
                    self.status_var.set(item[1])
                elif kind == "epoch":
                    _, name, epoch, total, loss_val, pred = item
                    self.epoch_var.set(f"[{name}] Epoch: {epoch}/{total}")
                    self.loss_var.set(f"Train loss (scaled): {loss_val:.6f}")
                    self._update_pred_line(name, pred, final=False)
                elif kind == "done_model":
                    _, name, metrics, train_time = item
                    self._update_pred_line(name, metrics["y_pred"], final=True)
                    self.tree.insert(
                        "", "end",
                        values=(name, f"{metrics['mse']:.2f}", f"${metrics['rmse']:.2f}", f"{train_time:.2f}"),
                    )
                    self.last_metrics[name] = {
                        "mse": metrics["mse"],
                        "rmse": metrics["rmse"],
                        "train_time_sec": train_time,
                    }
                elif kind == "all_done":
                    self.status_var.set("Training complete.")
                    self.play_btn.config(state="normal")
                    self.stop_btn.config(state="disabled")
                    self.save_btn.config(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _update_pred_line(self, name, pred, final):
        label = f"{name} predicted" + ("" if final else " (training…)")
        line = self.pred_lines.get(name)
        if line is None:
            (line,) = self.ax.plot(pred, color=MODEL_COLORS.get(name), alpha=0.85, label=label)
            self.pred_lines[name] = line
        else:
            line.set_ydata(pred)
            line.set_label(label)
        self.ax.relim()
        self.ax.autoscale_view()
        self.ax.legend()
        self.canvas.draw_idle()

    def save_results(self):
        os.makedirs("results", exist_ok=True)
        png_path = "results/gui_actual_vs_predicted.png"
        json_path = "results/gui_metrics.json"
        self.fig.savefig(png_path, dpi=150, bbox_inches="tight")
        with open(json_path, "w") as f:
            json.dump(self.last_metrics, f, indent=2)
        messagebox.showinfo("Saved", f"Saved:\n{png_path}\n{json_path}")


def main():
    root = tk.Tk()
    StockPredictionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
