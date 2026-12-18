"""Train baselines and the spatio-temporal LSTM, then write paper-ready metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    CENTER_STATION,
    CHECKPOINT_DIR,
    DROPOUT,
    EPOCHS,
    FIGURE_DIR,
    HIDDEN_SIZE,
    HIST_END,
    HIST_START,
    HORIZON,
    LEARNING_RATE,
    LOOKBACK,
    NUM_LAYERS,
    RESULT_DIR,
    SEED,
    STATIONS,
    TARGET_LABELS,
)
from src.collect.open_meteo import OpenMeteoClient
from src.models.baselines import PersistenceBaseline, RidgeBaseline
from src.models.lstm_st import SpatioTemporalLSTM
from src.preprocess.pipeline import PreprocessPipeline, SequenceBundle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clip_history(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the configured three-month window, even if a longer cache exists."""
    idx = pd.to_datetime(df.index)
    start = pd.Timestamp(HIST_START)
    end = pd.Timestamp(HIST_END)
    return df.loc[(idx >= start) & (idx.normalize() <= end)]


def load_or_fetch_panel() -> pd.DataFrame:
    csv_path = ROOT / "data" / "panel_history_daily.csv"
    raw_path = ROOT / "data" / "panel_history_hourly.csv"
    client = OpenMeteoClient()
    pipe = PreprocessPipeline()
    if csv_path.exists():
        daily = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        return clip_history(daily)
    if raw_path.exists():
        hourly = pd.read_csv(raw_path, index_col=0, parse_dates=True)
    else:
        print(f"Downloading Open-Meteo panel {HIST_START} to {HIST_END}...")
        hourly = client.build_panel_history(STATIONS, HIST_START, HIST_END)
        client.save_panel_csv(hourly, "panel_history_hourly.csv")
    hourly = clip_history(hourly)
    daily = pipe.to_daily(hourly)
    daily.to_csv(csv_path, encoding="utf-8")
    return daily


def split_bundle(bundle: SequenceBundle, ratios=(0.70, 0.15, 0.15)):
    n = len(bundle.x)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    idx = {
        "train": slice(0, n_train),
        "val": slice(n_train, n_train + n_val),
        "test": slice(n_train + n_val, n),
    }
    return idx


def train_lstm(x_train, y_train, x_val, y_val, input_size: int, n_targets: int) -> tuple[SpatioTemporalLSTM, dict]:
    device = torch.device("cpu")  # small model; avoid unstable local CUDA init
    model = SpatioTemporalLSTM(
        input_size=input_size,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        horizon=HORIZON,
        n_targets=n_targets,
        dropout=DROPOUT,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=32,
        shuffle=True,
    )
    history = {"train": [], "val": []}
    best_state = None
    best_val = float("inf")
    patience, stale = 8, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * len(xb)
        train_loss = running / len(x_train)
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(x_val).to(device))
            val_loss = loss_fn(val_pred, torch.from_numpy(y_val).to(device)).item()
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"epoch {epoch:02d}  train={train_loss:.4f}  val={val_loss:.4f}")
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print("early stopping")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu()
    model.eval()
    return model, history


def predict_lstm(model: SpatioTemporalLSTM, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()


def metrics_block(y_true: np.ndarray, y_pred: np.ndarray, target_cols: list[str]) -> dict:
    out = {"overall": {}, "by_target": {}, "by_horizon": {}}
    out["overall"] = _scores(y_true.reshape(-1), y_pred.reshape(-1))
    for i, name in enumerate(target_cols):
        out["by_target"][name] = _scores(y_true[:, :, i].reshape(-1), y_pred[:, :, i].reshape(-1))
    for h in range(y_true.shape[1]):
        out["by_horizon"][str(h + 1)] = _scores(y_true[:, h, :].reshape(-1), y_pred[:, h, :].reshape(-1))
    return out


def _scores(yt: np.ndarray, yp: np.ndarray) -> dict:
    yt = yt.astype(np.float64)
    yp = yp.astype(np.float64)
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    denom = np.clip(np.abs(yt), 1e-3, None)
    mape = float(np.mean(np.abs((yt - yp) / denom)) * 100)
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


def inverse(bundle: SequenceBundle, arr: np.ndarray) -> np.ndarray:
    flat = arr.reshape(-1, arr.shape[-1])
    inv = bundle.scaler_y.inverse_transform(flat)
    return inv.reshape(arr.shape)


def plot_history(history: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(history["train"], label="训练损失")
    ax.plot(history["val"], label="验证损失")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title("ST-LSTM 训练曲线")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pred(y_true, y_pred, target_cols, path: Path) -> None:
    n = min(4, len(target_cols))
    fig, axes = plt.subplots(n, 1, figsize=(8.5, 2.2 * n), sharex=True)
    if n == 1:
        axes = [axes]
    t = np.arange(len(y_true))
    for i, ax in enumerate(axes):
        ax.plot(t, y_true[:, 0, i], label="观测", linewidth=1.4)
        ax.plot(t, y_pred[:, 0, i], label="ST-LSTM 第1天预报", linewidth=1.2)
        ax.set_ylabel(TARGET_LABELS.get(target_cols[i], target_cols[i]))
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right")
    axes[-1].set_xlabel("测试集日期序号")
    fig.suptitle("大连近海逐日预报与观测对比（超前 1 天）", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_horizon(metrics: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name, block in metrics.items():
        xs = [int(k) for k in block["by_horizon"]]
        ys = [block["by_horizon"][str(k)]["RMSE"] for k in xs]
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("预报时效 (天)")
    ax.set_ylabel("标准化 RMSE")
    ax.set_title("不同模型 7 日时效误差（无量纲）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_corr(table: pd.DataFrame, path: Path) -> None:
    cols = [c for c in table.columns if not c.endswith(("__lat", "__lon")) and "__" not in c]
    cols = [c for c in cols if table[c].nunique() > 5][:10]
    corr = table[cols].corr()
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("中心站多变量相关结构")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    set_seed()
    daily = load_or_fetch_panel()
    pipe = PreprocessPipeline()
    table = pipe.make_spatial_table(daily)
    bundle = pipe.build_sequences(table, fit_scaler=True)
    print("samples", bundle.x.shape, "features", len(bundle.feature_cols))
    idx = split_bundle(bundle)
    x_tr, y_tr = bundle.x[idx["train"]], bundle.y[idx["train"]]
    x_va, y_va = bundle.x[idx["val"]], bundle.y[idx["val"]]
    x_te, y_te = bundle.x[idx["test"]], bundle.y[idx["test"]]

    # Ablation: center-only features.
    center_idx = [
        i
        for i, c in enumerate(bundle.feature_cols)
        if c.split("__")[0] in {CENTER_STATION, *bundle.target_cols} or "__" not in c
    ]
    x_tr_c = x_tr[:, :, center_idx]
    x_va_c = x_va[:, :, center_idx]
    x_te_c = x_te[:, :, center_idx]

    print("Training center-only LSTM...")
    lstm_c, hist_c = train_lstm(x_tr_c, y_tr, x_va_c, y_va, x_tr_c.shape[-1], y_tr.shape[-1])
    print("Training ST-LSTM...")
    lstm_st, hist_st = train_lstm(x_tr, y_tr, x_va, y_va, x_tr.shape[-1], y_tr.shape[-1])

    persist = PersistenceBaseline()
    target_pos = [bundle.feature_cols.index(c) for c in bundle.target_cols]
    ridge = RidgeBaseline(alpha=1.0).fit(x_tr, y_tr)

    pred_scaled = {
        "Ridge": ridge.predict(x_te),
        "LSTM": predict_lstm(lstm_c, x_te_c),
        "ST-LSTM": predict_lstm(lstm_st, x_te),
    }

    y_true_inv = inverse(bundle, y_te)
    pred_inv = {k: inverse(bundle, v) for k, v in pred_scaled.items()}
    last_phys = bundle.scaler_x.inverse_transform(x_te[:, -1, :])
    persist_vals = np.stack([last_phys[:, i] for i in target_pos], axis=1)
    pred_inv["Persistence"] = np.repeat(persist_vals[:, None, :], HORIZON, axis=1)
    persist_scaled = bundle.scaler_y.transform(pred_inv["Persistence"].reshape(-1, len(bundle.target_cols)))
    persist_scaled = persist_scaled.reshape(pred_inv["Persistence"].shape)
    pred_scaled["Persistence"] = persist_scaled
    report = {
        name: metrics_block(y_true_inv, yp, bundle.target_cols) for name, yp in pred_inv.items()
    }
    pers = report["Persistence"]
    report_std = {
        name: metrics_block(y_te, pred_scaled[name], bundle.target_cols) for name in pred_inv
    }
    print(json.dumps({k: v["overall"] for k, v in report.items()}, indent=2, ensure_ascii=False))
    print("standardized", json.dumps({k: v["overall"] for k, v in report_std.items()}, indent=2))
    skill = {}
    for name, block in report.items():
        skill[name] = {}
        for tgt, scores in block["by_target"].items():
            base = pers["by_target"][tgt]["RMSE"]
            skill[name][tgt] = 1.0 - scores["RMSE"] / (base + 1e-9)
    print("skill vs persistence", json.dumps(skill, indent=2, ensure_ascii=False))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(lstm_st.state_dict(), CHECKPOINT_DIR / "st_lstm.pt")
    joblib.dump(bundle.scaler_x, CHECKPOINT_DIR / "scaler_x.pkl")
    joblib.dump(bundle.scaler_y, CHECKPOINT_DIR / "scaler_y.pkl")
    meta = {
        "input_size": int(x_tr.shape[-1]),
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "horizon": HORIZON,
        "n_targets": int(y_tr.shape[-1]),
        "dropout": DROPOUT,
        "feature_cols": bundle.feature_cols,
        "target_cols": bundle.target_cols,
        "lookback": LOOKBACK,
        "hist_start": HIST_START,
        "hist_end": HIST_END,
        "stations": STATIONS,
    }
    (CHECKPOINT_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULT_DIR / "metrics.json").write_text(
        json.dumps(
            {"physical": report, "standardized": report_std, "skill_vs_persistence": skill},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (RESULT_DIR / "history_st.json").write_text(json.dumps(hist_st), encoding="utf-8")
    (RESULT_DIR / "history_center.json").write_text(json.dumps(hist_c), encoding="utf-8")

    plot_history(hist_st, FIGURE_DIR / "fig_loss_curve.png")
    plot_pred(y_true_inv, pred_inv["ST-LSTM"], bundle.target_cols, FIGURE_DIR / "fig_pred_vs_obs.png")
    plot_horizon(report_std, FIGURE_DIR / "fig_horizon_rmse.png")
    plot_corr(table, FIGURE_DIR / "fig_correlation.png")

    # Per-target RMSE table figure.
    names = list(report.keys())
    targets = bundle.target_cols
    mat = np.array([[report[m]["by_target"][t]["RMSE"] for t in targets] for m in names])
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    im = ax.imshow(mat, cmap="YlOrRd")
    ax.set_xticks(range(len(targets)), [TARGET_LABELS.get(t, t) for t in targets], rotation=25, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3g}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("各模型分变量 RMSE")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig_target_rmse.png", dpi=200)
    plt.close(fig)
    print("artifacts written to", CHECKPOINT_DIR, FIGURE_DIR, RESULT_DIR)


if __name__ == "__main__":
    main()
