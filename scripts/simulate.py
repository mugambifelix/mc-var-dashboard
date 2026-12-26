import json
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
yf.set_tz_cache_location("/tmp/yf_cache")

def load_prices(tickers: list[str], start: str, csv_path: Path) -> pd.DataFrame:
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        date_col = next((c for c in df.columns if c.lower() in ("date", "timestamp")), df.columns[0])
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col).sort_index()
        available = [t for t in tickers if t in df.columns]
        if len(available) == len(tickers):
            return df[tickers].loc[start:].ffill().dropna()

    raw = yf.download(tickers, start=start, auto_adjust=True,progress=False, threads=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    return close.ffill().dropna()


def run_scenario(
    prices: pd.DataFrame,
    weights: np.ndarray,
    shock: float,
    n_sims: int = 10_000,
    horizon: int = 21,
    seed: int = 42,
) -> dict:
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()

    log_rets = np.log(prices / prices.shift(1)).dropna()
    n_assets = log_rets.shape[1]
    mu_daily = log_rets.mean().to_numpy()
    sigma_daily = log_rets.std(ddof=1).to_numpy()

    if n_assets == 1:
        cov_daily = np.array([[sigma_daily[0] ** 2]])
        chol_L = np.array([[sigma_daily[0]]])
    else:
        corr = log_rets.corr().to_numpy()
        if shock != 0.0:
            shocked = corr.copy()
            off_diag = ~np.eye(n_assets, dtype=bool)
            shocked[off_diag] = np.clip(shocked[off_diag] + shock, -0.99, 0.99)
            eigvals, eigvecs = np.linalg.eigh(shocked)
            eigvals = np.clip(eigvals, 1e-6, None)
            corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
            d = np.sqrt(np.diag(corr))
            corr = corr / np.outer(d, d)
        cov_daily = np.outer(sigma_daily, sigma_daily) * corr
        chol_L = np.linalg.cholesky(cov_daily)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sims, horizon, n_assets))
    shocks = z @ chol_L.T
    sim_log_rets = (mu_daily - 0.5 * sigma_daily ** 2) + shocks
    cum_rets = np.exp(sim_log_rets.sum(axis=1)) - 1.0
    port_rets = cum_rets @ weights
    Port_rets = np.asarray(port_rets, dtype=float)
    Port_rets = port_rets[np.isfinite(port_rets)]
    if port_rets.size == 0:
            raise RuntimeError("No finite simulated returns for shock="+ str (shock))





    losses = -port_rets
    var_95 = float(np.percentile(losses, 95))
    tail = losses[losses >= var_95]
    es_95 = float(tail.mean() if len(tail) else var_95)
    
    
    

    counts, edges = np.histogram(port_rets * 100.0, bins=40)
    labels = [f"{edges[i]:.1f}%" for i in range(len(counts))]

    return {
        "shock": shock,
        "var_95_pct": round(var_95 * 100, 2),
        "es_95_pct": round(es_95 * 100, 2),
        "ann_vol_pct": round(float(np.sqrt(weights @ (cov_daily * 252) @ weights) * 100), 2),
        "hist_labels": labels,
        "hist_counts": counts.tolist(),
    }


def main() -> None:
    tickers = ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]
    weights = np.repeat(1 / len(tickers), len(tickers))
    prices = load_prices(tickers, start="2023-01-01", csv_path=Path("data/nse_prices.csv"))

    scenarios = {
        str(s): run_scenario(prices, weights, shock=s)
        for s in (0.0, 0.15, 0.30)
    }

    out_path = Path("site/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"tickers": tickers, "scenarios": scenarios}, indent=2))


if __name__ == "__main__":
    main()
