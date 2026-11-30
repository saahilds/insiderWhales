"""Fama–French five-factor plus momentum regressions (Ken French daily files).

The factor files are free from Ken French's data library. A local cache under
`data/raw/factors/` keeps CI offline: tests ship a tiny synthetic CSV, and the live
downloader is used only when the network is available. Every alpha is labelled
exploratory / survivor-only when the left-hand side comes from free prices.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import polars as pl
import statsmodels.api as sm

FF5_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
)
MOM_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"
)

FACTOR_COLS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom")


@dataclass(frozen=True)
class FactorRegression:
    n: int
    alpha_daily: float
    alpha_se: float
    alpha_t: float
    alpha_ann: float
    r_squared: float
    betas: dict[str, float]
    beta_ses: dict[str, float]
    factor_names: tuple[str, ...]


def _parse_french_daily(text: str, value_cols: list[str]) -> pl.DataFrame:
    """Parse a Ken French daily CSV (percent units, YYYYMMDD date, header then data)."""
    lines = text.splitlines()
    # Header is the line just before the first YYYYMMDD row (often `,Mkt-RF,...` or `Date,...`).
    first_data = next(
        (
            i
            for i, line in enumerate(lines)
            if len(line.split(",")[0].strip()) == 8 and line.split(",")[0].strip().isdigit()
        ),
        None,
    )
    if first_data is None or first_data == 0:
        return pl.DataFrame(schema={"date": pl.Date, **{c: pl.Float64 for c in value_cols}})
    header_i = first_data - 1
    cut = [lines[header_i]]
    for line in lines[first_data:]:
        if not line.strip():
            break
        first = line.split(",")[0].strip()
        if len(first) == 8 and first.isdigit():
            cut.append(line)
        else:
            break
    if len(cut) < 2:
        return pl.DataFrame(schema={"date": pl.Date, **{c: pl.Float64 for c in value_cols}})
    # Ensure the header's first cell is named Date so the date column is stable.
    header_cells = cut[0].split(",")
    header_cells[0] = "Date"
    cut[0] = ",".join(header_cells)
    df = pl.read_csv(io.StringIO("\n".join(cut)), infer_schema_length=0)
    out = df.rename({df.columns[0]: "date"})
    casts = [pl.col("date").str.strptime(pl.Date, "%Y%m%d")]
    for c in out.columns[1:]:
        casts.append(pl.col(c).cast(pl.Float64, strict=False) / 100.0)
    return out.with_columns(casts).drop_nulls("date")


def parse_ff5_csv(text: str) -> pl.DataFrame:
    return _parse_french_daily(text, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])


def parse_mom_csv(text: str) -> pl.DataFrame:
    # Momentum file column is often "Mom" after the date.
    df = _parse_french_daily(text, ["Mom"])
    # Rename whatever the second column is to Mom.
    if "Mom" not in df.columns and len(df.columns) >= 2:
        df = df.rename({df.columns[1]: "Mom"})
    return df.select("date", "Mom")


def merge_factors(ff5: pl.DataFrame, mom: pl.DataFrame) -> pl.DataFrame:
    return ff5.join(mom, on="date", how="inner").sort("date")


def load_factors_from_dir(path: Path) -> pl.DataFrame:
    """Load cached `ff5_daily.csv` and `mom_daily.csv` (Ken French layout or already decimal)."""
    ff5_path = path / "ff5_daily.csv"
    mom_path = path / "mom_daily.csv"
    ff5_text = ff5_path.read_text()
    mom_text = mom_path.read_text()
    # Accept either raw French files or a clean headered CSV with decimal returns.
    if ff5_text.lstrip()[:4].lower() == "date" and "," in ff5_text.splitlines()[0]:
        ff5 = pl.read_csv(ff5_path).with_columns(pl.col("date").cast(pl.Date))
        # If values look like percents (|x|>0.5 common), leave as-is when already decimal-ish.
        for c in ff5.columns[1:]:
            if ff5[c].dtype != pl.Float64:
                ff5 = ff5.with_columns(pl.col(c).cast(pl.Float64))
        # Heuristic: if median abs > 0.05 for Mkt-RF, treat as percent.
        if "Mkt-RF" in ff5.columns and float(ff5["Mkt-RF"].abs().median()) > 0.05:
            ff5 = ff5.with_columns(pl.col(pl.Float64) / 100.0)
    else:
        ff5 = parse_ff5_csv(ff5_text)
    if mom_text.lstrip()[:4].lower() == "date":
        mom = pl.read_csv(mom_path).with_columns(pl.col("date").cast(pl.Date))
        if "Mom" not in mom.columns:
            mom = mom.rename({mom.columns[1]: "Mom"})
        if float(mom["Mom"].abs().median()) > 0.05:
            mom = mom.with_columns(pl.col("Mom") / 100.0)
    else:
        mom = parse_mom_csv(mom_text)
    return merge_factors(ff5, mom)


def _read_zip_csv(url: str) -> str:
    with urlopen(url, timeout=60) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        return zf.read(name).decode("latin-1")


def download_factors(cache_dir: Path) -> pl.DataFrame:
    """Fetch FF5 + momentum daily files into `cache_dir` and return the merged frame."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ff5_text = _read_zip_csv(FF5_URL)
    mom_text = _read_zip_csv(MOM_URL)
    (cache_dir / "ff5_daily.csv").write_text(ff5_text)
    (cache_dir / "mom_daily.csv").write_text(mom_text)
    return load_factors_from_dir(cache_dir)


def regress_factors(
    returns: pl.DataFrame,
    factors: pl.DataFrame,
    *,
    return_col: str = "ret",
    date_col: str = "date",
    factor_names: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"),
    nw_lags: int = 5,
    sessions_per_year: int = 252,
) -> FactorRegression:
    """OLS of excess strategy return on the named factors, Newey–West standard errors.

    `returns` must have `date` and `ret` (decimal). The risk-free rate is subtracted when `RF`
    is present in `factors`. Incomplete dates are dropped, never filled.
    """
    cols = [date_col, return_col]
    panel = (
        returns.select(cols)
        .rename({date_col: "date", return_col: "ret"})
        .join(factors, on="date", how="inner")
        .drop_nulls(
            ["ret", *factor_names, "RF"] if "RF" in factors.columns else ["ret", *factor_names]
        )
        .sort("date")
    )
    if panel.height < len(factor_names) + 2:
        raise ValueError(f"need more overlapping observations than factors; got {panel.height}")
    y = panel["ret"].to_numpy().astype(float)
    if "RF" in panel.columns:
        y = y - panel["RF"].to_numpy().astype(float)
    x = panel.select(list(factor_names)).to_numpy().astype(float)
    x = sm.add_constant(x, has_constant="add")
    model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    names = ("alpha", *factor_names)
    params = {n: float(model.params[i]) for i, n in enumerate(names)}
    ses = {n: float(model.bse[i]) for i, n in enumerate(names)}
    alpha = params["alpha"]
    alpha_se = ses["alpha"]
    return FactorRegression(
        n=int(panel.height),
        alpha_daily=alpha,
        alpha_se=alpha_se,
        alpha_t=alpha / alpha_se if alpha_se else float("nan"),
        alpha_ann=alpha * sessions_per_year,
        r_squared=float(model.rsquared),
        betas={n: params[n] for n in factor_names},
        beta_ses={n: ses[n] for n in factor_names},
        factor_names=factor_names,
    )


def regression_to_row(reg: FactorRegression, label: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "label": label,
        "n": reg.n,
        "alpha_daily": reg.alpha_daily,
        "alpha_ann": reg.alpha_ann,
        "alpha_se": reg.alpha_se,
        "alpha_t": reg.alpha_t,
        "r_squared": reg.r_squared,
    }
    for name in reg.factor_names:
        row[f"beta_{name}"] = reg.betas[name]
        row[f"se_{name}"] = reg.beta_ses[name]
    return row


def synthetic_factors(start: date, n: int, seed: int = 0) -> pl.DataFrame:
    """Deterministic toy factor panel for offline tests (not Ken French data)."""
    rng = np.random.default_rng(seed)
    # Weekdays only.
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d = date.fromordinal(d.toordinal() + 1)
    rows = {
        "date": days,
        "Mkt-RF": rng.normal(0.0003, 0.01, n),
        "SMB": rng.normal(0.0, 0.005, n),
        "HML": rng.normal(0.0, 0.005, n),
        "RMW": rng.normal(0.0, 0.004, n),
        "CMA": rng.normal(0.0, 0.004, n),
        "RF": np.full(n, 0.00004),
        "Mom": rng.normal(0.0, 0.006, n),
    }
    return pl.DataFrame(rows)
