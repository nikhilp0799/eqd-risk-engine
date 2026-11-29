"""The daily ingest job: pull -> validate schema -> write raw -> write curated -> emit QC report."""

from __future__ import annotations

import datetime as dt
import functools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from eqdrisk.config import BaseConfig
from eqdrisk.io import sources, store
from eqdrisk.io.schemas import (
    CHAIN_REQUIRED_NOT_NULL,
    CHAIN_SCHEMA,
    CURVE_REQUIRED_NOT_NULL,
    CURVE_SCHEMA,
    DIVIDEND_REQUIRED_NOT_NULL,
    DIVIDEND_SCHEMA,
    UNDERLYING_REQUIRED_NOT_NULL,
    UNDERLYING_SCHEMA,
    VOL_INDEX_REQUIRED_NOT_NULL,
    VOL_INDEX_SCHEMA,
    validate,
)
from eqdrisk.marketdata.calendar import BOND_CALENDAR, is_trading_day, last_n_trading_days
from eqdrisk.marketdata.quality import DEFAULT_STALE_MINUTES, staleness_reference_ts

NY_TZ = "America/New_York"


# Three attempts per fetch: the daily ingest crashed on 6 of 26 trading days
# (2026-09-11..30) from transient Yahoo failures (`^SPX` KeyError
# 'currentTradingPeriod') and network timeouts; option chains are live-only, so
# a lost day can never be backfilled.
RETRY_DELAYS_SECONDS: tuple[float, ...] = (5.0, 30.0)
_sleep = time.sleep  # patched out in tests

# Waits before re-fetching a chain whose feed looks frozen. On 2026-10-30 the
# 16:30 pull got an SPX chain whose latest trade was 14:59 ET, so every quote
# failed the 30-minute staleness filter and the day had no SPX surface; a
# weekend re-pull has no bids, so such a day cannot be rebuilt later. How long
# that lag lasted is unknown, so if it outlasts these waits the underlying is
# left unwritten and a later re-run (without --force) can still fill it.
FROZEN_FEED_DELAYS_SECONDS: tuple[float, ...] = (60.0, 300.0, 600.0)

T = TypeVar("T")


def _with_retries(label: str, fn: Callable[[], T], retries: list[str]) -> T:
    """Call `fn`, retrying after each delay in `RETRY_DELAYS_SECONDS`. Every
    data-source call here is network I/O whose failures (timeouts, Yahoo
    returning a malformed payload as a KeyError, ...) are transient, so any
    exception is retried; the last one propagates to the caller."""
    for attempt, delay in enumerate((*RETRY_DELAYS_SECONDS, None), start=1):
        try:
            return fn()
        except Exception as exc:
            if delay is None:
                raise
            retries.append(f"{label}: attempt {attempt} failed ({_describe(exc)}), retrying")
            _sleep(delay)
    raise AssertionError("unreachable")


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


@dataclass
class QCReport:
    asof: dt.date
    # What failed even after retries (one entry per underlying or data feed):
    # the run carries on without it rather than aborting everything.
    failures: dict[str, str] = field(default_factory=dict)
    retries: list[str] = field(default_factory=list)
    chain_rows: dict[str, int] = field(default_factory=dict)
    null_rates: dict[str, dict[str, float]] = field(default_factory=dict)
    prior_day_row_delta: dict[str, int | None] = field(default_factory=dict)
    rejections: dict[str, dict[str, int]] = field(default_factory=dict)
    snap_alerts: list[str] = field(default_factory=list)
    # Underlyings whose existing snapshot for this date was kept, not replaced.
    kept_existing: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"QC report — {self.asof}"]
        for underlying, n in self.chain_rows.items():
            lines.append(f"  {underlying}: {n} quotes")
            noteworthy = {k: v for k, v in self.null_rates.get(underlying, {}).items() if v > 0}
            if noteworthy:
                lines.append(f"    null rates: {noteworthy}")
            delta = self.prior_day_row_delta.get(underlying)
            if delta is not None:
                lines.append(f"    vs prior day: {delta:+d} rows")
            rej = self.rejections.get(underlying)
            if rej:
                lines.append(f"    rejected: {rej}")
        if self.kept_existing:
            lines.append(
                f"  kept existing snapshot (not re-fetched, use --force to replace): "
                f"{self.kept_existing}"
            )
        if self.retries:
            lines.append("  RETRIES:")
            lines.extend(f"    {r}" for r in self.retries)
        alerts = self.snap_alerts + [
            f"FAILED after retries: {name} ({why})" for name, why in self.failures.items()
        ]
        if alerts:
            lines.append("  ALERTS:")
            lines.extend(f"    {a}" for a in alerts)
        return "\n".join(lines)


@dataclass
class SnapshotResult:
    asof: dt.date
    qc: QCReport
    curated_root: Path


def _prior_day_count(chains_root: Path, underlying: str, asof: dt.date) -> int | None:
    if not chains_root.exists() or not any(chains_root.rglob("*.parquet")):
        return None
    partitioning = ds.partitioning(
        pa.schema([("asof_date", pa.date32()), ("underlying", pa.string())]), flavor="hive"
    )
    dataset = ds.dataset(str(chains_root), format="parquet", partitioning=partitioning)
    filt = (ds.field("underlying") == underlying) & (ds.field("asof_date") < asof)
    table = dataset.to_table(filter=filt, columns=["asof_date"])
    if table.num_rows == 0:
        return None
    dates = table.column("asof_date").to_pandas()
    prior_date = dates.max()
    return int((dates == prior_date).sum())


def _clean_chain(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Row-level, reason-coded rejection for structurally-unusable rows.

    This is distinct from Step 3's market-quality filters (ZERO_BID, WIDE_SPREAD,
    ...): those judge whether a quote is fit to calibrate on. This judges whether
    a row can even be identified as a contract at all — a single malformed row
    here should not fail the whole day's ingestion the way a missing column does.
    """
    rejections: dict[str, int] = {}
    df = raw_df

    null_identity = df["expiry"].isna() | df["strike"].isna() | df["cp"].isna()
    if null_identity.any():
        rejections["NULL_IDENTITY"] = int(null_identity.sum())
        df = df.loc[~null_identity]

    dup = df.duplicated(subset=["expiry", "strike", "cp"], keep="last")
    if dup.any():
        rejections["DUPLICATE_CONTRACT"] = int(dup.sum())
        df = df.loc[~dup]

    return df.reset_index(drop=True), rejections


def _snap_offset_minutes(
    asof_ts: pd.Timestamp, asof: dt.date, canonical_snap_time: dt.time
) -> float:
    canonical = pd.Timestamp.combine(asof, canonical_snap_time).tz_localize(NY_TZ)
    return (asof_ts - canonical).total_seconds() / 60.0


class FrozenFeedError(RuntimeError):
    """The chain's latest trade is so old that every quote would fail the
    staleness filter: the feed stopped updating, not the market."""


def _frozen_feed(
    raw_df: pd.DataFrame, asof: dt.date, asof_ts: pd.Timestamp, canonical_snap_time: dt.time
) -> str | None:
    """Why this chain looks frozen, or None if it does not. Frozen means its
    latest trade is older than the staleness window measured from the same
    reference `vol.implied` uses, so no quote could pass `classify_quotes`."""
    if raw_df.empty or raw_df["last_trade_ts"].isna().all():
        return None
    latest = pd.to_datetime(raw_df["last_trade_ts"]).max().tz_convert(NY_TZ)
    reference = staleness_reference_ts(asof_ts, asof, canonical_snap_time)
    if (reference - latest).total_seconds() / 60.0 <= DEFAULT_STALE_MINUTES:
        return None
    return (
        f"feed looks frozen, latest trade {latest.strftime('%Y-%m-%d %H:%M')} ET is more than "
        f"{DEFAULT_STALE_MINUTES} min before {reference.strftime('%H:%M')} ET"
    )


def _write_raw(raw_df: pd.DataFrame, raw_root: Path, asof: dt.date, underlying: str) -> None:
    raw_dir = raw_root / "chains" / f"asof_date={asof.isoformat()}" / f"underlying={underlying}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_parquet(raw_dir / "part-0.parquet", index=False)


def _read_raw(raw_root: Path, asof: dt.date, underlying: str) -> pd.DataFrame:
    path = raw_root / "chains" / f"asof_date={asof.isoformat()}" / f"underlying={underlying}"
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no saved raw chain at {path}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _snapshot_chain(
    underlying: str,
    asof: dt.date,
    asof_ts: pd.Timestamp,
    raw_root: Path,
    chains_curated_root: Path,
    qc: QCReport,
    canonical_snap_time: dt.time,
    from_raw: bool = False,
) -> None:
    if from_raw:
        # A day whose live fetch was rejected (2026-11-27, half-day close) or
        # captured elsewhere: the saved raw chain goes through the same checks
        # and cleaning as a live one, measured from its own capture time.
        raw_df = _read_raw(raw_root, asof, underlying)
        frozen = _frozen_feed(
            raw_df, asof, pd.Timestamp(raw_df["asof_ts"].iloc[0]), canonical_snap_time
        )
        if frozen is not None:
            raise FrozenFeedError(frozen)
        _store_chain(raw_df, underlying, asof, chains_curated_root, qc)
        return

    raw_df = _with_retries(
        f"{underlying} option chain",
        lambda: sources.fetch_option_chain(underlying, asof_ts),
        qc.retries,
    )
    for delay in (*FROZEN_FEED_DELAYS_SECONDS, None):
        frozen = _frozen_feed(raw_df, asof, asof_ts, canonical_snap_time)
        if frozen is None:
            break
        if delay is None:
            _write_raw(raw_df, raw_root, asof, underlying)
            raise FrozenFeedError(frozen)
        qc.retries.append(f"{underlying} option chain: {frozen}, re-fetching in {delay:.0f}s")
        _sleep(delay)
        asof_ts = pd.Timestamp.now(tz=NY_TZ)
        raw_df = _with_retries(
            f"{underlying} option chain",
            functools.partial(sources.fetch_option_chain, underlying, asof_ts),
            qc.retries,
        )

    _write_raw(raw_df, raw_root, asof, underlying)
    _store_chain(raw_df, underlying, asof, chains_curated_root, qc)


def _store_chain(
    raw_df: pd.DataFrame,
    underlying: str,
    asof: dt.date,
    chains_curated_root: Path,
    qc: QCReport,
) -> None:
    prior_count = _prior_day_count(chains_curated_root, underlying, asof)

    clean_df, rejections = _clean_chain(raw_df)
    if rejections:
        qc.rejections[underlying] = rejections

    table = validate(clean_df, CHAIN_SCHEMA, CHAIN_REQUIRED_NOT_NULL)
    store.write_partitioned(table, chains_curated_root, ["asof_date", "underlying"])

    qc.chain_rows[underlying] = table.num_rows
    qc.null_rates[underlying] = {
        col: (table.column(col).null_count / table.num_rows if table.num_rows else 0.0)
        for col in table.schema.names
    }
    qc.prior_day_row_delta[underlying] = (
        None if prior_count is None else table.num_rows - prior_count
    )


def _has_snapshot(chains_curated_root: Path, asof: dt.date, underlying: str) -> bool:
    part = chains_curated_root / f"asof_date={asof.isoformat()}" / f"underlying={underlying}"
    return part.is_dir() and any(part.glob("*.parquet"))


def missing_chains(cfg: BaseConfig, asof: dt.date) -> list[str]:
    """Universe names with no stored chain snapshot for `asof`. Chains are
    live-only, so the daily run waits and re-runs the ingest while this is
    non-empty (planning/ingest_catch_up_retry_plan.md)."""
    chains_root = Path(cfg.paths.curated) / "chains"
    universe = cfg.universe.index + cfg.universe.single_names
    return [u for u in universe if not _has_snapshot(chains_root, asof, u)]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY_TZ)  # patched in tests


# How often the catch-up wait checks the wall clock. One long sleep stops
# counting while the Mac sleeps and would fetch at whatever time it wakes.
POLL_SECONDS = 30.0


def _wait_until(target: pd.Timestamp) -> None:
    while _now() < target:
        _sleep(POLL_SECONDS)


def catch_up_chains(
    cfg: BaseConfig, asof: dt.date, log: Callable[[str], None] = print
) -> list[str]:
    """Re-run the ingest for names missing a chain for `asof`, each until its
    cutoff (`cfg.chain_catch_up`), and return the names still missing. Yahoo
    outages lost chains on 2026-10-23, 10-30 and 11-04 for longer than
    `_with_retries` waits, and a chain not fetched on its day is lost for good.
    The interval is the index one while an index name is still due, so SPX is
    retried often before its early cutoff. A past `asof` has every cutoff
    behind it and fetches nothing."""
    cu = cfg.chain_catch_up
    cutoffs = {u: cu.index_cutoff for u in cfg.universe.index} | {
        u: cu.single_name_cutoff for u in cfg.universe.single_names
    }
    deadline = {u: pd.Timestamp.combine(asof, t).tz_localize(NY_TZ) for u, t in cutoffs.items()}

    def due() -> list[str]:
        now = _now()
        return [u for u in missing_chains(cfg, asof) if now <= deadline[u]]

    while names := due():
        index_due = any(u in cfg.universe.index for u in names)
        interval = cu.index_interval_minutes if index_due else cu.single_name_interval_minutes
        # Wake no later than the earliest cutoff, a poll early so it is not missed.
        _wait_until(
            min(
                _now() + pd.Timedelta(minutes=interval),
                min(deadline[u] for u in names) - pd.Timedelta(seconds=POLL_SECONDS),
            )
        )
        if names := due():
            log(f"catch-up {_now():%H:%M}: fetching {' '.join(names)}")
            log(run_snapshot(cfg, asof, underlyings=names).qc.render())

    # Each fetch above re-fetches rates too; once the chains are in, a curve still
    # missing (Treasury posts after 15:30 ET) is retried alone until the index cutoff.
    rates_deadline = pd.Timestamp.combine(asof, cu.index_cutoff).tz_localize(NY_TZ)
    while rates_missing(cfg, asof):
        wake = min(
            _now() + pd.Timedelta(minutes=cu.index_interval_minutes),
            rates_deadline - pd.Timedelta(seconds=POLL_SECONDS),
        )
        # A fetch can return at once without the curve: stop once no wait is left,
        # or this would refetch in a loop with the clock standing still.
        if wake <= _now():
            break
        _wait_until(wake)
        log(f"catch-up {_now():%H:%M}: fetching rates")
        log(run_snapshot(cfg, asof, underlyings=[]).qc.render())
    return missing_chains(cfg, asof)


def rates_missing(cfg: BaseConfig, asof: dt.date) -> bool:
    """A bond-market day with no stored curve for `asof` (planning/same_day_rates_plan.md)."""
    if not is_trading_day(asof, BOND_CALENDAR):
        return False
    return store.latest_available_date(Path(cfg.paths.curated) / "curves", asof) != asof


def run_snapshot(
    cfg: BaseConfig,
    asof: dt.date,
    force: bool = False,
    underlyings: list[str] | None = None,
    from_raw: bool = False,
) -> SnapshotResult:
    """Without `force`, an underlying that already has a chain snapshot for `asof`
    keeps it: a re-run after the close used to overwrite the day's real snapshot
    with an after-hours one whose quotes mostly fail the staleness filter, and the
    original was lost (SPX on 2026-09-09 and 2026-09-14, found while rebuilding
    history, planning/input_stability_plan.md). Missing underlyings are still
    fetched, so re-running after a partial failure fills only the gaps.
    `underlyings` limits the chain fetch to those names (the catch-up retry);
    spot, rates and vol indices are fetched for the whole universe either way.
    `from_raw` builds the chains from the raw chains already saved for `asof`
    instead of fetching them (planning/half_day_close_plan.md)."""
    raw_root = Path(cfg.paths.raw)
    curated_root = Path(cfg.paths.curated)
    asof_ts = _now()

    universe = cfg.universe.index + cfg.universe.single_names
    chain_names = universe if underlyings is None else [u for u in universe if u in underlyings]
    qc = QCReport(asof=asof)
    chains_curated_root = curated_root / "chains"

    offset = _snap_offset_minutes(asof_ts, asof, cfg.canonical_snap_time)
    # A rebuild from saved chains is not a capture: its chains carry their own time.
    if not from_raw and abs(offset) > cfg.snap_tolerance_minutes:
        qc.snap_alerts.append(
            f"capture time {asof_ts.strftime('%H:%M:%S %Z')} is {offset:+.1f} min from "
            f"canonical snap {cfg.canonical_snap_time} ET "
            f"(tolerance {cfg.snap_tolerance_minutes}min)"
        )

    for underlying in chain_names:
        if not force and _has_snapshot(chains_curated_root, asof, underlying):
            qc.kept_existing.append(underlying)
            continue
        try:
            _snapshot_chain(
                underlying,
                asof,
                asof_ts,
                raw_root,
                chains_curated_root,
                qc,
                cfg.canonical_snap_time,
                from_raw=from_raw,
            )
        except Exception as exc:
            qc.failures[f"{underlying} option chain"] = _describe(exc)
            continue
        try:
            div_df = _with_retries(
                f"{underlying} dividends",
                functools.partial(sources.fetch_dividends, underlying),
                qc.retries,
            )
            if not div_df.empty:
                div_table = validate(div_df, DIVIDEND_SCHEMA, DIVIDEND_REQUIRED_NOT_NULL)
                store.write_partitioned(div_table, curated_root / "dividends", ["underlying"])
        except Exception as exc:
            qc.failures[f"{underlying} dividends"] = _describe(exc)

    # Spot and rates re-fetch a trailing window every day, so a failure here is
    # recovered by the next run; it is still reported, not fatal.
    ohlc_start = last_n_trading_days(asof, 10, cfg.calendar)[0]
    rates_start = last_n_trading_days(asof, 15, cfg.calendar)[0]
    feeds: list[tuple[str, Callable[[], pd.DataFrame], pa.Schema, list[str], str]] = [
        (
            "underlyings",
            lambda: sources.fetch_underlying_ohlc(
                universe, ohlc_start, asof + dt.timedelta(days=1)
            ),
            UNDERLYING_SCHEMA,
            UNDERLYING_REQUIRED_NOT_NULL,
            "underlyings",
        ),
        (
            "rates",
            lambda: sources.fetch_rates(rates_start, asof),
            CURVE_SCHEMA,
            CURVE_REQUIRED_NOT_NULL,
            "curves",
        ),
        (
            "vol indices",
            lambda: sources.fetch_vol_indices(rates_start, asof),
            VOL_INDEX_SCHEMA,
            VOL_INDEX_REQUIRED_NOT_NULL,
            "vol_indices",
        ),
    ]
    for label, fetch, schema, required, table_name in feeds:
        try:
            df = _with_retries(label, fetch, qc.retries)
            if not df.empty:
                table = validate(df, schema, required)
                store.write_partitioned(table, curated_root / table_name, ["asof_date"])
        except Exception as exc:
            qc.failures[label] = _describe(exc)

    return SnapshotResult(asof=asof, qc=qc, curated_root=curated_root)
