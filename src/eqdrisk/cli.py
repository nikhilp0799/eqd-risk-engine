"""Typer entrypoint for the eqdrisk pipeline.

Commands are implemented step by step; unimplemented ones raise NotImplementedError.
"""

from __future__ import annotations

import datetime as dt

import typer

from eqdrisk.config import BaseConfig

app = typer.Typer(help="eqd-risk-engine: equity derivatives risk analytics")


@app.command()
def ingest(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
    force: bool = typer.Option(
        False, "--force", help="Replace an existing snapshot for this date (default: keep it)"
    ),
    from_raw: bool = typer.Option(
        False,
        "--from-raw",
        help="Build the option chains from the raw chains already saved for this date "
        "instead of fetching them (spot, rates and vol indices are still fetched)",
    ),
) -> None:
    """Pull raw data, validate schema, write curated Parquet."""
    from eqdrisk.io.snapshot import run_snapshot

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_snapshot(cfg, asof, force=force, from_raw=from_raw)
    typer.echo(result.qc.render())
    # One underlying failing is reported but not fatal; nothing ingested at all is.
    if not result.qc.chain_rows and not result.qc.kept_existing:
        raise typer.Exit(code=1)


@app.command()
def missingchains(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Print the universe names with no option-chain snapshot for this date, space
    separated (nothing if complete): what the daily run's catch-up retry waits on."""
    from eqdrisk.io.snapshot import missing_chains

    cfg = BaseConfig.from_yaml(config)
    typer.echo(" ".join(missing_chains(cfg, dt.date.fromisoformat(date))))


@app.command()
def catchup(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Wait and re-fetch the option chains missing for this date, each name until its
    cutoff (chain_catch_up in the config); a past date fetches nothing."""
    from eqdrisk.io.snapshot import catch_up_chains

    cfg = BaseConfig.from_yaml(config)
    still_missing = catch_up_chains(cfg, dt.date.fromisoformat(date), log=typer.echo)
    if still_missing:
        typer.echo(f"STILL MISSING: {' '.join(still_missing)} (past the retry cutoff)")
    else:
        typer.echo("all option chains present")


@app.command()
def agentbench(
    models: str = typer.Option("qwen2.5:7b", help="Comma-separated Ollama models"),
    samples: int = typer.Option(2, help="Answers per model and day (seeds 0..n-1)"),
    days: str = typer.Option("", help="Only these days, comma-separated YYYY-MM-DD"),
    split: str = typer.Option("all", help="dev, test or all"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Run the AI investigation agent on stored real days with each model and score
    every answer against what the day's data says (planning/agent_benchmark_plan.md).
    Not part of the daily run: several models take hours."""
    from eqdrisk.agent import ollama_client
    from eqdrisk.agent.benchmark import run_benchmark, summarize

    names = [m.strip() for m in models.split(",") if m.strip()]
    installed = ollama_client.installed_models()
    if installed is None:
        typer.echo("Ollama is not reachable at localhost:11434")
        raise typer.Exit(code=1)
    missing = [m for m in names if m not in installed]
    if missing:
        typer.echo(f"not pulled yet: {' '.join(missing)} (run: ollama pull <model>)")
        raise typer.Exit(code=1)
    cfg = BaseConfig.from_yaml(config)
    only = [dt.date.fromisoformat(d.strip()) for d in days.split(",") if d.strip()] or None
    df = run_benchmark(
        cfg,
        names,
        samples,
        portfolio_path,
        days=only,
        split=None if split == "all" else split,
        log=typer.echo,
    )
    if not df.empty:
        typer.echo(summarize(df).to_string(index=False))


@app.command()
def agentbenchreport(
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Every stored benchmark answer, summarized per model and split."""
    from eqdrisk.agent.benchmark import load_results, summarize

    df = load_results(BaseConfig.from_yaml(config))
    typer.echo("no benchmark results yet" if df.empty else summarize(df).to_string(index=False))


@app.command()
def labelbench() -> None:
    """Open the labelling page for the agent benchmark: one answer at a time, each
    number right or wrong and the reasoning graded, blind to model and fact-check."""
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    app_path = project_root / "app" / "label_bench.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path)], cwd=project_root, check=True
    )


@app.command()
def curves(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Bootstrap the discount curve and fit implied forwards/dividends (Step 2).

    Not in the README's original CLI table — added because Step 2's outputs
    need to be independently runnable/inspectable, same as `ingest`.
    """
    from eqdrisk.marketdata.forward import run_forward_construction

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_forward_construction(cfg, asof)
    typer.echo(result.render())


@app.command()
def iv(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Extract implied vols with the quality filter chain (Step 3).

    Also not in the README's original CLI table, same reasoning as `curves`.
    """
    from eqdrisk.vol.implied import run_iv_extraction

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_iv_extraction(cfg, asof)
    typer.echo(result.render())


@app.command()
def calibrate(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    underlying: str = typer.Option(..., help="Underlying ticker"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Calibrate the volatility surface (SVI/SSVI + SABR comparison) for one underlying."""
    from eqdrisk.vol.surface import run_surface_calibration

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_surface_calibration(cfg, asof, underlyings=[underlying])
    typer.echo(result.render())


@app.command()
def price(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Price every quality-filtered quote off the calibrated surface: Black-76 price,
    full Greeks, and the sticky-strike/delta/local-vol total-delta comparison (Step 5).

    Not yet the README's portfolio-marking `price` (that needs Step 7's portfolio
    definition) — this is the per-quote pricing/Greeks layer Step 7 will consume.
    """
    from eqdrisk.pricing.engine import run_pricing

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_pricing(cfg, asof)
    typer.echo(result.render())


@app.command()
def portfolio(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Mark the portfolio (`configs/portfolio.yaml`) to model and aggregate Greeks
    by underlying, expiry bucket, and moneyness bucket (Step 7).

    Kept separate from `price` (Step 5's per-quote pricer) rather than overloading
    it with a `--portfolio` flag — they answer different questions.
    """
    from eqdrisk.portfolio.mark import mark_portfolio

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = mark_portfolio(cfg, asof, portfolio_path)
    typer.echo(result.render())


@app.command()
def quotenoise(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
    draws: int = typer.Option(30, help="Surface refits per underlying"),
) -> None:
    """Measure each MC exotic's mark noise from bid-ask: refit the surface to quotes
    moved inside their spreads, reprice on one fixed seed, store the SD. The P&L
    explain adds it to the Monte Carlo SE (planning/p008_noise_band_plan.md)."""
    from eqdrisk.portfolio.quote_noise import run_quote_noise

    cfg = BaseConfig.from_yaml(config)
    result = run_quote_noise(cfg, dt.date.fromisoformat(date), portfolio_path, n_draws=draws)
    typer.echo(result.render())


@app.command()
def varswap(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Fair variance-swap strike per calibrated expiry via Carr-Madan static
    replication, plus the wing-truncation error and VIX cross-check (Step 6.3).

    Not in the README's original CLI table, same reasoning as `curves`/`iv`.
    """
    from eqdrisk.pricing.varswap_engine import run_varswap

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_varswap(cfg, asof)
    typer.echo(result.render())


@app.command()
def riskfactors(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Evaluate the fixed (k, T) vol risk-factor grid against that day's
    calibrated surface (Step 8.1). The grid is fixed; the surface moves.

    Not in the README's original CLI table, same reasoning as `curves`/`iv`.
    """
    from eqdrisk.vol.risk_factors import run_risk_factor_grid

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_risk_factor_grid(cfg, asof)
    typer.echo(result.render())


@app.command()
def volpca(
    date: str = typer.Option(..., help="Use stored history up to this date, YYYY-MM-DD"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """PCA of daily implied-vol changes on the risk-factor grid, per underlying,
    with rolling-window stability of the loadings (Step 8.2).

    Not in the daily pipeline: it reads the whole stored history.
    """
    from eqdrisk.vol.pca import run_vol_pca

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_vol_pca(cfg, asof)
    typer.echo(result.render())


@app.command()
def historicalreplay(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Reprice today's portfolio under five named historical market episodes
    (Volmageddon, COVID crash, etc.), using REAL pulled spot and vol-index moves
    from each episode, mapped onto each surface by the 8.3 betas, beside the
    naive parallel VIX bump (Step 11.1). Not in the README's original CLI
    table, same reasoning as `curves`/`iv`/`riskfactors`.
    """
    from eqdrisk.stress.replay import run_historical_replay

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_historical_replay(cfg, asof, portfolio_path)
    typer.echo(result.render())


@app.command()
def hypotheticalgrid(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Reprice today's portfolio across a spot x vol shock ladder (7x6 grid)
    plus skew-steepening and term-structure-inversion scenarios (Step 11.2).
    Not in the README's original CLI table, same reasoning as `curves`/`iv`.
    """
    from eqdrisk.stress.hypothetical_grid import run_hypothetical_grid

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_hypothetical_grid(cfg, asof, portfolio_path)
    typer.echo(result.render())


@app.command()
def conditionalstress(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """SPX shocks of -5/-10/-20/-30% with the rest of the market moving as in past
    sell-offs, against the naive parallel-vol version (Step 11.3)."""
    from eqdrisk.stress.conditional import run_conditional_stress

    cfg = BaseConfig.from_yaml(config)
    typer.echo(run_conditional_stress(cfg, dt.date.fromisoformat(date), portfolio_path).render())


@app.command()
def reversestress(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """The most plausible 10-day market move losing $0.5M, $1M and $2M (Step 11.4)."""
    from eqdrisk.stress.reverse import run_reverse_stress

    cfg = BaseConfig.from_yaml(config)
    typer.echo(run_reverse_stress(cfg, dt.date.fromisoformat(date), portfolio_path).render())


@app.command()
def var(
    date: str = typer.Option(..., help="VaR date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Historical-simulation VaR and ES on the day's book (Step 9): 1-day and
    10-day, full revaluation against the Greeks (Taylor) method, ES 97.5% by
    factor group and liquidity horizon, plus the vol proxy's betas and its error
    in dollars (Step 8.3)."""
    from eqdrisk.risk.var import run_var

    cfg = BaseConfig.from_yaml(config)
    result = run_var(cfg, dt.date.fromisoformat(date), portfolio_path)
    typer.echo(result.render())


@app.command()
def varbackfill(
    start: str = typer.Option(..., help="First date, YYYY-MM-DD"),
    end: str = typer.Option(..., help="Last date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    force: bool = typer.Option(False, help="Recompute days that already have a VaR"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """1-day 99% VaR, full and Taylor, on each stored day in [start, end] without
    one: the VaR time series (Step 9)."""
    from eqdrisk.risk.var import run_var_backfill

    cfg = BaseConfig.from_yaml(config)
    results = run_var_backfill(
        cfg, dt.date.fromisoformat(start), dt.date.fromisoformat(end), portfolio_path, force
    )
    if not results:
        typer.echo("Nothing to backfill.")
    for result in results:
        typer.echo(result.render())


@app.command()
def explainpnl(
    day0: str = typer.Option(..., help="Prior date, YYYY-MM-DD"),
    day1: str = typer.Option(..., help="Current date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Decompose day0->day1's actual portfolio P&L into a time/rates-divs/spot/vol
    Greeks waterfall, reporting the residual at each step (Step 12).

    Takes two dates, unlike the README's original single-date `explain` stub —
    P&L is a difference between two real days, so a new, clearly-scoped command
    rather than overloading that signature, same reasoning as every other
    step's added command.
    """
    from eqdrisk.pricing.pnl_explain import run_pnl_explain

    cfg = BaseConfig.from_yaml(config)
    d0 = dt.date.fromisoformat(day0)
    d1 = dt.date.fromisoformat(day1)
    result = run_pnl_explain(cfg, d0, d1, portfolio_path)
    typer.echo(result.render())


@app.command()
def aiinvestigate(
    day0: str = typer.Option(..., help="Prior date, YYYY-MM-DD"),
    day1: str = typer.Option(..., help="Current date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Ask a local open-weight model (via Ollama, free, no API key, nothing leaves
    this machine) to investigate day0->day1's real P&L-explain output: a plain-
    English summary, a root-cause hypothesis, positions flagged for human review,
    and PROPOSED (never auto-applied) config/threshold changes. Genuinely agentic:
    the model can call a real what-if-reprice tool and read the model documentation
    itself, up to 3 tool-call rounds, before answering. Goes beyond the README's
    original 16-step plan, at the user's own request. Every output is labeled as
    an unverified AI hypothesis, not a conclusion.
    """
    from eqdrisk.agent.investigate import run_daily_investigation
    from eqdrisk.pricing.pnl_explain import run_pnl_explain

    cfg = BaseConfig.from_yaml(config)
    d0 = dt.date.fromisoformat(day0)
    d1 = dt.date.fromisoformat(day1)
    pnl_result = run_pnl_explain(cfg, d0, d1, portfolio_path)
    if pnl_result.skipped.get("_all_"):
        typer.echo(f"Cannot investigate: {pnl_result.skipped['_all_']}")
        raise typer.Exit(code=1)
    investigation = run_daily_investigation(cfg, pnl_result, portfolio_path)
    typer.echo(investigation.render())


@app.command()
def deephedge(
    date: str = typer.Option(..., help="Asof date, YYYY-MM-DD"),
    instrument: str = typer.Option(
        "", help="'vanilla', 'autocall', or 'barrier' (ignored with --all)"
    ),
    loss: str = typer.Option("", help="'variance', 'cvar', or 'cost' (ignored with --all)"),
    underlying: str = typer.Option(
        "", help="Underlying ticker (default: each instrument's own real underlying)"
    ),
    all_combinations: bool = typer.Option(
        False, "--all", help="Ignore --instrument/--loss and run all 9 combinations"
    ),
    seeds: int = typer.Option(3, help="Training seeds per combination (seeds 0..N-1)"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Train and evaluate a deep-hedging policy (README's 'beyond the 16
    steps' extension, Phases 4-5): a PyTorch hedging network trained against
    the real calibrated local-vol Monte Carlo simulator, compared out-of-
    sample against the existing Black-Scholes/MC-Greeks baseline. NOT part of
    the daily pipeline — this is a separate, additive research comparison,
    run on demand, never touching the pricing engine itself.
    """
    from eqdrisk.ml.run import INSTRUMENTS, LOSS_TYPES, run_deep_hedge

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    underlying_override = underlying or None

    combinations = (
        [(i, loss_type) for i in INSTRUMENTS for loss_type in LOSS_TYPES]
        if all_combinations
        else [(instrument, loss)]
    )
    for instrument_, loss_ in combinations:
        if instrument_ not in INSTRUMENTS or loss_ not in LOSS_TYPES:
            typer.echo(f"instrument must be one of {INSTRUMENTS}, loss one of {LOSS_TYPES}")
            raise typer.Exit(code=1)
        results = run_deep_hedge(
            cfg, asof, instrument_, loss_, underlying_override, seeds=range(seeds)
        )
        if results is None:
            typer.echo(f"No real market data available for {instrument_} on {asof}.")
            raise typer.Exit(code=1)
        typer.echo(f"Deep hedge: {instrument_}/{loss_} on {results[0].underlying}, {asof}")
        typer.echo(f"  baseline: {results[0].comparison.baseline}")
        for r in results:
            stop = "early stop" if r.stopped_early else "epoch cap"
            typer.echo(f"  seed {r.seed} ({r.epochs_run} epochs, {stop}): {r.comparison.learned}")


@app.command("deephedge-robustness")
def deephedge_robustness(
    date: str = typer.Option(..., help="Asof date the policies were trained on, YYYY-MM-DD"),
    history_years: int = typer.Option(20, help="Years of real price history to replay"),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Out-of-model test of the saved deep-hedging policies (Phase 7): scores
    every policy trained by `deephedge --all` on stressed simulators (vol +/-25%,
    crash jumps) and on real price history, against the same benchmark, with no
    retraining. Writes the `deep_hedge_robustness` curated table."""
    from eqdrisk.ml.robustness import run_robustness

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    df = run_robustness(cfg, asof, history_years=history_years)
    if df is None:
        typer.echo(f"No real market data available on {asof}.")
        raise typer.Exit(code=1)
    df["swings_vs_benchmark_pct"] = 100.0 * (1.0 - df["learned_std"] / df["baseline_std"])
    summary = (
        df.groupby(["instrument", "loss_type", "scenario"])["swings_vs_benchmark_pct"]
        .mean()
        .unstack("scenario")
        .round(1)
    )
    typer.echo(f"Swings reduction vs benchmark (%, mean of seeds), policies trained {asof}:")
    typer.echo(summary.to_string())


@app.command()
def backtest(
    start: str = typer.Option(..., help="Start date, YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date, YYYY-MM-DD"),
) -> None:
    """Backtest the VaR model (Kupiec, Christoffersen, traffic light, PLA)."""
    raise NotImplementedError("Step 10 not yet implemented")


@app.command()
def stress(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    scenarios: str = typer.Option(..., help="Path to stress config"),
) -> None:
    """Run historical, hypothetical, and conditional stress tests."""
    raise NotImplementedError("Step 11 not yet implemented")


@app.command()
def reverse(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    loss_target: float = typer.Option(..., help="Target loss, e.g. -5000000"),
) -> None:
    """Solve for the most plausible shock producing a target loss."""
    raise NotImplementedError("Step 11 not yet implemented")


@app.command()
def explain(date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD")) -> None:
    """Daily P&L explain with residual monitoring."""
    raise NotImplementedError("Step 12 not yet implemented")


@app.command()
def run(
    date: str = typer.Option(..., help="Snapshot date, YYYY-MM-DD"),
    portfolio_path: str = typer.Option(
        "configs/portfolio.yaml", "--portfolio", help="Path to portfolio config"
    ),
    config: str = typer.Option("configs/base.yaml", help="Path to base config"),
) -> None:
    """Run the full daily pipeline end to end (Step 16): ingest -> curves -> iv ->
    calibrate -> price -> varswap -> riskfactors -> portfolio -> explainpnl, writing a
    reproducibility manifest (git SHA, config/portfolio hashes, timestamps, library
    versions) alongside the run. Each stage's failure is reported independently rather
    than aborting the whole run. Exits non-zero if any stage failed, so cron/CI can
    detect a real failure.
    """
    from eqdrisk.pipeline import run_daily_pipeline

    cfg = BaseConfig.from_yaml(config)
    asof = dt.date.fromisoformat(date)
    result = run_daily_pipeline(cfg, asof, config, portfolio_path)
    typer.echo(result.render())
    if not result.all_ok:
        raise typer.Exit(code=1)


@app.command()
def dashboard() -> None:
    """Launch the Streamlit risk dashboard (Step 14).

    Runs `streamlit run app/dashboard.py` with the project root as the working
    directory, so the dashboard's own relative `configs/*.yaml` paths resolve
    the same way they do for every other CLI command here.
    """
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    app_path = project_root / "app" / "dashboard.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path)], cwd=project_root, check=True
    )


if __name__ == "__main__":
    app()
