# EQD Risk Engine — Model Documentation

**Document type:** model development document (SR 11-7 style)
**Model owner:** Nikhil Pandey
**Scope of this document:** Steps 1-14 of the engine as built and verified against real live
market data through 2026-09-05, plus Step 8.2 (vol surface PCA, added 2026-10-31 on the stored
history to 2026-10-30), Step 8.3 (vol proxy regression) and Step 9 (VaR and Expected Shortfall),
both added 2026-11-01, and Steps 11.3/11.4 (conditional and reverse stress, 2026-11-02). Step 10
(backtesting) is out of scope for this version — it is not yet built, for reasons given in
Section 4.

---

## 1. Purpose and scope

This model prices and risk-manages a small, fixed book of equity derivative positions (vanilla
options, variance swaps, barrier options, and a single-name autocallable note) across five
underlyings (SPX, AAPL, NVDA, JPM, XLE). It performs five functions:

1. Builds discount curves, forward curves, and implied dividend yields from real market data.
2. Extracts and quality-filters implied volatility from real option chains, then calibrates an
   arbitrage-checked (SVI/SSVI) volatility surface per underlying per day.
3. Prices the book's instruments off that surface (closed-form where available, Monte Carlo
   otherwise) and computes a full Greek set per position.
4. Decomposes day-over-day portfolio P&L into a Greeks-based waterfall and reports the residual —
   the model's own self-check on how complete its risk representation is.
5. Runs hypothetical, historical, conditional and reverse stress scenarios against the book
   (3.7).
6. Computes VaR and Expected Shortfall by historical simulation, by full revaluation and by a
   Greeks (Taylor) approximation, with each name's vol moves proxied from its published vol index
   (3.6).

**What this model does not do**, by design, not oversight: it does not backtest its VaR series.
That is blocked on insufficient real historical depth (about 250 days of VaR against the P&L that
followed) and is discussed in Section 4 rather than approximated with a token or vacuous version.

**Intended use:** this is a demonstration/portfolio project built to exercise the same design
decisions a real risk-desk quant would face, not a production trading system. It has no live
trading connectivity, uses free-tier market data (Section 5), and its "book" is a fixed, static
9-position configuration (`configs/portfolio.yaml`), not a live position feed.

---

## 2. Product coverage

| Type | Positions | Payoff |
|---|---|---|
| Vanilla option | P001-P005 | Standard European call/put, Black-76 forward-space pricing. |
| Variance swap | P006 | Pays the difference between realized variance and a fair strike fixed at inception; here always marked as a *fresh* swap struck at today's own fair strike, so its daily model P&L is exactly zero by construction (Section 3); VaR and stress scenarios hold it at the day's fair strike instead (3.6, 3.7). |
| Barrier option | P007 | Down-and-in put: activates a vanilla put only if the underlying trades below a barrier at any point up to expiry (continuously monitored, not discretely). |
| Autocallable note | P008 | Quarterly-observation reverse convertible: early redemption at par-plus-coupon if the underlying is at/above an autocall barrier on an observation date; a "memory" coupon if between a lower coupon barrier and the autocall barrier; otherwise no payment and the memory counter increments. At maturity, if never autocalled, the investor is short a European (maturity-only) down-and-in put struck at inception. |
| Equity (delta-one) | P009 | Underlying stock/index position, no optionality. |

The book (`configs/portfolio.yaml`) holds 9 live positions across SPX, AAPL, and NVDA. Two of the
original options have expired and settled (P005 on 2026-09-18, P004 on 2026-10-16) and were rolled
into the same trade at the next quarterly expiry (P010, P011; same side and size, strike at the old
option's moneyness on the first stored day, nearest listed strike). JPM and XLE are configured in
the universe but currently have zero real single-name option coverage (Section 5) and so cannot be
assigned positions yet.

**Position lifecycle (`portfolio/lifecycle.py`, since 2026-10-20).** Each position's status on a
date is recomputed from stored daily closes, so it is reproducible from data: vanilla options settle
in cash at the expiry close; the down-and-in barrier knocks in once a daily close since monitoring
start is at or below the barrier (daily closes approximate continuous monitoring) and is then priced
as the vanilla put it has become; the autocallable's past observations (fixed on the first close on
or after each date) decide redemption, coupons paid in cash, or coupon memory carried forward. A
settled position keeps its settled value with zero Greeks, so it adds no risk and no stress P&L, and
the P&L explain books its last move as settlement, not residual. Positions within a week of expiry
or an autocall observation are listed in the daily output. The autocallable is priced against its
own initial fixing (issued 2026-08-15, NVDA $225.16). Before this fix it was priced against each
day's spot, which re-issued the note at the money every day: its delta read about 2,700 NVDA shares
on 2026-10-19 instead of about 13,400. Variance swaps are not settled, because P006 is marked as a
fresh swap at its own fair strike each day and has no traded strike to settle against.

---

## 3. Methodology

### 3.1 Market data construction

Discount curves are bootstrapped from real SOFR/Treasury tenor points (`marketdata/curve.py`).
Forward curves (`marketdata/forward.py`) are **not** the textbook closed-form
$F(0,T) = S_0 e^{(r-q)T}$ — dividends are not perfectly observable from a free-tier feed, so
$F(0,T)$ is instead solved via a put-call-parity regression against the day's own option chain,
jointly fitting an implied forward and an implied continuous dividend yield per expiry, with the
regression's own $R^2$ and basis-point fit error stored as first-class quality metrics
(`FORWARD_SCHEMA`). A stricter "is this forward good enough to compute moneyness with" gate
(`is_reliable_forward`, $R^2 \geq 0.995$, $|\text{bp diff}| \leq 150$) is deliberately more
permissive than the acceptance bar used to flag a forward as suspicious in the first place — the
two questions ("is this fit good" and "is this fit good *enough to use*") are answered separately
and documented as such, not conflated.

Single names (NVDA, AAPL, JPM, XLE) list American options, whose put-call parity drifts from the
European relation with maturity, so their forwards are fitted with the discount factor fixed at the
rates curve's and judged by how tightly the strikes agree (dispersion at most 100bp of the forward)
rather than by the parity-implied discount factor; SPX keeps the two-parameter fit. The same
reliability rule decides both which expiries the vol surface uses and which forwards the pricing
forward curve is built from. A single-name expiry with clean out-of-the-money quotes but too few
strikes with both legs clean for a fit takes its forward from that day's forward curve (flagged
`implied_vols.forward_source = "curve"`). Beyond the last reliable expiry the forward curve
continues at the carry measured over its last 0.25y, not flat.

The American bias was measured on 2026-11-18, over 154 NVDA expiry-days from 0.5y. On 98% of them,
the forward each strike implies, $(C-P)/DF + K$, falls as the strike rises. The median slope is
-175bp per 100% of moneyness: -136bp at 0.5-1y, -188bp at 1-1.5y and -361bp at 1.5-2.5y. Above
spot the put is in the money, and its early-exercise premium is what this slope shows. The fitted
forward is a spread-weighted mean over whichever strikes pass that day, so it moves with the strike
mix. Against the at-the-money intercept of a line through the strikes it sits +6.6bp ± 9.7bp
higher. The same expiry's fitted log forward-over-spot moves 16.7bp a day RMS on consecutive days.
That is 9.8bp at 0.5-1y and 32.0bp at 1.5-2.5y, against about 9bp from real rate moves. The
at-the-money intercept brings 16.7bp down to 12.8bp, so the strike mix accounts for part of the
noise, not most of it. This noise reaches the long-dated single-name vols and the NVDA
autocallable's mark (Section 4).

A marked carry was then tried. Every single-name expiry from 0.5y took one held q: the median of
the last 10 days' at-the-money fits, applied before IV inversion, so that the surface and the
pricing shared one forward. It was measured on a rebuild of all 37 explain pairs, against a pass
rule set in advance, and rejected (2026-11-18). P008's mark barely moved (median 0.06%) and the
book's spot-step residual fell 32%. But P008's total residual rose 9% ($6,000 to $6,529 RMS),
days over 5bp went from 20 to 25, and the vol step did not shrink: holding q moved the forward
noise into the long-dated vols. The held q also lagged a real move, NVDA's implied q rising from
about 10bp to 66bp over November. Two more NVDA days fell back to SSVI from tiny calendar
crossings between two long expiries 0.1y apart. The forward and the vol surface move together,
and P008's price changes little. The weak part is how the explain splits that change between
its spot and vol steps, not the market inputs.

For SPX the forward fit counts a quote if its contract traded at any point in that day's session;
the vol stage, and the single names' fits, keep the 30-minute last-trade rule. Long-dated index
options rarely trade in the last half hour, and the fit needs the call and the put at the same
strike, so under the 30-minute rule the longest reliable SPX forward had a median of 0.48y across
33 stored days (0.12y on the worst day), and the surface's long end existed only through stale
fill. With the session rule it is 2.3y (1.18y worst), with no added scatter in the fitted carry.
Contracts with no trade that day stay excluded: every junk quote found (for example a call last
traded months earlier, $337 away from parity on a $4.80 spread) was on such a contract.

**Consequence for downstream steps:** because the forward is a jointly-fitted regression output,
not a closed-form function of $(S_0, r, q)$, it cannot be decomposed *after the fact* into a rate
piece, a dividend piece, and a spot piece. This directly shapes the P&L explain waterfall (3.5) and
is documented as a limitation in Section 4, not hidden.

### 3.2 Surface parameterization, calibration objective, and arbitrage constraints

Each expiry's raw implied-vol slice (Section 5) is fit to raw SVI:

$$w(k) = a + b\left(\rho(k-m) + \sqrt{(k-m)^2+\sigma^2}\right)$$

using Zeliade's quasi-explicit method: for fixed $(m,\sigma)$ the problem is linear in $(a, b\rho,
b)$, solved by weighted least squares, with only the 2-D $(m,\sigma)$ outer problem solved by
Nelder-Mead. **Documented simplification:** the inner linear solve is unconstrained OLS followed by
a projection onto the feasible region ($b \geq 0$, $|\rho| < 1$, non-negative ATM variance), not a
constrained QP solved directly as in the original Zeliade paper — adequate for the sparse,
already-quality-filtered slices this model fits, flagged as needing revisiting for larger or
noisier slices.

Every per-expiry SVI fit is checked against Durrleman's butterfly condition $g(k) \geq 0$ (no
static butterfly arbitrage) and, jointly across expiries, against the calendar-arbitrage condition
that total variance $w(k,T)$ must be non-decreasing in $T$ at fixed $k$. **If the calendar
condition is violated, the entire day's surface for that underlying falls back to SSVI**
(Gatheral-Jacquier power-law, $\phi(\theta) = \eta\theta^{-1/2}$, a single shared $(\rho,\eta)$
across all expiries with the sufficient no-arbitrage condition $\eta(1+|\rho|) \leq 2$ enforced as
a hard constraint) — arbitrage-free *by construction* rather than checked after the fact. This is
not a hypothetical fallback path: it fired for real on SPX on 2026-09-04 (all 14 expiries,
confirmed via direct query of the persisted `vol_surface` table), while AAPL and NVDA's SVI fits on
the same day needed no fallback. Rechecked on 2026-11-21 against the stored implied vols as rebuilt
since then (40 SPX expiries that day): the slices do not cross anywhere they are quoted, so the
crossing behind that fallback lay in the margin beyond the last quotes (see below). **A less obvious tuning issue was also caught and fixed by
testing, not assumed correct:** the constrained SLSQP solver used for one intermediate refit
approach was incompatible with a clipped inner linear solve (see project decision log,
2026-08-21) — the two were interacting to silently ignore the constraint in some cases before the
mismatch was found and fixed.

**Measured later (2026-11-20): the fallback fires far more often than intended.** The calendar check
compares slices on their quoted strike ranges widened by a 0.05 log-moneyness margin, at a 1e-8
total-variance tolerance, and one crossing anywhere refits the whole surface. Over the stored
history, SPX fell back to SSVI on every one of its 49 days, NVDA on 28 of 55 and AAPL on 19 of 55. For 98% of
NVDA's crossings the worst point sat in the margin, beyond the last quote. Most crossings were
between short expiries about 5 days apart. On quoted strikes only, NVDA crossed on 8 days and AAPL
on 7, by a median 0.7 and 1.3 vol points. The cost is fit quality: SSVI's slice RMSE was a median
1.6 vol points on SPX and 1.5 on NVDA, against 0.3 for NVDA's SVI days. The NVDA autocallable's
explain residual was also larger when the model switched: about $7,900 RMS on the 17 of 37 day pairs
where it switched between the two days, against about $3,600 on the 20 where it did not.

A fix was then tested and rejected (2026-11-21). It checked crossings only on quoted strikes, and
refit the thinner slice of a crossing pair under a no-crossing constraint, with whole-surface SSVI kept
as the last resort. Over the stored history the fits improved sharply. SSVI days fell from 49 to 11 on SPX, 28
to 0 on NVDA and 19 to 1 on AAPL, and the median worst-slice RMSE fell from 4.18 to 0.62 vol points
on SPX and from 6.59 to 1.01 on NVDA. The explain got worse, though, on a rebuild of all 37 pairs.
The NVDA autocallable's residual rose from $6,000 to $6,616 RMS, book days over 5bp rose from 20
to 24, and the SPX positions' combined residual rose from $160 to $462 RMS. The day pairs that had switched kept
their large residuals now that both days were SVI ($9,352 to $10,073 RMS on SVI-to-SSVI pairs).
So the switch marked days with messy long-dated quotes rather than causing the residual. Days that
had been SSVI on both sides got worse ($3,107 to $4,799): a smooth two-parameter surface moves less
from day to day than slices fitted one at a time, and the explain depends on day-to-day stability
more than on the closest fit to each day's quotes.

### 3.3 Pricing models per product, with rationale

| Product | Model | Rationale |
|---|---|---|
| Vanilla option | Closed-form Black-76 | Exact, fast, matches the exchange-quoted convention this book is calibrated against; validated to $10^{-8}$ against QuantLib (Section 7). |
| Variance swap | Carr-Madan static replication off the calibrated smile (log-contract decomposition into an OTM put/call strip) | Model-independent within the no-arbitrage assumptions of the replication itself; avoids needing a separate stochastic-vol model just to price a variance product. |
| Barrier option | Reiner-Rubinstein closed form (flat-vol assumption) for validation, but the position is actually marked off a **local-vol Monte Carlo** engine with a Brownian-bridge continuity correction | The closed form assumes constant vol, which this project's own calibrated surface contradicts; MC under the *calibrated* local-vol surface is the position's actual mark, with the closed form used only as an independent correctness check under its own (flat-vol) assumptions. |
| Autocallable note | Local-vol Monte Carlo on a time grid containing every observation date exactly; common-random-number (CRN) bump-and-reval Greeks with 5% spot / 3 vol-point bumps and a one-day-revaluation theta; a standard error from 16 independently scrambled sub-runs | No useful closed form exists for this path-dependent, multi-barrier payoff; CRN is not optional here — independently reseeded bump-and-reval Greeks on a path-dependent payoff are pure noise, not an approximation with a known error, because the discrete autocall/coupon/put decisions themselves change under different random draws. |

**Local volatility** (Dupire) is stripped from the *calibrated* SVI/SSVI surface, not the raw noisy
market points, using a smoothing-spline (with PCHIP fallback) $T$-derivative to avoid amplifying
calibration noise into the local-vol surface (a documented, tested fix — the naive finite-difference
$\partial_T w$ was measurably noisy on real data before this was in place). The spline's smoothness
is fixed (`T_SMOOTHING_LAM`) rather than chosen by cross-validation per point, which was found to
create day-to-day local-vol noise of 1.7-2.4 vol points at 2 years (Section 4). Beyond the last
calibrated expiry each strike keeps its last implied vol (total variance keeps growing at the last
expiry's average rate). Wing extrapolation is capped at Step 3's own extreme-log-moneyness quality
threshold, not extrapolated indefinitely. The Monte Carlo exotics' grid is built only from expiries
at least a month out (`LOCAL_VOL_MIN_PILLAR_T`): NVDA's weekly expiries are fitted with 5-15
vol-point errors, and through the grid's first rows their day-to-day swings moved the autocallable
by $30-50K on days when implied vols barely moved. Below the first kept expiry local vol is flat at
that expiry's average variance, so the market's variance to it is kept and only the vol shape
inside the first month is given up. This also removes a degenerate first grid row: at very short
maturities the fixed-strength spline of total variance dipped below zero on 25 of 36 stored days.
Vanillas and variance swaps price off the full surface.

**SVI wings past the quotes.** Every use of a fitted slice (vanilla marks, local vol, the
dashboard and site smiles) reads it through one function, which stores each slice's quoted
log-moneyness range (`k_min`, `k_max`) and checks the fitted wing. A raw-SVI wing is kept as fitted
only if its kink lies inside the quotes and its slopes respect Lee's moment bound,
$b(1+|\rho|) \le 2$. Otherwise, past the last quote, total variance continues in a straight line
from the edge, with the edge slope clipped to $[0, 2]$ (it never slopes back down). Inside the
quotes nothing changes, and the fitted parameters are identical. The cause was AAPL weeklies, quoted
only to about $k=-0.10$: on 2026-10-09 the 10-23 slice put its kink outside the quotes with a wing
slope of 17.7 (657% vol at $k=-0.34$), and the term-structure spline carried it to 426% vol for
P004, a short call 34% in the money a week from expiry. That overvalued it by $14.4K, with a delta
of -404 instead of -500. Out of sample (dropping each slice's outermost quotes and refitting, 2,887
slices), the guarded wing missed the dropped quotes by a median 2.30 vol points (mean 4.04, 2.2%
off by more than 20 points), against 2.32 (mean 6.95, 3.7%) for the raw wing. A flat vol past the
quotes (median 9.6) and forcing Lee's bound into the fit (mean 17.8) were measured and rejected.

Monte Carlo paths use Sobol quasi-random sequences with a classic power-of-two Brownian bridge path
construction (Glasserman), numba-JIT-compiled for the inner Euler step. Barrier positions use a
Brownian-bridge continuity correction for the discretely-simulated barrier crossing probability,
since naive discrete monitoring measurably underprices a knock-in (confirmed: >25 standard errors
of bias at a coarse 16-step monitoring grid on real parameters, cut to ~0.1 SE at the *same* step
count once the correction is applied — see Section 7).

### 3.4 Risk factor definition (Step 8.1)

The only risk-factor representation currently built is a **fixed vol grid**: total implied variance
$w(k,T)$ evaluated at a fixed $(k,T)$ grid from each day's calibrated surface, requiring no forward
curve at all (a deliberately simpler, more robust representation than a moneyness grid that would
depend on that day's own forward). Each name's grid moves are also modelled on its own published
vol index (8.3, part of 3.6).

**PCA of daily vol moves (Step 8.2, `vol/pca.py`).** Run per name over all stored days, on daily
changes in implied vol (vol points, $\sigma = \sqrt{w/T}$) between consecutive trading days only,
at grid nodes inside the quoted strikes of both bracketing expiries on at least 80% of days. Vol
points rather than $\Delta w$, because $\Delta w$ scales with $T$ and put almost all of PC1 on the 2y
row; quoted nodes only, because extrapolated nodes move with the SVI fit, not the market, and with
them SPX's PC2 sat on never-quoted upside strikes. On the history to 2026-10-30 (29-32 changes per
name) PC1-3 explain 99.4% (SPX, 13 nodes), 92.5% (AAPL, 15) and 95.5% (NVDA, 28). PC1 is a
same-sign level move, 3-4 times larger at 1m than at 1y, and stable across every 20-day window
(|cos| >= 0.94). PC2 and PC3 are not: PC2's lowest window match is 0.61-0.72 for SPX and AAPL, and
AAPL's PC3 and PC4 swap between windows. These components are a measured description of how the
surfaces move; VaR's vol model is the index regression in 3.6, whose betas have PC1's shape.

### 3.5 P&L explain methodology

Given two real, already-observed market states (day 0 and day 1), the book's P&L is decomposed
into a **fixed-order** Greeks-based waterfall: **time → rates/divs → spot → vol**. Four
intermediate market states are constructed by mixing fields from the two real loaded states in
that order; at each step, the *actual* P&L (a full reprice, exact) is compared against an
*explained* P&L (that step's Greeks, evaluated at the state at the *start* of the step, times that
step's own driving-variable change), and the residual (actual minus explained) is reported per
step and per position.

**A structural, not incidental, property of this design:** because rates/divs (3.1) can only move
the discount curve — not the forward, which is a jointly-fitted quantity that embeds that day's own
carry — the "rates/divs" step's explained P&L is rho-only, and any real carry P&L shows up inside
the *spot* step instead. Because Greeks are evaluated at the *start* of each step rather than at a
single global base state, cross-terms like vanna (spot-vol interaction) are implicitly absorbed
into whichever step comes *later* in the fixed order — the vol step's vega is evaluated *after* the
spot step has already moved the underlying, so it already reflects part of what a separate vanna
term would otherwise capture. This is a real, demonstrated consequence of the ordering convention,
not an approximation error to be minimized (Section 4 discusses where it still falls short).

**Smile dynamics: the spot step uses sticky-moneyness Greeks (since 2026-10-21).** The spot step's
intermediate state rebuilds the vol surface around the new spot and forward from the same smile in
log-moneyness, so vol moves with moneyness (sticky moneyness). The conventional Greeks bump spot
with vol held fixed by strike (sticky strike). On a skewed underlying the two value a spot move
differently, and that difference used to land in the residual. Every option mark now carries both
pairs: `delta`/`gamma` (sticky strike, the conventional Black-Scholes figures for vanillas) and
`delta_sm`/`gamma_sm` (sticky moneyness: for vanillas a closed-form reprice at +-1% spot with the
forward and log-moneyness moving together; for the Monte Carlo exotics two extra repricings with the
local-vol grid's spot axis scaled by the bump). The explain uses the sticky-moneyness pair. A
revaluation ladder (repricing on a grid of spot and vol moves) was measured as the alternative and
rejected: on P008 over 23 day pairs it gave 21.0bp mean spot-step residual with a sticky-strike grid
and 7.3bp with a sticky-moneyness grid, against 7.1bp for sticky-moneyness Greeks, so the gain is
the convention, not the ladder.

**Noise band: Monte Carlo error plus quote noise (2026-11-22 to 2026-11-25; Monte Carlo error alone
again since, see below).** A residual is an alert only when it exceeds the 5bp threshold by more
than 2 standard deviations of noise, and is inconclusive when that band alone is wider than the
threshold. For these four days the noise had two independent parts, added in quadrature. The first is the Monte Carlo standard error from 16 scrambled sub-runs. The second is
quote noise (`portfolio/quote_noise.py`, daily `quotenoise` step): an option quote pins the price
only to within its bid-ask spread, so each day every OK implied vol is moved uniformly inside its
half-spread in vol ((ask - bid) / 2 / vega), the name's whole surface is refit with the production
calibration, the local-vol grid is rebuilt, and each Monte Carlo exotic is repriced on one fixed
seed, so path noise cancels between draws. The SD over 30 such refits is that day's quote noise; the
residual carries both days' marks, so the explain uses sqrt(day0^2 + day1^2). The band is measured
from quotes only and never fitted to residuals. On the 37 stored pairs (rebuilt 2026-11-22 with
residuals reproduced exactly):

| | Monte Carlo SE only | plus quote noise |
|---|---|---|
| P008 noise RMS | $1,797 | $3,940 (quote noise alone $3,506) |
| P008 RMS z-score | 6.26 | 2.03 |
| P008 days more than 2 SD out | 51% | 35% (pure noise would give about 5%) |
| book days alert / inconclusive / ok | 16 / 9 / 12 | 5 / 32 / 0 |

Two conclusions. Bid-ask noise is about 43% of P008's residual variance, which is why three fixes to
its inputs (Section 4) could not remove it; the rest is a real residual beyond noise. And the 5bp
threshold ($2,119 on a $4.2M NAV) is tighter than P008 can be marked: its quote noise alone ranges
$330-6,430 a day (half-spreads about 0.3 vol points in October, about 1.0 in November), so no day
can now read as clean, and the five surviving alerts (largest 57bp on 2026-11-12) are the days to
investigate. The SPX barrier (P007), now nearly worthless, carries $1-3 of quote noise.

**What the five alert days are (2026-11-25).** Each alert day, and five non-alert control days with
similar NVDA moves, was rebuilt for P008 on the production seeds (stored residual reproduced
exactly) with two extra full repricings that split each step into parts:
- **Spot step:** pure spot (day0's forward curve shifted to day1's spot) plus the carry change
  (day1's forward curve against that shifted curve).
- **Vol step:** the level (day0's smile shifted in total variance to day1's ATM term structure)
  plus the shape (skew and curvature).

The Greeks that exist work. The level part is explained by the band vegas to within about $2K on
every day, and pure spot by the sticky-moneyness delta and gamma, except on the -12% day (-$14.3K).
The residual sits in the two moves no Greek covers, NVDA's implied carry and its smile shape:

| | alert days (5) | control days (5) |
|---|---|---|
| RMS residual | $11,903 | $6,839 |
| RMS carry part | $4,703 | $7,215 |
| RMS shape part | $9,943 | $8,730 |
| RMS residual without carry and shape | $1,138 | $7,573 (one -12% day: -$15.5K) |

The two parts are just as large on the control days, and they tend to offset (correlation -0.38).
**The alert days are not a different mechanism; they are the days the carry and shape moves did not
cancel.** It follows that explaining only one of the two would move the residual to other days, not
remove it: without carry, the 10-14 control day would go from -$2.1K to -$10.9K. Refitting day1 with
day0's model family (three alert days switched between SVI and SSVI) changed the residual in both
directions, so the model switch is not the cause.

**Carry and smile shape are explained by revaluation (since 2026-11-25).** For the Monte Carlo
exotics (barrier, autocall) the explain prices two more states. In the spot step, a mid state has
day1's spot and curve, day0's surface, and day0's forward curve moved by ln(S1/S0), so the carry is
held: the sticky-moneyness Greeks explain the move to it, and the rest of the spot step (the carry
change) is the revaluation from that state to state 3. In the vol step, a mid state re-levels day0's
surface: each pillar is shifted in total variance by the change in the T-smoothed ATM total
variance, so the smile keeps day0's shape at day1's ATM level (an SSVI slice is first rewritten as
the identical raw SVI slice). The band vegas explain the move to it, and the revaluation from it to
day1 is the shape change. Both revaluations count as explained, and they are stored apart from the
Greek predictions (`reval_pnl` per step, `carry_pnl` and `shape_pnl` per position) so no report
mistakes them for Greeks. Rebuilt on all 37 pairs (stored history backed up first):

| | before | with carry and shape lines |
|---|---|---|
| P008 RMS residual | $6,000 | $3,282 |
| P008 mean absolute residual | $4,286 | $2,043 |
| P008 RMS z-score, Monte Carlo SE only | 6.26 | 1.97 |
| P008 RMS z-score, plus quote noise | 2.03 | 0.90 |
| book mean absolute residual | 10.8bp | 5.1bp (median 3.4bp) |
| book RMS residual | 15.7bp | 8.2bp |

**The noise band is Monte Carlo error alone again (user decision 2026-11-26).** Refitting to quotes
moved inside their spreads changes a surface's implied carry and smile shape, not only its level,
so much of the bid-ask noise now lands in the revaluation lines, on the explained side. The sign is
the band itself: kept in it, the quote noise put every day but one inside it (0 alert, 36
inconclusive, 1 clear) with an RMS z of 0.90, a band wider than what is left. How much quote noise remains in the residual is not measured, so it is left out of the band
rather than guessed at, and the measured quote noise is printed beside each residual
(`not in the alert band`). With Monte Carlo error alone: 1 day alerts (2026-10-08, -10.3bp against
a 5.2bp band), 15 are inconclusive and 21 are clear. The RMS z of 1.97 means the residual is still
about twice its Monte Carlo error: a real, smaller gap remains, and part of it is likely the quote
noise left out of the band. One consequence of the rule as it stands: a residual over 5bp with a
narrow band that does not clear the threshold by 2 SE (2026-11-06, -8.4bp, band 4.1bp) reads as
clear, not inconclusive.

### 3.6 VaR and Expected Shortfall (Steps 8.3 and 9, `risk/proxy.py`, `risk/var.py`)

**Scenarios.** Historical simulation: each scenario is one past trading day (or overlapping 10-day
period), applied instantaneously to the VaR date's market. Primary window 500 trading days, also
250 and 1,000. Spot: each name's own relative change. Rates and dividends: held at the VaR date's
values.

**Vol moves through a proxy (8.3).** Calibrated surfaces exist only for the days the pipeline has
run, not for the window. Each name's daily vol-point change at each grid node is regressed on the
daily change in its own vol index over the stored days up to the VaR date (no look-ahead): SPX on
VIX, AAPL on VXAPL, NVDA on VXN (Nasdaq-100; NVDA has no index). Nodes and changes follow 8.2's
rules (inside quoted strikes on 80% of days, consecutive trading days, vol points); at least 20
changes are required, otherwise VaR is not computed. In a scenario the index's relative change is
rescaled to the VaR date's level, multiplied by each node's beta, and added to that date's implied
vol at the node; between nodes the move is interpolated, beyond them held flat from the nearest
quoted node. The intercept is not applied (it is the sample's average daily drift). The median node
R² is 0.65 (SPX), 0.37 (AAPL) and 0.31 (NVDA) on the history to 2026-10-29, highest at short-dated
ATM and falling into the wings and long maturities.

**Applying the move.** As a total-variance multiplier $((\sigma + \Delta\sigma)/\sigma)^2$ per
node (vol floored at 1 point), through the same shock path as the stress tests: vanillas and the
variance swap re-read the shocked surface; the Monte Carlo exotics rescale their local-vol grid by
the multiplier (the approximation in Section 4, small for moves of a few vol points) and, under a
spot move, re-anchor it at the shocked spot (sticky moneyness, as the vanillas and the P&L explain).

**Two methods.** Full revaluation reprices every position; Monte Carlo exotics price-only at
32,768 paths, one seed for the base and every scenario. The Taylor method uses the day's marked
sticky-moneyness delta and gamma, vega, vanna and volga, with the vol move read ATM at each
position's `vol_times` (the P&L explain's convention). Carry is excluded from both. The variance
swap is marked daily as a fresh swap with zero P&L; in VaR it is struck at the VaR date's fair
strike, scenario P&L $N_{vega}(K_{new}^2 - K^2)/(2K)$.

**Measures.** With $n$ scenarios and confidence $c$, VaR is the $k$-th worst P&L,
$k = \lfloor n(1-c) \rfloor$, and ES the average of the $k$ worst. 10-day figures from overlapping
10-day moves, and as $\sqrt{10}$ times 1-day for comparison. ES at 97.5% on 10-day moves by factor
set (spot only, vol only, single-name vol only) and by the README's liquidity-horizon cascade (10
days for everything, 20 for single-name vol, 60 for the exotics' vol).

**Results (2026-10-29 book, 500 days).** 1-day 99% VaR $361,884 full, $269,142 Taylor; without the
variance swap $231,507 and $234,798. The Taylor shortfall is the swap: its Taylor P&L is 74% of its
full P&L on average, because ATM vega misses the larger downside move of the smile. 10-day 99% VaR
$752,244 from overlapping moves against $1,144,377 by $\sqrt{10}$ scaling. 10-day 97.5% ES
$711,649, $736,937 after the liquidity-horizon cascade. 500 full revaluations in 48.7 s.

### 3.7 Stress testing (Step 11, `stress/`)

**Variance swap.** Since 2026-11-02 every stress test counts it as VaR does (struck at the day's
fair strike); the stored tables carry its part separately (`varswap_pnl`).

**Historical replay (11.1).** Each episode's real spot move per name and its own vol index's real
relative move (VIX, VXAPL, VXN) between the closes nearest the episode's boundary dates; the index
move is rescaled to today's level and mapped onto every node by the 8.3 betas, as in VaR. Since
2026-11-03; before, every node was scaled by VIX's relative move, which is kept as the `naive`
variant. Both run through the same revaluation as VaR (32,768 paths, common random numbers). On
the 2026-10-29 book, COVID crash: +$17.60M proxy against +$126.18M naive; without the swap -$1.28M
against -$2.53M. The swap's gain is credible under the proxy (fair strike 16.9 to 53.3 on a
seven-week swap, March 2020 VIX 61.6) and not under the naive bump (to 133). Without the swap,
naive overstates the loss by 38-262% across the episodes, mostly through the autocallable's
long-dated vol.

**Hypothetical grid (11.2).** A spot ladder crossed with a parallel relative vol bump on every
surface: a defined what-if, not a claim about history. With the swap counted, its vol-up cells are
dominated by the swap; without it the worst cell is -$1.28M (2026-10-29 book).

**Conditional stress (11.3).** SPX shocks of -5/-10/-20/-30%. Each other factor's 10-day log move
(AAPL, NVDA, VIX, VXAPL, VXN) is regressed with an intercept on SPX's over the worst 10% of SPX
10-day moves since 2010-06-01 (412 periods); each vol index is mapped onto the surface by the 8.3
betas. 10-day moves because daily fits extrapolate badly to -20% (the worst day in 1,000 is -6%);
sell-offs only because vol reacts more in them. Episode check of the fit: COVID VIX +364% fitted
against +328% actual; 2022 +206% against +102%; April 2025 +129% against +243%. Compared with the
naive version (11.1's convention), and with a variant whose node betas beyond 1m are scaled to the
crash-regime term structure (3-month VIX 0.75 points per VIX point in sell-offs, 0.57 in the betas).
At SPX -20%, without the swap: -$806K conditional, -$1,411K naive, -$830K with the long-end scaling.

**Reverse stress (11.4).** Minimise the squared Mahalanobis distance of the 10-day log moves of
SPX, AAPL, NVDA, VIX, VXAPL, VXN (covariance over all 10-day periods since 2010, zero mean) subject
to a full-revaluation loss of $0.5M, $1M or $2M; SLSQP from three starting directions, vol-index
levels bounded by their 2010-2026 range. Converged = the distance stopped improving (SLSQP's own
test fails on the ~$1K Monte Carlo noise in the constraint); the final point is scaled along its
direction to lose exactly the target. On the 2026-10-29 book every solution is a vol collapse
(d = 1.39, 3.21, 6.97), the larger ones with an NVDA-specific fall.

---

## 4. Assumptions and limitations

This section is written to be read first, per the model's own operating principle: a limitations
section that says "the model works well" is worth less than one that says exactly where and why it
does not.

**The daily P&L explain still leaves a material residual on the Monte Carlo exotics, and its
history shows how easily a residual is misdiagnosed.** The clearest evidence in this project is the
incident documented in `docs/incidents/2026-09-01_p008_autocallable_vega_residual.md`: on the first
real day-over-day explain run, a $178k residual (on a ~$4.16M book) was almost all in P008, the
NVDA autocallable. It was first blamed on the note's vega-only Greek set; adding vanna and volga
appeared to help by about 13%. Both conclusions came from single Monte Carlo runs and did not
survive testing on six weeks of history. The residual actually came from (1) Monte Carlo noise in
the note's bump-and-reval Greeks (a single-run spread of about +-$116k on a big-move day; gamma,
vanna and volga essentially noise), (2) long-dated forwards and vol-surface coverage changing day
to day, (3) extrapolation past the last expiry that assumed zero future vol and carry,
(4) local-vol smoothing re-chosen at every grid point every day, (5) observation dates
simulated up to 5.5 days off, and (6) barriers measured against each day's spot instead of the
note's initial fixing (Section 2, position lifecycle), (7) Greeks that held vol fixed by strike
while the explain moved it with moneyness (Section 3.5), and (8) weekly expiries whose fitting
noise moved the note's local-vol model (Section 3.3). Each was measured and fixed (follow-up section
of the incident report). On the 16 comparable day pairs the mean absolute residual fell from 105bp
to 11bp of NAV. Fitting SPX forwards from any trade in the session (Section 3.1) then removed the
SPX options' artificial residuals: P003 and P007 fell from $758 and $334 to $87 and $39 a day on
average. Guarding SVI wings past the last quote (Section 3.3) then removed the near-expiry AAPL
call's: P004's summed absolute residual over 27 pairs fell from $37.6K to $2.0K. On the 16
comparable pairs the residual was then 9.5bp; over all 28 stored pairs it was 8.6bp (median 6.8bp,
worst 25bp), and the sum of each position's absolute residual 10.4bp (1.9bp without P008).
Explaining the exotics' carry and smile shape by revaluation (Section 3.5, 2026-11-25) took the 16
comparable pairs to 3.3bp and all 37 stored pairs to 5.1bp (median 3.4bp), with the sum of each
position's absolute residual at 6.1bp (1.0bp without P008).

**The autocallable's vol step is explained by time band since 2026-11-12.** Until then it was one
vega times the plain average of the ATM vol moves at the note's eight observation dates. When the
first observation came within days (2026-11-15), its short-dated vol could cancel or swamp the
long end, where the vega sits: on 2026-11-11 the 4-day point fell 2.3 vol points while the long
end rose 0.4-0.7, the average was about zero, and the explain said +414 against an actual
-24,312 (repriced: the long end alone -20,142, the short end -807); on 11-12, after a 13% gap down,
the short end spiked and the explain said -59,964 against -8,411. P008's vega is now priced per
band (0-0.25, 0.25-1, 1-2, 2+ years: the local-vol grid bumped on that band's rows only, same
paths), and each band's vega is multiplied by the day's move in the ATM forward vol over that band.
The bands sum to the total vega within 2% on every stored pair. On all 35 pairs the vol-step
residual RMS fell from $18.4K to $6.5K (worst day $80.3K to $19.2K); on the quieter 23 pairs to
2026-10-21 it is about even ($5.2K to $5.0K), and the whole gain is the November days. That is
consistent with October, when implied-vol tent buckets were measured on 24 quiet pairs, before the
1-month local-vol pillar cutoff, and did not help (25.8bp against 23.0bp), so they were not built
then. A parallel vol ladder did not help either. Cost: one more state's worth of band repricing,
P008's vol-step mark 5.9s to 8.4s. P007 keeps the single move (one maturity, residual about 0.1bp).

**The rates step uses each evening's own curve and the exotics' rho since 2026-11-13.** Two gaps,
found when a rebuild of the stored explain changed the rates step on 7 recent pairs. First, the
curve: FRED posts each day's Treasury yields a day or two late, so at 16:30 both days of a pair
usually took the same older curve and the daily rates step was exactly zero (5 of the 7 daily runs
from 10-29 to 11-11), while a later rerun saw the real curves and gave different numbers; a move
published late (2-year +17bp on 11-10) fell in no daily pair. The Treasury's own CSV, which FRED
copies (equal on all 490 points compared), has the curve the same evening, and is now the source
(Section 5, `docs/AUTOMATION.md`). Second, when the curve did move, the step was nearly all
residual (11-09 to 11-11: actual -7,566, explained -5), because only the vanillas had a rho. Both
MC exotics use one flat rate for drift and discounting with the dividend yield backed out of the
fixed forward, so in this step, where only the discount curve moves, every simulated path stays
where it was and only the discounting changes. Rho with the forward held, the vanillas'
convention, is then exact for the barrier (-T x price, one payment at T) and a two-reprice
central difference for the autocallable (r and q moved together). On the 34 stored pairs whose
curve moved, the rates-step residual RMS fell from $2,090 to $2 (none worse), at no measurable
cost (88s a pair against 92s). The book total moved less, $7.2K to $6.9K RMS, because rates were
a small part of it: what remains in November is P008's spot and vol steps through the NVDA
sell-off, with the note near its coupon barrier.

**The vanillas' spot step reads the forward, not the close, since 2026-11-14.** The 11-13 run
alerted on P002 (long SPX Dec-26 6000 calls, deep in the money) at -6.6bp, all in the spot step.
The vanillas are priced off the fitted forward, but the spot step measured the move with the 16:00
cash close, and SPX options trade to 16:15: the option-implied spot (the forward at the front
expiry) ran between -45bp and +24bp from the close day to day, while the forward curve itself was
smooth (Dec over front decaying 57bp to 27bp over the month, as carry should). P002's residual
tracked that basis with correlation 0.997 over 36 pairs. The spot step now moves each vanilla by its
forward's relative move at its own maturity, in spot units, with the same sticky-moneyness delta and
gamma (a bump of spot and forward together). Over the 36 stored pairs P002's residual RMS fell from
$1,323 to $105, the AAPL vanillas' too (P004 $140 to $15, P011 $162 to $58), the spot-step RMS from
$6.9K to $6.4K, and 2026-11-13 from -10.4bp to -2.2bp; the exotics and every actual P&L are
unchanged to the cent. The MC barrier stays on the close (its barrier is a fixed level on closes),
and NVDA's basis (within about 10bp) does not explain P008 (correlation under 0.2 at 0.25, 1 and
1.75 years). The basis is still printed for each underlying held in vanillas
(`docs/AUTOMATION.md`), so a large basis day is seen rather than hidden.

**A one-point curve on 2026-11-06, and what is left of P008's spot step (2026-11-15).** The
single names fit their forward with the curve's discount factor. At the 11-06 run the latest curve
was 11-05 holding only SOFR: FRED posts SOFR in the morning and its Treasury yields in the
afternoon, so every 11-06 NVDA and AAPL forward out to two years was fitted with a discount factor
of about 1.0 instead of about 0.92, and P008's mark came out $210K too high. It was the only stored
day affected. A curve date is now stored only with every Treasury tenor, and 11-06 was rebuilt
from its stored chains (with 11-09, whose AAPL surface reused 16 of its quotes); the explain went
from -35.9bp to 0.0bp on 11-06 and from +28.6bp to -12.6bp on 11-09.

What remains in P008's spot step is mostly NVDA's long-dated forward. Split into a pure spot move
and the change in forward over spot at its maturity, over 36 pairs the spot step's $6.4K RMS was
$2.7K spot and $5.2K forward. That ratio moved 39.8bp a day (RMS) from thin long expiries that come
and go, against real carry of rates less a ~2bp dividend. Holding the exotics' dividend yield at a
10-day median of the implied one halved the spot step ($5.2K to $2.5K), but P008's total residual
fell only 2% ($6.0K to $5.9K), the rates step got worse ($2 to $391) and days over 5bp rose from
19 to 23. So it was rejected. NVDA's long-dated implied vols are inverted with the same noisy
forward, and a noisy q and the surface built on it partly cancel in P008's price; holding q alone
moves the noise into the vol step. A fix has to stabilise the forwards the vols are inverted with,
not the exotics' q.

**A coupon fixing between the explain's two days is booked as fixing P&L (since 2026-11-17).**
Every state after day0 is marked with day1's lifecycle status, so an autocall coupon paid or missed
in between landed in the time step, where theta cannot predict it. That position's time step is now
booked as explained, with a note, as settlement already was; its other steps are explained as usual,
and its theta for that day is lost. P008 missed its first coupon at the 2026-11-16 fixing (NVDA
156.14 against the 168.87 barrier; coupon memory now 1, so the February observation would pay two).
Before the 2026-11-25 revaluation lines the largest day (2026-09-28, 25bp) was
almost all P008; it was 9bp before the wing guard only because P004's mispricing offset it. Residuals carry a
Monte Carlo standard error, so a day is flagged only when the gap exceeds the 5bp threshold by more
than that noise. From 2026-11-22 to 2026-11-25 the band also held the exotics' quote noise from
bid-ask (Section 3.5), about 43% of P008's residual variance at the time; since the carry and
smile-shape revaluation lines took most of it to the explained side, the band is Monte Carlo error
alone and the quote noise is reported beside it.

**Several input-stability choices are judgment calls, tuned on this five-name universe.** The
local-vol term-structure smoothing strength is fixed (`T_SMOOTHING_LAM = 0.01`), chosen by
measuring local-vol Monte Carlo against Black-76 on all stored days. The exotics' local-vol grid
ignores expiries inside a month (`LOCAL_VOL_MIN_PILLAR_T`); 2 weeks and 18 days gave most of the
same gain, and longer cutoffs gained more partly by ignoring the short end, so the value is a
judgment that gives up the vol shape inside the first month. A long single-name expiry with
clean quotes but no forward fit of its own takes its forward from that day's forward curve, so its
implied vols inherit any error in the curve's long-end carry (roughly 1-2 vol points near the money
per 2% forward error at 2 years). An expiry that loses its quotes keeps the previous day's quotes,
at half weight, for up to 3 trading days, but only on a day the underlying has observed quotes of
its own: a day with none (a failed or after-hours snapshot) gets no surface rather than one rebuilt
from the previous day. All three are flagged in the stored data
(`implied_vols.forward_source`, `implied_vols.carried_from`, `vol_surface.n_carried`) and should be
revisited if the universe changes. The SPX forward fit's "traded during the session" window is the
same kind of choice: a 3-trading-day window reached further (3.2y) with slightly more scatter.

**The hypothetical-stress vol-shock model is a documented approximation, not an exact
recalibration.** Applying a parallel vol shock to an already-built local-vol grid via $\sigma_{loc}
\to \sigma_{loc}\sqrt{C}$ was originally believed to be exact (the reasoning: SVI's $w(k)$ is linear
in $(a,b)$, so uniformly rescaling should preserve Durrleman's $g(k)$ shape). Writing a
proof-by-construction test falsified this: $g$ contains an additive constant that does not scale
with $w$, so the shortcut is a bounded approximation whose error grows with shock size — measured
at ~7% at a 10%-relative vol shock, ~18% at 25%, and ~40% at the stress ladder's most extreme 50%
shock. The stress grid and historical replay results in this project use this approximation
throughout; a full re-strip of local vol under each shocked surface would be exact but is not
currently built (it would multiply the already-expensive MC cost of the 7×6 grid by a further
recalibration step per cell).

**VaR's vol moves are what each name's vol index explains, not the surface's full move.** The proxy
(3.6) leaves 35% (SPX) to roughly 65-70% (AAPL, NVDA) of node-level vol variance unexplained on the
stored days, and moves level, skew and term structure together by construction, so the ES
decomposition cannot split vol into them. Measured in dollars: replaying today's book on the 29
stored days with their real per-node vol changes and with the index-implied ones, the proxy misses
$79K a day RMS against a typical daily swing of $163K, nearly all on the SPX variance swap. The
proxy fails on earnings days in the way expected. On AAPL's first stored report (after the close on
2026-11-02), with betas fitted up to the day before, the 1m ATM move was close (-4.2 vol points
proxied against -4.9 real) but 6m and 1y moved 2-3.5x too much (-1.6 against -0.8, -1.0 against
-0.3): an earnings crush leaves the front of the surface only, and the 30-day index cannot say so.
The book's AAPL vol exposure is small (about $2K a day), so the error is negligible in dollars
here; NVDA's report on 2026-11-17 is the test that matters. The betas rest on about 30 changes per
name and move as days are added: that one earnings day cut AAPL's 1y ATM beta from 0.16 to 0.10.

**Other VaR assumptions.** Rates and dividends do not move in scenarios. The exotics' vol shock uses
the local-vol rescaling approximation (above), small for the moves of a few vol points typical
here but not zero. The 500-day window holds the April 2025 sell-off and rebound, which dominates
the tail: a 1,000-day window gives a lower 1-day VaR ($343K against $362K).

**No backtest exists.** Step 10 needs about 250 days of daily VaR against the P&L that followed;
the daily VaR record started on 2026-10-29.

**Stress assumptions.** The conditional fit is an average over sell-offs; fast crashes lift vol
more than it says and slow grinds less (April 2025 and 2022 above). The surface response rests on
the 8.3 betas, fitted on calm days, which understate the long end in a crash; scaling them to the
crash-regime term structure changes the -20% loss by 3% on this book. Reverse-stress probabilities
use a normal approximation that understates fat tails, so they rank scenarios more than they price
them, and the factor set has no rates, dividends, skew or term-structure factor beyond what the
index-to-surface mapping implies. The 11.1 replay rests on the same betas, so it is likely light on
long-dated vol in the larger episodes (COVID's +328% VIX is far outside the daily moves they were
fitted on). 11.2's grid uses a parallel bump by design.

**The residual monitor is automated but simple.** Every daily run checks the total and
per-position residual against 5bp of NAV and logs ALERT lines (or INCONCLUSIVE when Monte Carlo
noise is wider than the threshold); a local AI agent then drafts an investigation. Nobody is paged:
alerts are read in the daily log and the dashboard.

**Two persistent, real data gaps, not bugs:** JPM and XLE have shown zero calibrated vol-surface
coverage on every real trading day tested so far (confirmed again via direct query as of
2026-09-04: 0 rows for either underlying across the full history, vs. 36/62/89 rows for
AAPL/NVDA/SPX respectively) — a genuine single-name strike-sparsity and staleness issue on
free-tier option-chain data, not a code defect, and not currently mitigated (that mitigation is
a vol-index proxy as in 3.6 could cover them, but is not set up for names without positions). Separately, no paid
historical option-chain archive exists, so this model's entire notion of "history" is whatever the
automated daily pipeline (Section 6) has itself accumulated since ingestion started, not a
backfilled dataset.

**The forward curve cannot be decomposed into rate/dividend/spot contributions after the fact**
(Section 3.1), which is why the P&L-explain rates/divs step only captures a discount-curve effect —
real carry P&L is folded into the spot step, not cleanly separated. This is disclosed in the
waterfall's own design (3.5), not silently absorbed.

**Sequential P&L-explain ordering absorbs cross-terms, by design, but this means the waterfall's
individual step attributions are convention-dependent, not unique.** A different move order (say,
vol before spot) would attribute a different fraction of any given day's vanna effect to each step.
The total (sum across all steps) is order-independent and telescopes exactly to the true full-reval
P&L difference — confirmed to $10^{-9}$ relative on synthetic data — but the *per-step* breakdown is
a reporting convention, stated as such in the module's own docstring, not a unique decomposition.

**Wing extrapolation and truncation are capped, not eliminated.** The variance-swap Carr-Madan
replication truncates its integration at Step 3's own extreme-log-moneyness quality threshold, and
the resulting truncation error was measured (not assumed) to **not have a fixed sign** on real SPX
data — it is a real, bounded source of imprecision in the fair-strike calculation, disclosed in the
varswap output's own persisted `truncation_error_vol_points` column rather than hidden.

**MC noise is a designed cost/precision tradeoff, not an oversight.** Daily marks use higher path
counts (`MC_N_PATHS = 50,000`) than the 42-cell hypothetical stress grid (`GRID_MC_SETTINGS`, 8,000
paths) — a deliberate "more precision for a once-a-day mark, more speed for a bulk sweep" choice,
not a hidden inconsistency; both settings are named constants, not magic numbers buried in the
pricing calls.

**Two real wall-clock-dependent staleness bugs were found and fixed during this project, and a
third-order concern is now documented rather than assumed solved.** Quote staleness must be judged
against the correct "as-of" reference time depending on whether the pipeline runs mid-session,
after close, or before the market opens; both an after-close case (Step 4) and a separate
pre-market case (Step 8) were found live, zeroing out real quote coverage before being fixed. The
fix (`marketdata.quality.staleness_reference_ts`, a three-regime function) is tested, but any future
change to when the automated pipeline runs (currently 16:30 ET) should re-verify this logic rather
than assume it is timing-invariant. A third case was found on 2026-11-27, a 13:00 half-day close
measured against 16:00, which rejected every chain that day; the close is now the exchange's own
scheduled close when earlier (`calendar.session_close`), and the day was rebuilt from its saved raw
chains.

**This is a single 9-live-position book, maintained by hand in a config file** (expiries settled
and rolled by the lifecycle rules above), not a live position feed, and the model has no
connectivity to any trading or booking system. Its purpose is to demonstrate the analytics, not to
operate as a production risk system.

---

## 5. Data

**Sources (all free-tier, no paid historical archive):** `yfinance` for underlying prices and
option chains, the US Treasury's daily par yield CSV for the Treasury rate points (the same evening;
since 2026-11-13), FRED (via `pandas-datareader`) for SOFR, for those points as a fallback, and for
the VIX index, `pandas-market-calendars` (NYSE calendar) for trading-day logic. No vendor-provided implied
vols or Greeks are used — every implied vol in this system is inverted in-house from raw
bid/ask/last-trade quotes (Section 3.3 inputs).

**Quality control and rejection criteria:** every raw option quote is assigned exactly one reason
code before being used in calibration (`vol/implied.py`): `OK` (used), or one of `WIDE_SPREAD`,
`CROSSED`, `STALE`, `ZERO_BID`, `LOW_OI`, `IV_SOLVE_FAIL`, `ITM_SIDE`, `NO_ARB_INTRINSIC`,
`NO_RELIABLE_FORWARD`, `THIN_SLICE` (rejected, with a specific, auditable reason — never silently
dropped). On SPX for 2026-09-04, 1,162 quotes were accepted as `OK` across 14 expiries; the
rejected population is retained in the same `implied_vols` table with its reason code, not deleted,
so rejection rates are themselves auditable.

**Known gaps:** JPM and XLE persistently show zero usable single-name coverage (Section 4). No
historical option-chain backfill exists — the model's real history starts from whenever the
automated daily pipeline (Section 6) began running, and grows by exactly one real trading day at a
time.

---

## 6. Implementation

**Architecture** (`src/eqdrisk/`): `io/` (schema-enforced Parquet read/write over DuckDB — every
curated table has an explicit `pyarrow.Schema` and a not-null identity-column check, failing loudly
on structural violations rather than writing malformed data); `marketdata/` (curves, forwards,
quality filtering, calendar); `vol/` (implied-vol inversion, SVI/SSVI/SABR calibration, local vol,
risk factors); `pricing/` (Black-76, Monte Carlo engine, variance swap, barrier, autocallable, P&L
explain); `portfolio/` (schema and marking orchestration); `stress/` (shocks, historical replay,
hypothetical grid); `cli.py` (Typer entrypoint); `app/dashboard.py` (Streamlit, reads only stored
artifacts, no live computation).

**Storage:** hive-partitioned Parquet on local disk, queried through embedded DuckDB — not a
database server, a local analytical query engine over files. Every curated table is
schema-validated on write (`io/schemas.py`).

**Numerical methods:** Nelder-Mead for SVI's 2-D outer calibration problem (with a closed-form
linear inner solve); SLSQP for SSVI's constrained fit; Brent's method for implied-vol inversion;
Sobol quasi-random sequences with Brownian-bridge path construction for Monte Carlo, numba-JIT-
compiled for the inner simulation loop; common random numbers for every bump-and-reval Greek
calculation on a path-dependent payoff.

**Automation:** the full daily pipeline (`ingest → curves → iv → calibrate (per underlying) →
price → varswap → riskfactors → portfolio → explainpnl`) runs unattended via a macOS `launchd`
agent (`scripts/daily_ingest.sh`, Mon-Fri 16:30 local) plus a `pmset` auto-wake schedule so it runs
even with the laptop's lid closed — chosen over cron specifically because launchd catches up on a
missed run after sleep, where cron silently skips it. `docs/AUTOMATION.md` has the full writeup.

**Performance, measured (Step 16), not just estimated — including one self-correction.** Real SPX
full-surface calibration on 2026-09-04's data took **0.22s** — comfortably under the README's < 5s
target. A single autocallable Monte Carlo price at 100,000 paths took **0.86s** (JIT warm) —
comfortably under the < 10s target for a single price. Full book revaluation (all 9 positions, real
2026-09-04 data) originally took **126.28s**, roughly 42x over the < 3s target, and a full
`make reproduce` production run took **404.4s** against the < 5-minute target.

**The first explanation written here for those two misses was wrong, and finding that out is the
more useful result.** It blamed Step 13's vanna/volga fix (9 MC reprices per position instead of 4)
without ever profiling the actual call stack — an unverified claim, which is exactly the failure
mode this document's own Section 4 warns readers to watch for elsewhere in the model. Profiling
(`cProfile`) corrected this: of the 126.28s, **111.7s (89%) was spent in `load_market_state`**, not
MC pricing (`mark_with_state`, covering both MC-priced positions' full Greek sets, took only
11.3s). The real cause: `vol/local_vol.py::build_local_vol_grid` calls `local_variance_at` once per
(strike, time) grid point (~12,000 times across both underlyings), and each call independently
re-fits three GCV-optimized smoothing splines from scratch — expensive, and entirely unrelated to
Step 13 (this cost has existed since Step 6.1).

**Fix #1, safe and zero-modeling-risk:** each grid row's spline fits are a pure function of their
own inputs with no shared state, so `build_local_vol_grid` computes rows across a process pool
instead of sequentially — same math, same values, just parallelized. Result: `load_market_state`
111.7s -> 27.5s (~4x on an 8-core machine), book reval 126.28s -> 38.6s, full pipeline 404.4s ->
287.4s (newly meets the <5min target).

**Fix #2, a real algorithm change, researched and validated rather than assumed safe:** researched
what production Dupire-formula implementations actually do — analytic derivatives from the
calibrated smile's own closed form wherever possible — and found this module was independently
smoothing THREE quantities (`w`, `dk_w`, `dkk_w`) across time per grid point, when Dupire's formula
wants derivatives of ONE smooth total-variance surface. An initial idea (reuse one GCV-selected
smoothing parameter across nearby strikes) was tried, measured, and abandoned first: a from-scratch
reimplementation avoiding scipy's private internals turned out ~42x slower per reference point than
scipy's own private path, netting far less benefit than hoped. The fix that stuck: smooth only `w`
across T (one spline fit per grid point instead of three) and derive `dk_w`/`dkk_w` via finite
differences across neighboring grid points already being computed for the same row — validated,
not assumed, against the unchanged per-point reference across every real calibrated expiry for
SPX/AAPL/NVDA: for SPX the new method is consistently as accurate or *more* accurate at every
expiry (one 21-day expiry improved from 62 to 16.5 standard errors vs. the closed-form benchmark);
AAPL/NVDA are essentially unchanged. **Result: `load_market_state` 27.5s -> 12.1s (~2.3x further,
~9.2x combined from the original baseline), book reval 38.6s -> 23.4s.** Still misses the <3s
target (~7.8x over, down from ~42x originally) — a real, disclosed, not-fully-closed gap; the
full-pipeline number above reflects fix #1 only and was not re-measured after fix #2 (no real
trading day was available to re-run `make reproduce` when this was written), reported honestly as
partial rather than assumed.

---

## 7. Testing and validation evidence

| Check | Result |
|---|---|
| Black-76 price vs. QuantLib | Matches to $10^{-8}$; delta/gamma/vega/vanna/dividend_rho to $10^{-6}$ |
| rho, volga conventions vs. QuantLib | Two Greeks confirmed (by hand derivation) to use a different, documented convention, not a bug |
| Put-call parity, monotonicity in vol, IV round-trip | Property-based tests (`hypothesis`), not just fixed examples |
| SVI/SSVI arbitrage checks | The SSVI fallback fires on real data (SPX, 2026-09-04, all 14 expiries). Rechecked 2026-11-21: that day's crossing lay beyond the last quotes, not on quoted strikes (Section 3.2) |
| Local-vol MC reprice of calibrated vanillas | Within a fraction of a standard error; grid-resolution convergence quantified, not assumed |
| Barrier discretization bias | Naive discrete monitoring: >25 SE biased low at a coarse 16-step grid; Brownian-bridge correction: ~0.1 SE at the *same* step count |
| Barrier in+out = vanilla parity | Model-independent identity, validated across strike/barrier configurations |
| Autocallable CRN scale-invariance | Under flat vol, delta/gamma (and, after Step 13, vanna) come out exactly 0.0 — a deterministic proof point, not a statistical one |
| Variance swap fair strike vs. VIX-style cross-check | Real SPX gap shrank from 3.775 vol points (naive ATM-vol comparison) to 1.258 vol points (proper fair-strike comparison) |
| Historical replay (5 real named episodes) | COVID crash on the 2026-10-29 book, without the variance swap: -$1.28M through the 8.3 mapping, -$2.53M with the naive parallel bump (and -$3.40M naive on the 2026-08-28 book) |
| Hypothetical stress grid | Base case exactly $0; worst cell -$1.44M at spot -30%/vol +50% (2026-09-04); -$1.28M without the swap on 2026-10-29 |
| Conditional stress fit | Recovers exact log betas on synthetic history; COVID VIX +364% fitted vs +328% actual |
| Reverse stress solver | Matches the closed-form answer for a linear book, also from a poor starting direction |
| VaR, equity position | Full revaluation and Taylor P&L both equal quantity x spot x return to 1e-12 in every scenario |
| VaR measures | Property tests: ES >= VaR, VaR is one of the scenario losses, higher confidence never lowers VaR |
| VaR price-only Monte Carlo | Same price as the Greeks run to 1e-12 (same paths); seed-to-seed sd of P008 scenario P&L $0.4-3.8K on $30-530K moves |
| Proxy regression | Recovers known betas with R² = 1 on noiseless synthetic history |
| P&L explain telescoping | Total actual P&L across all 4 steps matches true full-reval P&L to $10^{-9}$ relative |
| P&L explain on equity/varswap positions | Exactly zero residual in every step (linear payoff for equity; marked to 0 by construction for varswap) — an exact, not approximate, design validation |
| P&L explain, real multi-day | 4 real consecutive day-pairs (2026-08-31 through 2026-09-04): residuals of +$151.7k, -$252.4k, +$349.0k, -$170.7k — genuinely oscillating in sign, not a cherry-picked single "good" day |
| Full test suite | 2,023 unit/property/integration tests passing (2026-11-29); ruff and mypy clean throughout |

Several real defects were caught during development by writing a test for a claim rather than
trusting the algebra or a single manual check — a pattern this document treats as evidence of
process quality, not just a list of bugs: a dict-key type mismatch that silently miscategorized
100% of expiries (Step 3); two separate wall-clock staleness bugs (Section 4); a false "exact" math
claim in the stress-shock model (Section 4); a `ZeroDivisionError` in the P&L-explain vol step for
zero-expiry equity positions; and a cross-platform (Linux CI vs. macOS local) floating-point
exact-equality test failure in the new vanna Greek, caught by CI and fixed with a tolerance rather
than loosened to hide the platform difference.

---

## 8. Model risk assessment

| Risk | Materiality | Mitigant / current state |
|---|---|---|
| P&L-explain residual | **Medium** — 10.7bp of NAV mean absolute residual over 36 real day pairs (median 7.4bp, worst 57.4bp on 2026-11-12), above the 5bp threshold on average; the November NVDA sell-off days are the large ones, and almost all of it is P008 (0.9bp without it, summed absolute); P008's remaining spot-step residual is mostly noise in NVDA's long-dated forward, for which a held dividend yield was measured and rejected (2026-11-15) | Eight input and model causes found and fixed (Section 4), plus the SPX long-end forwards, the SVI wing guard, (2026-11-12) the autocallable's vol step by time band (vol-step RMS $18.4K to $6.5K over 35 pairs) and (2026-11-13) same-evening rates with exotic rho (rates-step RMS $2,090 to $2), (2026-11-14) the vanillas' spot step through the forward (P002 RMS $1,323 to $105), and (2026-11-15) no curve stored without all its tenors, with 2026-11-06 rebuilt; skew sensitivity measured and rejected |
| Vol-shock stress approximation error | **Medium**, grows with shock size (~7-40% measured) | Documented and bounded; not eliminated; matters most for the largest stress-ladder shocks |
| Parallel vol bump in 11.2 (and 11.1's naive variant) | **Low**: overstates long-dated vol moves (SPX 1y +23 pts naive vs ~2 conditional at -20%), and with it the variance swap's gains | 11.1 runs through the 8.3 mapping since 2026-11-03, naive kept for comparison; 11.2 is a defined what-if |
| Residual monitoring alerts are logged, not paged | **Low** — daily alerts are visible in the log and dashboard but nobody is notified | Automated 5bp check with a noise band since 2026-09-10 / 2026-10; paging not built |
| Two single names (JPM, XLE) have no real coverage | **Low** for this book (no positions assigned there), but blocks any future position in those names | Not currently mitigated; the 8.3 index proxy could cover them if given an index |
| VaR vol moves are an index proxy; no backtest yet | **High** for any real risk-limit use case: single-name proxy R² ~0.3, VaR record a few days long | Proxy error measured in dollars daily (`proxy_errors`); full revaluation alongside Taylor; backtest pending ~250 days of VaR |
| Single free-tier data vendor, no failover | **Medium** — a vendor outage or schema change could silently degrade quality-filtered coverage | Reason-code-based rejection makes degraded coverage auditable (not silent), but there is no secondary data source |
| Reverse convertible-style payoff concentration (P008 alone is a $5M notional autocallable) | **High** relative to book size (~$4.16M NAV includes this position's mark) | Directly responsible for the largest documented residual in this project; see Section 4's first item |

---

## 9. Ongoing monitoring plan

The following would be the production monitoring plan if this were operated as a live system, most
of it not yet implemented (marked accordingly):

1. **Daily calibration quality** — RMSE and max-abs-error in vol points per expiry, butterfly and
   calendar-arbitrage violation counts. *Implemented*: computed and persisted every day
   (`vol_surface` table), visible in the dashboard's Surface tab.
2. **Daily P&L-explain residual** — in dollars and as a fraction of NAV, by step and by position.
   *Implemented as a computation and a dashboard view*; *not implemented* as an automated alert
   (Section 4, Section 8).
3. **Quote rejection-rate monitoring** — a sudden jump in any single reason code's share of a
   day's quotes would indicate a data-quality regression before it reaches calibration.
   *Not implemented as an alert*; the underlying data (per-quote reason codes) already exists.
4. **VaR exception tracking (Kupiec/Christoffersen/traffic-light/PLA)** — *not implemented*: the
   daily VaR series exists since 2026-10-29 (`var_summary`), the tests need ~250 days of it.
5. **Real-history depth tracking** — a simple count of real trading days accumulated so far,
   since Step 10's activation (~250 days of VaR) is gated purely on this growing. *Implemented*: the dashboard's Backtest tab
   reports the count of stored VaR days rather than a generic "not available" message.
6. **Automation health** — whether the daily `launchd` job actually ran and succeeded.
   *Implemented*: per-day log files (`logs/daily_ingest_*.log`), checked manually; no automated
   failure alert exists yet.
