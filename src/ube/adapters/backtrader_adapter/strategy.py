"""Event-driven backtrader strategy (§6.1, §8).

backtrader is an actor loop, not a vector engine: the strategy walks the bars and places
market orders via the broker. This module implements the single-instrument execution policy
that mirrors the other adapters' semantics on that loop:

- **Entry**: a ``long_entry``/``short_entry`` row submits a market order that fills on that
  (execution) bar at its open when ``execution_timing="next_open"``, or at its close otherwise
  (§6.1). The adapter has already shifted the decision-time signals for ``next_*``, so the row
  the strategy reads is the execution bar; ``same_close`` leaves it on the decision bar. Sizing
  uses the core :func:`~ube.core.risk.sizing.size_position` against the broker equity levered by
  the effective leverage (§6.3), priced at the slipped execution price, floored to the
  asset-class lot increment and additionally floored to what the broker margin allows — mirroring
  the reference ``NotionalSizer`` so a leveraged perp entry can never be rejected by the venue
  for insufficient margin.
- **Exits**: at entry fill time the strategy precomputes the per-bar trigger arrays of every
  configured exit via :func:`~ube.adapters.backtrader_adapter.exits.build_exit_plan` (anchored
  to the actual fill and the slipped entry price, causal — §8). Each bar, the first not-yet-spent
  exit whose array fires (in configured order) exits its ``scale_out_fraction`` at the bar's close;
  stops always exit the whole remaining position. A spent line never re-fires. A *touched* stop
  fills at its own level (the reference books the touched level, not the bar close).
- **Signal exits / flips**: a matching ``long_exit``/``short_exit`` (or an opposite-side entry)
  closes the position via a *signal* exit at the execution bar's price (the open under
  ``next_open``, the close otherwise); a flip then re-enters the opposite side on the same bar.
- **Accounting**: the strategy records every evaluated signal and submitted order into
  ``signal_records`` / ``order_records``; those (not the broker's cash) are what the adapter
  folds into the canonical ledger — the broker cash is only the *sizing* equity, and fills happen
  at raw bar closes (or touched levels), with ``commission`` and ``slippage`` applied by the fold
  (§8).
- **Final bar**: backtrader's broker executes a market order at the *next* bar's open, so an order
  placed on the last bar can never fill through the broker within the run. ``stop()`` therefore
  books an in-flight exit or entry on the final bar at that bar's configured execution price
  (its open under ``next_open``, its close otherwise), with its reason, so a final-bar execution
  still trades exactly like the other engines. A position with no exit signal is left *open* —
  the references keep the final trade unrealized (realized PnL 0), so the ledger ends on an open
  mark-to-market row rather than a reasonless close.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC
from datetime import datetime as _py_dt
from typing import Any, cast

import numpy as np
import pandas as pd
from backtrader import Order, Position
from backtrader import Strategy as BtStrategyBase

from ube.adapters.backtrader_adapter.exits import BtExitLine, build_exit_plan
from ube.adapters.backtrader_adapter.instrument_map import (
    BtInstrument,
    floor_to_increment,
)
from ube.core.cost import CostModel, fill_cost, slipped_price
from ube.core.data import MarketData
from ube.core.errors import EngineError
from ube.core.execution import ExecutionTiming, first_risk_check_bar
from ube.core.risk.exits import (
    Exit,
    first_reached_exit,
    level_crossed_at_open,
    level_in_force_at_open,
    touched_fill_price,
)
from ube.core.risk.sizing import _entry_fee_rate, size_with_capacity

__all__ = [
    "BtCarriedFill",
    "BtRunContext",
    "BtSignalRecord",
    "BtOrderRecord",
    "BacktraderStrategy",
]

#: Signed-size threshold below which the broker position counts as flat.
_FLAT_EPS: float = 1e-12


@dataclass
class BtRunContext:
    """Everything the strategy needs from the adapter, attached to the feed (engine.py).

    Holds the canonical market data (for exit-plan triggers), the configured exits, the per-exit
    ATR series, the sizing model, cost model, resolved instrument and the effective account
    leverage. Attaching via the feed instance avoids backtrader's param deep-copies of the
    strategy object.
    """

    data: MarketData
    exits: tuple[Exit, ...]
    atr_map: dict[int, np.ndarray]
    inst: BtInstrument
    sizing: Any
    cost_model: CostModel | None
    eff_leverage: float
    margin_account: float | None
    vol_arr: np.ndarray | None
    slip: float
    starting_balance: float
    #: §6.1 execution timing: ``True`` for ``next_open`` (the execution bar's open is the
    #: fill price), ``False`` for ``same_close``/``next_close`` (the bar's close).
    fill_at_open: bool = False
    #: Bars between the decision bar and the bar whose signal row the strategy reads:
    #: ``1`` for ``next_*`` (the frame is shifted), ``0`` for ``same_close``.
    signal_bar_offset: int = 0
    #: The configured ``execution_timing`` — decides from which bar a touch can affect an
    #: open position (:func:`~ube.core.execution.first_risk_check_bar`).
    timing: str = "next_open"
    #: The position carried into this run by a paper-trading resume (§3) — seeded into the
    #: broker and the strategy's own tracker at ``start()``, never re-executed. ``None`` for
    #: a fresh backtest (and the cold paper window).
    carried: BtCarriedFill | None = None
    #: Execution row and original timestamp for a decision carried from a paper poll.
    pending_execution_bar: int | None = None
    pending_decision_ts: int | None = None


@dataclass(frozen=True)
class BtSignalRecord:
    """One evaluated signal (§4.6) — the fold's ``signal_evaluated`` row."""

    bar: int  # the bar the strategy saw the signal on
    action: str
    side: int = 0
    timestamp: int | None = None


@dataclass(frozen=True)
class BtOrderRecord:
    """One submitted + filled order (§4.6) — the fold's ``order_submitted``/``fill`` rows.

    ``submit_bar`` is the bar the order was placed on (the signal/trigger bar); ``fill_bar`` is
    the bar it filled on — ``submit_bar`` for a bar-synchronous market order (same-bar close).
    ``price`` is the raw fill price (the fill bar's close, or a *touched* exit's own level);
    slippage is applied at the fold.

    ``fill_bar``/``price`` are ``None`` for an order submitted on the market's final bar that
    ``stop()`` could not book (defensive; the current ``stop()`` always realizes final-bar
    in-flight orders at the final close, so the fold shouldn't see one).
    """

    submit_bar: int
    fill_bar: int | None = None
    side: int = 0  # the fill direction (+1 buy / -1 sell)
    quantity: float = 0.0
    price: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class BtCarriedFill:
    """The persisted fill of the position carried across a paper-trading resume (§3).

    The backtrader paper backend re-runs a window starting *at* the carried entry's fill
    bar; the strategy must hold that position from the first bar instead of re-executing
    it. Re-executing would (a) re-book the entry a bar later — double-booking the ledger —
    and (b) re-size it off the resume balance instead of its original quantity. ``price``
    is the raw (pre-slippage) entry fill price — the entry bar's close — which the exit
    plan and the fold slip exactly like every other fill.

    Attributes:
        side: The fill direction (+1 long / -1 short).
        quantity: The exact persisted fill size (positive units).
        price: The raw entry fill price from the entry bar's close.
    """

    side: int
    quantity: float
    price: float


@dataclass(frozen=True)
class _SignalExit:
    """The signal-exit pseudo-line used for full signal closes / flips (§8)."""

    reason: str = "signal"
    fraction: float = 1.0  # signal exits always close the whole remaining position
    action: str = "long_exit"
    index: int = -1  # never tracked in the spent set


@dataclass
class _OpenPosition:
    side: int  # +1 long / -1 short
    entry_bar: int
    entry_price: float  # raw fill price (fill-bar close)
    plan: tuple[BtExitLine, ...] = ()
    spent: set[int] = field(default_factory=set)  # plan line indices already fired


class BacktraderStrategy(BtStrategyBase):  # type: ignore[misc]  # untyped backtrader base
    """The event-driven execution policy for one instrument (§6.1)."""

    def __init__(self) -> None:
        self._ctx: BtRunContext = cast(BtRunContext, self.data._ube_ctx)
        self._ube_orders: dict[int, dict[str, Any]] = {}  # order.ref -> metadata
        self._pending_entry: dict[str, Any] | None = None
        self._pending_exit: dict[str, Any] | None = None
        self._pos: _OpenPosition | None = None
        # Broker order refs whose fill was already booked synchronously (the ``next_open``
        # entry and any entry-bar exit); ``notify_order`` must not book them a second time.
        self._synced_refs: set[int] = set()
        # §6.3 sizing capital: the reference (nautilus) actor sizes off the *unleveraged*
        # realized net balance times the leverage — not the levered broker equity, which
        # accrues PnL on the leveraged base and diverges from the reference from the second
        # trade on. We track that balance ourselves: ``starting_balance`` plus the realized
        # net PnL of every exited portion, computed at slipped fill prices and the core
        # ``fill_cost`` fee (mirroring ``_net_pnl_per_unit`` in the vectorbt adapter), so
        # quantities match the reference row for row. PnL is realized at exit *submission*:
        # a flip sizes its re-entry in the same ``next()`` that submits the close, and the
        # reference has already booked the closing trade's PnL before sizing the flip leg.
        self._cash_balance = float(self._ctx.starting_balance)
        self.signal_records: list[BtSignalRecord] = []
        self.order_records: list[BtOrderRecord] = []

    # ------------------------------------------------------------------
    # Sizing
    # ------------------------------------------------------------------

    def _capacity_price(self) -> float:
        """The price a market order's cash must cover, for the sizing cap.

        backtrader pre-checks a submitted market order by pseudo-executing it at
        ``order.created.price`` — the *submit bar's close* — via ``check_submitted``,
        while the broker then fills it at the *next bar's open*. Cash has to cover the
        pricier of the two, so the capacity cap is priced at their maximum. Sizing to the
        next open alone over-sizes on a down-gap bar (next open < close): the fill itself
        is affordable but the venue's close-priced pre-check rejects the whole order, which
        a re-entry hits whenever a position is opened back-to-back with the prior exit.
        """
        close0 = float(self.data.close[0])
        if len(self.data) < self._ctx.data.n_bars:
            return max(close0, float(self.data.open[1]))
        return close0

    def _snap_price(self, price: float) -> float:
        """Snap a float price to the instrument's price grid (§4.5 / nautilus parity).

        The nautilus reference rounds every bar price to ``price_precision`` when it
        ingests the feed (``adapt_data.py``), so its recorded fills carry clean decimals;
        backtrader would otherwise fold raw float64 bar values whose repr is burdened with
        arithmetic noise (``59995.100000000006``). Snapping bar-close fill prices to the
        same grid keeps the recorded trades byte-equal to the reference.
        """
        return float(f"{price:.{self._ctx.inst.price_precision}f}")

    def _raw_fill_price(self) -> float:
        """The execution bar's unslipped fill price under the configured timing (§6.1)."""
        ctx = self._ctx
        raw = float(self.data.open[0]) if ctx.fill_at_open else float(self.data.close[0])
        return self._snap_price(raw)

    def _fill_price(self, side: int) -> float:
        """Actual fill price for a market order under the configured timing (§6.1).

        ``same_close`` fills at the current bar's close, ``next_close`` at the execution
        bar's close, and ``next_open`` at its open. The adapter's folded ledger uses this
        price regardless of the broker's internal next-bar-open execution.
        """
        return float(slipped_price(self._raw_fill_price(), side, self._ctx.slip))

    def _target_quantity(self, side: int) -> float:
        """Core-sized entry quantity for one direction (§6.3), floored to the lot increment."""
        ctx = self._ctx
        price = self._fill_price(side)
        # §6.3: the shared buying-power rule. ``_cash_balance`` is the *unleveraged*
        # realized net balance tracked per fill in ``notify_order`` — not
        # ``broker.getvalue()``, which is the levered equity that accrues PnL on the
        # leveraged base. ``eff_leverage`` is the buying-power multiplier: allocation
        # sizers spend it, volatility_target budgets off equity and is capped by it.
        qty = size_with_capacity(
            ctx.sizing,
            equity=float(self._cash_balance),
            leverage=float(ctx.eff_leverage),
            price=price,
            n=1 if ctx.sizing.kind == "equal_weight" else None,
            vol=(float(ctx.vol_arr[len(self.data) - 1]) if ctx.vol_arr is not None else None),
            cost_model=ctx.cost_model,
        )
        qty = floor_to_increment(qty, ctx.inst.size_increment)
        if qty <= 0.0:
            return 0.0
        cash = float(self.broker.getcash())
        # §8: mirrored reference ``NotionalSizer`` — size against the actual fill price
        # and reserve the entry commission, so the bookable notional *plus* fees can
        # never exceed cash/leverage and the venue cannot spuriously reject a sized-for
        # order. backtrader's broker still executes a market order at the *next* bar's
        # open (the ``+1`` line index, already loaded) even though the folded ledger
        # re-stamps the fill at the submit bar's close, so the capacity hurdle is priced
        # at that next open — sizing against the close under-prices the venue and trips
        # its Margin check on a tight-cash round trip. The sizing capital is already
        # leveraged (``cash_balance × eff_leverage``, see ``_cash_balance``) — the
        # sizer's own ``leverage`` knob is not re-applied here. Cash-like classes book
        # the full notional; futures-like book margin = notional/lev via automargin
        # ``1/lev``.
        fee_rate = (
            _entry_fee_rate(ctx.cost_model) if ctx.cost_model is not None else 0.0
        )
        unit_cost = self._capacity_price() * (1.0 + fee_rate)
        if ctx.margin_account is not None:
            lev = max(ctx.margin_account, 1.0)
            max_qty = cash * lev / (unit_cost * ctx.margin_account)
            return float(
                floor_to_increment(min(qty, max_qty), ctx.inst.size_increment)
            )
        max_qty = cash / unit_cost
        return float(
            floor_to_increment(min(qty, max_qty), ctx.inst.size_increment)
        )

    def _check_affordable(self, side: int, qty: float) -> None:
        """Surface a genuine venue shortfall as an ``EngineError`` (§7.1 mirror of vectorbt)."""
        ctx = self._ctx
        if ctx.cost_model is not None and _entry_fee_rate(ctx.cost_model) > 0.0:
            # Priced at the recorded fill (the submit bar's close), so the shortfall
            # check mirrors what the folded ledger actually books. The sizing capacity
            # in ``_target_quantity`` is the venue-side guard priced at the broker's
            # next-bar-open execution; re-pricing the *purchasing power* here at that
            # open as well would phantom-reject a same-bar flip whose exit is credited
            # at the close while the entry executes at the next open.
            notional = qty * self._fill_price(side)
            required = notional + float(fill_cost(ctx.cost_model, notional=notional))
            capacity = self._cash_balance * ctx.eff_leverage
            if required > capacity * (1.0 + 1e-9):
                raise EngineError(
                    f"market order rejected by the venue: insufficient funds at bar "
                    f"{len(self.data) - 1} — requires {required:.6g}, available "
                    f"{capacity:.6g} {ctx.inst.settlement_currency}"
                )

    def _realize_exit_pnl(
        self,
        exit_side: int,
        qty: float,
        level_price: float | None = None,
    ) -> None:
        """Book the realized net PnL of an exiting portion into ``_cash_balance`` (§6.3).

        Mirrors the reference actor, which realizes a closing trade's net PnL (gross at
        slipped fill prices minus the core ``fill_cost`` entry and exit fees) when it
        closes — here at exit submission so a same-bar flip sizes its new leg on the
        already-realized balance, exactly like the reference does before sizing the flip.
        The entry leg is matched against the open position's raw fill price; both prices
        are slipped the same way the fold slips them.

        ``level_price`` is a *touched* risk exit's own level. §9.4 parity: the reference
        fills a touched stop/target **at its level**, slipped like every other fill, not at
        the bar close — so the level is what has to be priced here, or the realized PnL (and
        therefore the running balance) drifts from the reference. Pass ``None`` to keep
        bar-close pricing, which is correct for signal closes, flips, and level-less exits
        (``TimeExit`` / ``trigger="close"``).
        """
        ctx = self._ctx
        if self._pos is None or qty <= _FLAT_EPS or ctx.cost_model is None:
            return
        pos = self._pos
        cost_model = ctx.cost_model
        mult = ctx.inst.contract_multiplier
        entry_slip = float(slipped_price(pos.entry_price, pos.side, ctx.slip))
        exit_slip = (
            self._fill_price(exit_side)
            if level_price is None
            else float(slipped_price(float(level_price), exit_side, ctx.slip))
        )
        if not np.isfinite(exit_slip):
            return
        gross = pos.side * (exit_slip - entry_slip) * qty * mult
        entry_fee = float(fill_cost(cost_model, notional=qty * entry_slip * mult))
        exit_fee = float(fill_cost(cost_model, notional=qty * exit_slip * mult))
        self._cash_balance += gross - entry_fee - exit_fee

    # ------------------------------------------------------------------
    # Start / resume seeding
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Seed the broker and position tracker with a carried position on resume (§3).

        The paper backend passes ``ctx.carried`` on a warm window whose open position was
        persisted by an earlier step. backtrader must hold it from bar 0 — never re-submit
        the entry order — or the fill would re-book a bar later (double-booking the ledger,
        and the position itself) and be re-sized off the resume balance instead of carried
        at its original quantity. Mirror the reference (nautilus) actor, which seeds its
        own position tracker from the persisted open position and only books *new* fills.
        """
        carried = self._ctx.carried
        if carried is None or float(carried.quantity) <= _FLAT_EPS:
            return
        ctx = self._ctx
        raw = float(carried.price)
        pos = Position(size=float(carried.side) * float(carried.quantity), price=raw)
        # The broker's credit-interest pass reads ``pos.datetime.date()`` on every bar, so
        # the seeded position must carry a fill-time ``datetime`` like broker-executed ones
        # (``Position.update`` records it); stamp the entry bar's timestamp.
        pos.datetime = _py_dt.fromtimestamp(
            float(int(pd.Timestamp(ctx.data.timestamps[0]).value)) / 1_000_000_000.0,
            tz=UTC,
        ).replace(tzinfo=None)
        # Anchor the seeded position at the entry bar's close so the broker's end-of-bar
        # ``cashadjust`` steps reproduce the full run's from this bar on (the absolute cash
        # level is sizing-equity only — the fold never reads the broker).
        pos.adjbase = float(ctx.data.close[0])
        self.broker.positions[self.data] = pos
        plan = build_exit_plan(
            ctx.exits,
            ctx.data,
            side=int(carried.side),
            entry_price=float(slipped_price(raw, carried.side, ctx.slip)),
            entry_bar=0,
            atr_map=ctx.atr_map,
        )
        # Under ``same_close`` the carried leg filled at ``data[0]``'s close, so a level
        # touched during bar 0 was reached *before* the position existed and must not fire
        # it: ``notify_order`` builds the plan on the fill bar and ``next()`` first consults
        # it on the next one, so an entry-bar touch is structurally unreachable in a full
        # run. Under ``next_*`` the fill is at bar 0's open, the carried plan is evaluated
        # at decision index 0 on bar 1 exactly as the full run does, so bar 0's trigger is
        # reachable and must stay armed — masking it would drop a real exit.
        if ctx.signal_bar_offset == 0:
            plan = tuple(
                replace(
                    line,
                    triggered=np.asarray(
                        [False, *np.asarray(line.triggered, dtype=np.bool_)[1:]],
                        dtype=np.bool_,
                    ),
                )
                for line in plan
            )
        self._pos = _OpenPosition(
            side=int(carried.side),
            entry_bar=0,
            entry_price=raw,
            plan=plan,
        )

    # ------------------------------------------------------------------
    # Next / per-bar event loop
    # ------------------------------------------------------------------

    def next(self) -> None:
        i = len(self.data) - 1
        ctx = self._ctx

        # --- Exits: risk plan first, then signal exit / flip -------------
        if (
            self._pos is not None
            and self._pending_exit is None
            and abs(self.position.size) > _FLAT_EPS
        ):
            # Risk exits are *resting orders*: they fill intra-bar on the very bar whose
            # range prints the touch — never a bar later — so evaluate the plan on the
            # current bar ``i``. A position can only be stopped/taken-profit on a bar whose
            # high/low printed *after* it existed, which ``first_risk_check_bar`` pins:
            # ``next_open`` fills at the entry bar's open (that bar is checkable), while a
            # close fill (``same_close``/``next_close``) only exposes the next bar onward.
            touched_fired: BtExitLine | None = None
            if i >= first_risk_check_bar(
                self._pos.entry_bar, cast(ExecutionTiming, ctx.timing)
            ):
                touched_due = [
                    line
                    for line in self._pos.plan
                    if line.index not in self._pos.spent
                    and line.level is not None
                    and bool(line.triggered[i])
                ]
                if touched_due:
                    # Several levels can trigger on one bar; the one the bar reached first
                    # wins (§4.7/§8) — ranked against this bar's open.
                    ranked = [
                        float(cast(np.ndarray, line.level)[i]) for line in touched_due
                    ]
                    pick = first_reached_exit(
                        ranked, open_price=float(self.data.open[0])
                    )
                    touched_fired = touched_due[0 if pick is None else pick]

            # Decision exits — level-less lines (TimeExit, trigger="close") and signal
            # closes/flips — are decided at the decision bar and executed on this bar.
            decision_idx = i - ctx.signal_bar_offset
            decision_fired: BtExitLine | _SignalExit | None = None
            if 0 <= decision_idx < ctx.data.n_bars:
                decision_due = [
                    line
                    for line in self._pos.plan
                    if line.index not in self._pos.spent
                    and line.level is None
                    and bool(line.triggered[decision_idx])
                ]
                if decision_due:
                    ranked = [float(self.data.close[-ctx.signal_bar_offset])] * len(
                        decision_due
                    )
                    pick = first_reached_exit(
                        ranked,
                        open_price=float(self.data.open[-ctx.signal_bar_offset]),
                    )
                    decision_fired = decision_due[0 if pick is None else pick]
            if decision_fired is None:
                side = self._pos.side
                if side == 1 and bool(self.data.long_exit[0]):
                    decision_fired = _SignalExit(action="long_exit")
                elif side == -1 and bool(self.data.short_exit[0]):
                    decision_fired = _SignalExit(action="short_exit")
                elif side == 1 and bool(self.data.short_entry[0]):
                    decision_fired = _SignalExit(action="long_exit")
                elif side == -1 and bool(self.data.long_entry[0]):
                    decision_fired = _SignalExit(action="short_exit")

            # Precedence (§9.4): under ``next_open`` a decision exit fills at this bar's
            # OPEN — ahead of any intra-bar move, so it pre-empts a stop/target the same
            # bar merely wicks through. The one exception is a *gap*: a level the open is
            # already at/beyond was crossed before the decision order could execute, so the
            # gapped risk exit fires at the open instead, labelled by its level rather than
            # the signal. Under a close fill the intra-bar touch happens first, so the
            # resting risk exit always wins over the close-decided signal.
            fired: BtExitLine | _SignalExit | None
            if ctx.fill_at_open:
                gapped = touched_fired is not None and self._touched_gapped_at_open(
                    touched_fired, i
                )
                if gapped and isinstance(decision_fired, _SignalExit):
                    # The open already crossed the level, so the resting stop/target fills
                    # there — ahead of the decision order that also executes at the open.
                    # Book it as a full close at the open labelled by the level (not
                    # "signal"), while still re-entering the flip leg the signal asked for.
                    fired = replace(
                        decision_fired, reason=cast(BtExitLine, touched_fired).reason
                    )
                elif gapped:
                    fired = touched_fired
                else:
                    fired = decision_fired if decision_fired is not None else touched_fired
            else:
                fired = touched_fired if touched_fired is not None else decision_fired

            if fired is not None:
                open_units = abs(self.position.size)
                fraction = float(fired.fraction)
                exit_qty = min(fraction * open_units, open_units)
                exit_qty = float(
                    floor_to_increment(exit_qty, ctx.inst.size_increment)
                )
                if exit_qty < ctx.inst.size_increment and exit_qty > _FLAT_EPS:
                    exit_qty = min(ctx.inst.size_increment, open_units)
                if exit_qty > _FLAT_EPS:
                    exit_side = -self._pos.side
                    # A *touched* risk exit fills at its own level, or at the bar open when
                    # the bar gaps through it — ``touched_fill_price`` is the single shared
                    # rule (§9.4 parity with every engine). ``level`` is None for level-less
                    # exits (TimeExit / trigger="close") and for signal closes, which
                    # correctly book bar-close pricing.
                    level_price = (
                        None
                        if isinstance(fired, _SignalExit) or fired.level is None
                        else touched_fill_price(
                            side=self._pos.side,
                            open_price=float(self.data.open[0]),
                            level=float(fired.level[i]),
                            target=(fired.reason == "take_profit"),
                            prior_level=level_in_force_at_open(
                                fired.level, bar=i, entry_bar=self._pos.entry_bar
                            ),
                        )
                    )
                    self._realize_exit_pnl(exit_side, exit_qty, level_price)
                    order = (
                        self.buy(size=exit_qty)
                        if exit_side == 1
                        else self.sell(size=exit_qty)
                    )
                    action = (
                        fired.action
                        if isinstance(fired, _SignalExit)
                        else f"exit_{fired.reason}"
                    )
                    # A signal exit is stamped on its decision bar; a risk exit is
                    # stamped on the bar whose close triggered it.
                    signal_bar = (
                        i - ctx.signal_bar_offset
                        if isinstance(fired, _SignalExit)
                        else i
                    )
                    pending_ts = (
                        ctx.pending_decision_ts
                        if isinstance(fired, _SignalExit)
                        and i == ctx.pending_execution_bar
                        else None
                    )
                    self.signal_records.append(
                        BtSignalRecord(
                            max(0, signal_bar) if pending_ts is not None else signal_bar,
                            action,
                            exit_side,
                            pending_ts,
                        )
                    )
                    if isinstance(fired, _SignalExit) and ctx.fill_at_open:
                        # ``next_open`` signal exit: it fills at this execution bar's open,
                        # exactly like ``_book_entry_synced`` books an entry. Book it now —
                        # before ``_maybe_entry`` appends the flip's entry record — so the
                        # folded ledger sees exit-then-entry in submission order. Going
                        # through ``notify_order`` (the next bar) would invert the pair.
                        self.order_records.append(
                            BtOrderRecord(
                                i,
                                i,
                                exit_side,
                                exit_qty,
                                self._snap_price(float(ctx.data.open[i])),
                                fired.reason,
                            )
                        )
                        self._synced_refs.add(order.ref)
                        self._pos = None
                    else:
                        self._pending_exit = {
                            "ref": order.ref,
                            "submit_bar": i,
                            "side": exit_side,
                            "size": exit_qty,
                            "reason": fired.reason,
                            "close_all": isinstance(fired, _SignalExit),
                            "level_price": level_price,
                        }
                        self._ube_orders[order.ref] = {
                            "kind": "exit",
                            "submit_bar": i,
                            "side": exit_side,
                            "size": exit_qty,
                            "reason": fired.reason,
                            "level_price": level_price,
                        }
                        if not isinstance(fired, _SignalExit):
                            self._pos.spent.add(fired.index)

        # --- Entries (fresh, or the flip leg of the exit above) ----------
        if self._pending_entry is None and (
            self._pending_exit is None
            or (
                self._pending_exit.get("close_all") is True
                and self._pending_exit["submit_bar"] == i
            )
        ):
            self._maybe_entry(i)

    def _touched_gapped_at_open(self, line: BtExitLine, bar: int) -> bool:
        """Whether ``line``'s level was already crossed by this bar's open (a real gap).

        The crossing test uses the level in force at the open — the prior bar's — so a
        path-dependent level that ratcheted past the open after it printed is not
        mistaken for a gap. On the position's first bar nothing was resting yet, so the
        open cannot have gapped it.
        """
        pos = self._pos
        if pos is None or line.level is None:
            return False
        prior = level_in_force_at_open(line.level, bar=bar, entry_bar=pos.entry_bar)
        if prior is None:
            return False
        return level_crossed_at_open(
            side=pos.side,
            open_price=float(self.data.open[0]),
            level=prior,
            target=line.reason == "take_profit",
        )

    def _maybe_entry(self, i: int) -> None:
        pos = self._pos
        pos_flat = pos is None or abs(self.position.size) < _FLAT_EPS
        if pos_flat:
            if bool(self.data.long_entry[0]):
                self._submit_entry(i, 1)
            elif bool(self.data.short_entry[0]):
                self._submit_entry(i, -1)
        elif pos is not None and pos.side == 1 and bool(self.data.short_entry[0]):
            self._submit_entry(i, -1)
        elif pos is not None and pos.side == -1 and bool(self.data.long_entry[0]):
            self._submit_entry(i, 1)

    def _submit_entry(self, i: int, side: int) -> None:
        qty = self._target_quantity(side)
        if qty <= _FLAT_EPS:
            return
        self._check_affordable(side, qty)
        order = self.buy(size=qty) if side == 1 else self.sell(size=qty)
        self.signal_records.append(
            BtSignalRecord(
                (
                    max(0, i - self._ctx.signal_bar_offset)
                    if i == self._ctx.pending_execution_bar
                    else i - self._ctx.signal_bar_offset
                ),
                "long_entry" if side == 1 else "short_entry",
                side,
                (
                    self._ctx.pending_decision_ts
                    if i == self._ctx.pending_execution_bar
                    else None
                ),
            )
        )
        self._pending_entry = {
            "ref": order.ref,
            "submit_bar": i,
            "side": side,
            "size": qty,
        }
        self._ube_orders[order.ref] = {
            "kind": "entry",
            "submit_bar": i,
            "side": side,
            "size": qty,
        }
        # ``next_open``: the entry fills at this bar's open, so it exists for this bar's
        # high/low. Book it now (backtrader would only reach ``notify_order`` on the next
        # bar) and check this bar for a touched exit, so an entry-bar stop/target fires on
        # the entry bar like the vectorbt/nautilus folds. The broker still executes the
        # order at the next bar's open; ``notify_order`` skips the duplicate.
        if self._ctx.fill_at_open:
            self._book_entry_synced(order.ref, i, side, qty)

    def _book_entry_synced(self, ref: int, i: int, side: int, qty: float) -> None:
        """Book a ``next_open`` entry at ``open[i]`` and check the entry bar for a touch."""
        ctx = self._ctx
        price = self._snap_price(float(ctx.data.open[i]))
        self.order_records.append(BtOrderRecord(i, i, side, qty, price, None))
        plan = build_exit_plan(
            ctx.exits,
            ctx.data,
            side=side,
            entry_price=float(slipped_price(price, side, ctx.slip)),
            entry_bar=i,
            atr_map=ctx.atr_map,
        )
        self._pos = _OpenPosition(
            side=side, entry_bar=i, entry_price=price, plan=plan
        )
        self._pending_entry = None
        self._synced_refs.add(ref)
        self._check_entry_bar_risk(i, side, qty)

    def _check_entry_bar_risk(self, i: int, side: int, qty: float) -> None:
        """Fire a risk exit touched on the ``next_open`` entry bar itself.

        The position exists from ``open[i]``, so bar ``i``'s range is checkable
        (:func:`first_risk_check_bar` returns the entry bar under ``next_open``). The
        entry and this exit both fill at bar ``i + 1``'s broker open, so the broker nets to
        the surviving size while the folded ledger books the realistic prices — the entry
        at ``open[i]`` and the touched exit at its level (or the gapped open).
        """
        ctx = self._ctx
        pos = self._pos
        if pos is None or i < first_risk_check_bar(
            pos.entry_bar, cast(ExecutionTiming, ctx.timing)
        ):
            return
        # Only *touched* lines (a real level) can fire on the entry bar. A decision-form
        # exit (TimeExit / trigger="close") is evaluated at its decision bar on the normal
        # path — never against the entry bar's own close, which under ``next_open`` is a
        # decision that executes a bar later.
        due = [
            line
            for line in pos.plan
            if line.level is not None and bool(line.triggered[i])
        ]
        if not due:
            return
        ranked = [
            float(line.level[i])
            if line.level is not None
            else float(self.data.close[0])
            for line in due
        ]
        pick = first_reached_exit(ranked, open_price=float(self.data.open[0]))
        fired = due[0 if pick is None else pick]
        fraction = float(fired.fraction)
        exit_qty = float(
            floor_to_increment(min(fraction * qty, qty), ctx.inst.size_increment)
        )
        if exit_qty < ctx.inst.size_increment and exit_qty > _FLAT_EPS:
            exit_qty = min(ctx.inst.size_increment, qty)
        if exit_qty <= _FLAT_EPS:
            return
        exit_side = -side
        level_price = (
            None
            if fired.level is None
            else touched_fill_price(
                side=side,
                open_price=float(self.data.open[0]),
                level=float(fired.level[i]),
                target=(fired.reason == "take_profit"),
                # The entry bar itself: the position just opened at this bar's open, so
                # nothing was resting at the open to be gapped. A path-dependent level
                # (e.g. a trailing stop) that has since ratcheted past the open fills at
                # its ratcheted level, not the open.
                prior_level=None,
            )
        )
        self._realize_exit_pnl(exit_side, exit_qty, level_price)
        close_order = (
            self.buy(size=exit_qty) if exit_side == 1 else self.sell(size=exit_qty)
        )
        self._synced_refs.add(close_order.ref)
        self.order_records.append(
            BtOrderRecord(
                i,
                i,
                exit_side,
                exit_qty,
                level_price if level_price is not None else self._snap_price(
                    float(ctx.data.open[i])
                ),
                fired.reason,
            )
        )
        self.signal_records.append(
            BtSignalRecord(i, f"exit_{fired.reason}", exit_side, None)
        )
        pos.spent.add(fired.index)
        if fraction >= 1.0 - 1e-12:
            self._pos = None

    # ------------------------------------------------------------------
    # Order lifecycle
    # ------------------------------------------------------------------

    def notify_order(self, order: Any) -> None:
        if order.status in (Order.Margin, Order.Rejected, Order.Canceled):
            status = order.Status[order.status]
            raise EngineError(
                f"backtrader order rejected in broker ({status}): "
                f"ordref={order.ref} side={'buy' if order.isbuy() else 'sell'} "
                f"size={order.created.size} price={order.created.price}"
            )
        if order.status is not Order.Completed:
            return
        # ``next_open`` entry / entry-bar exit: already booked synchronously on its own
        # bar. The broker fill only moves its internal position (which the fold ignores).
        if order.ref in self._synced_refs:
            self._synced_refs.discard(order.ref)
            self._ube_orders.pop(order.ref, None)
            return
        meta = self._ube_orders.pop(order.ref, None)
        if meta is None:
            return
        ctx = self._ctx
        submit_bar = int(meta["submit_bar"])
        fill_bar = submit_bar  # same-bar close fills (§9.4 parity with the references)
        side = int(meta["side"])
        qty = abs(float(order.executed.size))
        # Bar-synchronous pricing: the folded ledger fills a market order on the *submit*
        # (execution) bar — at its open for ``next_open``, its close otherwise — not at
        # the broker's internal next-bar-open execution, so re-stamp the price here
        # (snapped to the instrument's price grid like the reference's ingested bars).
        raw = (
            float(ctx.data.open[submit_bar])
            if ctx.fill_at_open
            else float(ctx.data.close[submit_bar])
        )
        price = self._snap_price(raw)
        if meta["kind"] == "entry":
            self.order_records.append(
                BtOrderRecord(submit_bar, fill_bar, side, qty, price, None)
            )
            plan = build_exit_plan(
                ctx.exits,
                ctx.data,
                side=side,
                entry_price=float(slipped_price(price, side, ctx.slip)),
                entry_bar=fill_bar,
                atr_map=ctx.atr_map,
            )
            self._pos = _OpenPosition(
                side=side,
                entry_bar=fill_bar,
                entry_price=price,
                plan=plan,
            )
            self._pending_entry = None
        else:
            # A touched risk exit is booked at its own raw level, not at the submit bar's
            # close — §9.4 parity with the reference. The fold applies slippage exactly
            # once, like every other fill; slipping here would apply it twice. Signal
            # closes and level-less exits keep the bar-close ``price`` stamped above.
            level_price = meta.get("level_price")
            if level_price is not None:
                price = float(level_price)
            self.order_records.append(
                BtOrderRecord(
                    submit_bar,
                    fill_bar,
                    side,
                    qty,
                    price,
                    meta.get("reason"),
                )
            )
            self._pending_exit = None
            if self._pos is not None and abs(self.position.size) < _FLAT_EPS:
                self._pos = None

    def stop(self) -> None:
        """Realize an order still in flight on the final bar; otherwise hold the position open.

        backtrader's broker executes a market order at the *next* bar's open, so an order
        submitted on the very last bar cannot fill through the broker within the run. The
        reference fills it at the same bar's close, so an exit or entry still in flight is
        booked here at the raw final close (the fold applies slippage like every other
        fill); an exit keeps its reason and any remaining open quantity is held (partial
        scale-outs). This holds for both a standalone backtest and a paper seam window —
        the carried position continues into the next window from the fill bar, exactly as
        the reference backends carry it, so the windowed ledger is identical to a single
        full-window run.

        Any remaining open quantity with no exit signal is *not* force-closed — the
        references leave a position with no exit signal open (realized PnL 0), so the
        fold's running net stays non-zero and the ledger reproduces an open mark-to-market
        row.
        """
        last = self._ctx.data.n_bars - 1
        close_price = self._raw_fill_price()
        pending = self._pending_exit
        if pending is not None:
            # Book an in-flight exit at the raw price ``notify_order`` would have used: a
            # touched risk exit at its own level (the fold slips it once, so a seam-bar
            # touch keeps §9.4 parity with the full run), a signal close or level-less
            # exit at the snapped final close.
            level_price = pending.get("level_price")
            exit_price = (
                close_price if level_price is None else float(level_price)
            )
            self.order_records.append(
                BtOrderRecord(
                    last,
                    last,
                    int(pending["side"]),
                    float(pending["size"]),
                    exit_price,
                    pending.get("reason"),
                )
            )
            self._pending_exit = None
            if abs(self.position.size) - float(pending["size"]) <= _FLAT_EPS:
                self._pos = None
        pending_entry = self._pending_entry
        if pending_entry is not None:
            self.order_records.append(
                BtOrderRecord(
                    last,
                    last,
                    int(pending_entry["side"]),
                    float(pending_entry["size"]),
                    close_price,
                    None,
                )
            )
            self._pending_entry = None