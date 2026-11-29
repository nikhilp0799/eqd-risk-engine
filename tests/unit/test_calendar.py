import datetime as dt

from eqdrisk.marketdata.calendar import (
    is_trading_day,
    last_n_trading_days,
    session_close,
    trading_days,
    year_fraction,
)


def test_weekend_and_holiday_excluded():
    assert not is_trading_day(dt.date(2026, 1, 1))  # New Year's Day
    assert not is_trading_day(dt.date(2026, 8, 22))  # Saturday
    assert is_trading_day(dt.date(2026, 8, 20))  # ordinary Thursday


def test_trading_days_excludes_weekends():
    days = trading_days(dt.date(2026, 8, 17), dt.date(2026, 8, 21))
    assert days == [
        dt.date(2026, 8, 17),
        dt.date(2026, 8, 18),
        dt.date(2026, 8, 19),
        dt.date(2026, 8, 20),
        dt.date(2026, 8, 21),
    ]


def test_last_n_trading_days_returns_n_days_ending_on_asof():
    days = last_n_trading_days(dt.date(2026, 8, 20), 5)
    assert len(days) == 5
    assert days[-1] == dt.date(2026, 8, 20)
    assert days == sorted(days)


def test_year_fraction_act_365f():
    assert year_fraction(dt.date(2026, 1, 1), dt.date(2027, 1, 1)) == 365 / 365.0


def test_session_close_is_the_earlier_of_the_snap_time_and_a_half_day_close():
    """2026-11-27 and 2026-12-24 close at 13:00; an ordinary day keeps 16:00."""
    snap = dt.time(16, 0)
    assert session_close(dt.date(2026, 11, 27), snap) == dt.time(13, 0)
    assert session_close(dt.date(2026, 12, 24), snap) == dt.time(13, 0)
    assert session_close(dt.date(2026, 11, 25), snap) == snap
    assert session_close(dt.date(2026, 11, 26), snap) == snap  # holiday: no session
    assert session_close(dt.date(2026, 11, 25), dt.time(15, 0)) == dt.time(15, 0)
