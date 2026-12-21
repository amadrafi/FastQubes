"""The timer's rules (csTimer / WCA), played with explicit times."""

import pytest

from mlcube.web.timer import (
    ATTEMPT,
    CANCEL,
    HOLD,
    READY,
    START,
    STOP,
    Timer,
    inspection_penalty,
)


def _solve(timer: Timer, t0: float, hold: float = 0.5, time: float = 10.0):
    """Press at t0, release after ``hold``, stop ``time`` later."""
    events = timer.press(t0) + timer.release(t0 + hold) + timer.press(t0 + hold + time)
    timer.release(t0 + hold + time + 0.1)
    return events


# ------------------------------------------------------------------ without inspection
def test_hold_ready_start_stop():
    t = Timer(hold_time=0.3)
    assert t.phase == "idle"
    assert t.press(1.0) == [ATTEMPT, HOLD]
    assert t.phase == "holding" and t.attempt_start == 1.0
    assert t.tick(1.2) == [] and t.phase == "holding"
    assert t.tick(1.3) == [READY] and t.phase == "ready"
    assert t.tick(1.4) == []  # once
    assert t.release(1.5) == [START]
    assert t.phase == "running" and t.started == 1.5
    assert t.elapsed(3.0) == pytest.approx(1.5)
    assert t.press(13.75) == [STOP]
    assert t.phase == "stopped"
    r = t.result
    assert r.time == pytest.approx(12.25) and r.penalty == "" and r.inspection is None
    assert (r.start, r.stop) == (1.5, 13.75)
    assert t.elapsed(99.0) == pytest.approx(12.25)  # the final time stays
    assert r.to_dict() == {"time": pytest.approx(12.25), "penalty": ""}


def test_release_before_hold_time_goes_back():
    t = Timer(hold_time=0.3)
    assert t.press(1.0) == [ATTEMPT, HOLD]
    assert t.release(1.2) == [CANCEL]
    assert t.phase == "idle" and t.attempt_start is None


def test_release_turns_ready_without_a_tick():
    """Ticks come with frames; a release after the hold time starts the timer even if none came."""
    t = Timer(hold_time=0.3)
    t.press(1.0)
    assert t.release(1.31) == [READY, START]
    assert t.started == 1.31


def test_zero_hold_time_is_ready_at_once():
    t = Timer(hold_time=0.0)
    assert t.press(1.0) == [ATTEMPT, HOLD, READY]
    assert t.release(1.01) == [START]


def test_early_release_after_a_solve_goes_back_to_stopped_with_its_result():
    t = Timer()
    _solve(t, 0.0)
    first = t.result
    assert t.press(30.0) == [ATTEMPT, HOLD] and t.phase == "holding"
    assert t.elapsed(30.1) == 0.0
    assert t.release(30.1) == [CANCEL]
    assert t.phase == "stopped" and t.result == first
    assert t.elapsed(31.0) == pytest.approx(10.0)


def test_next_attempt_from_stopped():
    t = Timer()
    _solve(t, 0.0, time=10.0)
    assert t.press(30.0) == [ATTEMPT, HOLD]
    assert t.result is not None  # shown until the timer starts again
    assert t.release(30.5) == [READY, START]
    assert t.result is None and t.phase == "running"
    assert t.press(38.5) == [STOP]
    assert t.result.time == pytest.approx(8.0)


def test_key_repeat_is_ignored():
    t = Timer()
    t.press(1.0)
    assert t.press(1.1) == [] and t.press(1.4) == []  # the browser repeats a held key
    assert t.tick(1.4) == [READY]
    assert t.release(1.5) == [START]


def test_holding_the_stop_key_does_not_start_the_next_attempt():
    t = Timer()
    t.press(1.0)
    t.release(1.5)
    assert t.press(10.0) == [STOP]
    assert t.press(10.5) == [] and t.press(11.0) == []  # still held: repeats
    assert t.phase == "stopped"
    assert t.release(11.2) == []
    assert t.press(12.0) == [ATTEMPT, HOLD]  # a new press after the release counts


def test_any_press_stops_and_release_after_stop_does_nothing():
    t = Timer()
    t.press(0.0)
    t.release(0.5)
    t.press(5.0)
    assert t.release(5.1) == [] and t.phase == "stopped"


def test_escape():
    t = Timer()
    t.press(0.0)
    assert t.escape(0.1) == [CANCEL] and t.phase == "idle"
    assert t.release(0.2) == []  # the space key comes up later: nothing
    assert t.phase == "idle"
    t.press(1.0)
    t.tick(1.4)
    assert t.phase == "ready"
    assert t.escape(1.5) == [CANCEL] and t.phase == "idle"
    t.release(1.6)
    t.press(2.0)
    t.release(2.5)
    assert t.escape(3.0) == [] and t.phase == "running"  # ignored while running
    t.press(4.0)
    assert t.escape(4.1) == [] and t.phase == "stopped"


def test_escape_after_a_solve_clears_the_result():
    t = Timer()
    _solve(t, 0.0)
    t.press(20.0)
    assert t.escape(20.1) == [CANCEL]
    assert t.phase == "idle" and t.result is None and t.elapsed(21.0) == 0.0


def test_settings_change_between_attempts():
    t = Timer(inspection=False)
    _solve(t, 0.0)
    t.inspection = True
    assert t.press(20.0) == [] and t.phase == "stopped"
    assert t.release(20.1) == [ATTEMPT] and t.phase == "inspecting"
    t.hold_time = 1.0
    t.press(25.0)
    assert t.tick(25.5) == [] and t.tick(26.0) == [READY]


# ------------------------------------------------------------------ with inspection
def test_inspection_flow():
    t = Timer(inspection=True, hold_time=0.3)
    assert t.press(1.0) == [] and t.phase == "idle"  # starts at the release
    assert t.release(1.2) == [ATTEMPT]
    assert t.phase == "inspecting" and t.inspection_start == 1.2 and t.attempt_start == 1.2
    assert t.inspection_used(5.2) == pytest.approx(4.0)
    assert t.penalty_now(5.2) == ""
    assert t.press(9.0) == [HOLD] and t.phase == "holding"
    assert t.inspection_used(9.1) == pytest.approx(7.9)  # keeps counting while holding
    assert t.tick(9.3) == [READY]
    assert t.release(9.5) == [START]
    assert t.inspection_used(30.0) == pytest.approx(8.3)  # fixed once started
    assert t.press(19.5) == [STOP]
    r = t.result
    assert r.time == pytest.approx(10.0) and r.penalty == "" and r.inspection == pytest.approx(8.3)


def test_early_release_in_inspection_goes_back_to_inspecting():
    t = Timer(inspection=True)
    t.press(0.0)
    t.release(0.1)
    t.press(3.0)
    assert t.release(3.1) == [] and t.phase == "inspecting"  # no cancel: still inspecting
    assert t.attempt_start == 0.1
    t.press(4.0)
    assert t.release(4.5) == [READY, START]


@pytest.mark.parametrize(
    ("start_after", "penalty"),
    [
        (14.9, ""),
        (15.0, ""),
        (15.01, "+2"),
        (16.9, "+2"),
        (17.0, "+2"),
        (17.01, "DNF"),
        (30, "DNF"),
    ],
)
def test_inspection_penalties(start_after, penalty):
    t = Timer(inspection=True, hold_time=0.3)
    t.press(0.0)
    t.release(0.0)
    t.press(start_after - 0.5)
    assert t.release(start_after) == [READY, START]
    assert t.penalty_now(start_after + 50) == penalty
    t.press(start_after + 10)
    assert t.result.penalty == penalty
    assert t.result.time == pytest.approx(10.0)
    assert t.result.inspection == pytest.approx(start_after)


def test_penalty_shown_during_inspection():
    t = Timer(inspection=True)
    t.press(0.0)
    t.release(0.0)
    assert t.penalty_now(14.0) == ""
    assert t.penalty_now(16.0) == "+2"
    assert t.penalty_now(18.0) == "DNF"
    assert t.phase == "inspecting"  # 17 s passing does not end the attempt
    t.press(20.0)
    t.release(20.5)
    t.press(25.5)
    assert t.result.penalty == "DNF" and t.result.time == pytest.approx(5.0)


def test_escape_cancels_inspection():
    t = Timer(inspection=True)
    t.press(0.0)
    t.release(0.1)
    assert t.escape(2.0) == [CANCEL]
    assert t.phase == "idle" and t.inspection_used(3.0) is None
    t.press(4.0)
    t.release(4.1)
    t.press(5.0)
    assert t.escape(5.1) == [CANCEL]  # from holding during inspection, too
    assert t.phase == "idle"


def test_inspection_again_after_a_solve():
    t = Timer(inspection=True)
    t.press(0.0)
    t.release(0.0)
    t.press(5.0)
    t.release(5.5)
    t.press(15.5)
    t.release(15.6)
    assert t.phase == "stopped" and t.result.time == pytest.approx(10.0)
    t.press(20.0)
    assert t.phase == "stopped" and t.result is not None
    assert t.release(20.2) == [ATTEMPT]
    assert t.phase == "inspecting" and t.result is None


def test_release_without_press_does_nothing():
    t = Timer(inspection=True)
    assert t.release(1.0) == [] and t.phase == "idle"
    t = Timer()
    assert t.release(1.0) == [] and t.phase == "idle"


def test_in_attempt():
    t = Timer()
    assert not t.in_attempt
    t.press(0.0)
    assert t.in_attempt
    t.release(1.0)
    assert t.in_attempt
    t.press(2.0)
    assert not t.in_attempt


def test_inspection_penalty_function():
    assert inspection_penalty(None) == ""
    assert inspection_penalty(15.0) == ""
    assert inspection_penalty(15.5) == "+2"
    assert inspection_penalty(17.5) == "DNF"
