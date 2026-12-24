import pytest

from mlcube.analytics.stats import DNF, running, session_stats, trimmed

INF = float("inf")
EMPTY = {
    "count": 0, "best": None, "worst": None, "mean": None,
    "ao5": None, "ao12": None, "ao50": None, "ao100": None,
    "best_ao5": None, "best_ao12": None, "best_ao50": None, "best_ao100": None,
}  # fmt: skip


def test_trimmed_is_five_percent_rounded_up():
    assert [trimmed(n) for n in (5, 12, 50, 100)] == [1, 1, 3, 5]


def test_no_solves():
    assert session_stats([]) == EMPTY
    assert session_stats([None, None]) == EMPTY  # untimed solves are skipped


def test_five_solves():
    s = session_stats([10.0, 12.0, 11.0, 13.0, 9.0])
    assert s["count"] == 5 and s["best"] == 9.0 and s["worst"] == 13.0
    assert s["mean"] == pytest.approx(11.0)
    assert s["ao5"] == pytest.approx(11.0)  # 9 and 13 dropped: (10 + 12 + 11) / 3
    assert s["best_ao5"] == pytest.approx(11.0)
    assert s["ao12"] is None and s["best_ao12"] is None
    assert list(s) == list(EMPTY)  # the contract's keys, in its order


def test_untimed_solves_are_skipped():
    assert session_stats([10.0, None, 12.0, 11.0, None, 13.0, 9.0]) == session_stats(
        [10.0, 12.0, 11.0, 13.0, 9.0]
    )


def test_one_dnf_is_dropped_as_the_worst():
    s = session_stats([10.0, INF, 11.0, 13.0, 9.0])
    assert s["ao5"] == pytest.approx((10 + 11 + 13) / 3)  # 9 and the DNF dropped
    assert s["best"] == 9.0 and s["worst"] == DNF
    assert s["mean"] == pytest.approx((10 + 11 + 13 + 9) / 4)  # over the non-DNF ones
    assert s["count"] == 5


def test_two_dnfs_make_an_ao5_dnf():
    s = session_stats([10.0, INF, 11.0, INF, 9.0])
    assert s["ao5"] == DNF and s["best_ao5"] == DNF


def test_current_and_best_average():
    s = session_stats([10.0, 12.0, 11.0, 13.0, 9.0, 8.0])
    assert s["ao5"] == pytest.approx((12 + 11 + 9) / 3)  # the latest five: 8 and 13 dropped
    assert s["best_ao5"] == pytest.approx(min(11.0, 32 / 3))
    s = session_stats([9.0, 9.0, 9.0, 9.0, 9.0, INF, INF])
    assert s["ao5"] == DNF and s["best_ao5"] == pytest.approx(9.0)


def test_plus_two_is_already_in_the_result():
    # 12 + 2 is now the worst: 9 and 14 dropped
    assert session_stats([10.0, 12.0 + 2, 11.0, 13.0, 9.0])["ao5"] == pytest.approx(34 / 3)


def test_ao12():
    times = [float(t) for t in range(1, 13)]
    assert session_stats(times)["ao12"] == pytest.approx(sum(range(2, 12)) / 10)
    one = session_stats([*times[:11], INF])
    assert one["ao12"] == pytest.approx(sum(range(2, 12)) / 10)  # the DNF dropped as worst
    assert session_stats([*times[:10], INF, INF])["ao12"] == DNF
    longer = session_stats([*times, 1.0])  # 13: the latest twelve are 2..12 and 1
    assert longer["ao12"] == pytest.approx(sum(range(2, 12)) / 10)
    assert longer["best_ao12"] == pytest.approx(sum(range(2, 12)) / 10)


def test_ao50_drops_three_each_end():
    times = [float(t) for t in range(1, 51)]
    assert session_stats(times)["ao50"] == pytest.approx(sum(range(4, 48)) / 44)
    three = session_stats([*times[:47], INF, INF, INF])
    assert three["ao50"] == pytest.approx(sum(range(4, 48)) / 44)
    assert session_stats([*times[:46], INF, INF, INF, INF])["ao50"] == DNF
    assert session_stats(times[:49])["ao50"] is None


def test_ao100_drops_five_each_end():
    times = [float(t) for t in range(100, 0, -1)]
    s = session_stats(times)
    assert s["ao100"] == pytest.approx(sum(range(6, 96)) / 90) == s["best_ao100"]
    assert session_stats([*times[:94], *[INF] * 6])["ao100"] == DNF
    assert s["best_ao5"] == pytest.approx(3.0) == s["ao5"]  # the latest five: 5 4 3 2 1


def test_all_dnf():
    s = session_stats([INF, INF])
    assert s["best"] == DNF and s["worst"] == DNF and s["mean"] is None and s["count"] == 2


def test_running_averages_keep_their_place():
    assert running([10.0, 12.0], 5) == [None, None]
    out = running([10.0, 12.0, 11.0, 13.0, 9.0, INF, INF], 5)
    assert out[:4] == [None] * 4 and out[4] == pytest.approx(11.0)
    assert out[5] == pytest.approx(12.0)  # one DNF is dropped as the worst
    assert out[6] == DNF
    assert running([], 12) == []
