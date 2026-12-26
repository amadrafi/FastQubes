import numpy as np
import pytest

from mlcube.moves.sequence import (
    BLOCKS,
    FIRST,
    FPS,
    Heard,
    SequenceDecoder,
    SequenceModel,
    align_tokens,
    build_sequence_net,
    context_of,
    decode,
    join_doubles,
    mix,
    move_prior,
    on_clock,
    read_out,
    save_weights,
)
from mlcube.moves.tokens import BLANK, N_TOKENS, token


def _probs(symbols):
    p = np.full((len(symbols), N_TOKENS), 0.001)
    p[np.arange(len(symbols)), symbols] = 0.9
    return p


def test_read_out_merges_repeats_and_drops_blanks():
    heard = read_out(_probs([0, 0, 5, 5, 5, 0, 5, 9, 9, 0]), offset=100)
    assert [(h.token, h.first, h.last) for h in heard] == [
        (5, 102, 104), (5, 106, 106), (9, 107, 108)]  # fmt: skip
    assert read_out(_probs([0] * 5)) == []


@pytest.mark.parametrize("blocks", [BLOCKS, ((1, 5), (2, 5), (3, 5), (1, 3))])
def test_network_sees_only_its_context(blocks):
    torch = pytest.importorskip("torch")
    net = build_sequence_net(6, width=16, blocks=blocks).eval()
    x = torch.randn(1, 6, 60)
    with torch.no_grad():
        before = net(x)
        x[:, :, 30] += 5
        changed = (net(x) - before).abs().amax(1)[0] > 1e-6
    assert before.shape == (1, N_TOKENS, 60)
    seen = np.flatnonzero(changed.numpy())
    assert seen.min() == 30 - context_of(blocks) and seen.max() == 30 + context_of(blocks)


class EchoModel:
    """A stand-in network: each frame's one feature is the symbol to write."""

    context = 7

    def probabilities(self, features):
        return _probs(features[:, 0].astype(int))

    def middle(self, features):
        return self.probabilities(features)[self.context]


def test_streaming_gives_the_same_moves_as_reading_the_whole_clip():
    symbols = [0] * 5 + [7] * 3 + [0] * 2 + [7] * 2 + [12] * 4 + [0] * 3 + [3]
    dec, out, when = SequenceDecoder(EchoModel()), [], []
    for i, s in enumerate(symbols):
        new = dec.update(np.array([float(s)]), i / 60)
        out += new
        when += [i] * len(new)
    out += dec.flush()
    want = read_out(_probs(symbols))
    assert [m[0] for m in out] == [h.token for h in want] == [7, 7, 12, 3]
    assert [round(m[1] * 60) for m in out] == [h.first for h in want]
    assert when[0] == 8 + EchoModel.context  # once it has ended, plus the context
    assert dec.update(np.array([0.0]), 9.0) == []  # flushed: ready for a new clip
    assert BLANK == 0


def _uneven(n, fps, seed=0):
    """Frame times as a webcam's: up to 3 ms early or late."""
    return np.arange(n) / fps + np.random.default_rng(seed).uniform(-0.003, 0.003, n)


def test_a_60_fps_stream_is_left_alone():
    times = _uneven(300, FPS)
    times[100:] += 2 / FPS  # frames lost now and then are not a slow camera
    times[200:] += 1.0
    a, b, w = on_clock(times)
    assert (a == np.arange(300)).all() and (b == a).all() and not w.any()
    assert len(on_clock(times[:0])[0]) == 0 and len(on_clock(times[:1])[0]) == 1
    dec = SequenceDecoder(EchoModel())
    for i, t in enumerate(times):
        dec.update(np.array([float(i % 3)]), t)
    dec.flush()
    assert [t for t, *_ in dec.log] == list(times)


@pytest.mark.parametrize("fps", [15, 24, 30, 33])
def test_a_slow_cameras_frames_are_put_on_a_60_hz_clock(fps):
    times = _uneven(200, fps)
    times[120:] += 0.5  # the cube was lost here: a hole stays one
    rows = a, b, _ = on_clock(times)
    clock = mix(times, rows)
    steps = np.diff(clock)
    assert np.sort(steps)[-1] > 0.5 and np.sort(steps)[-2] < 0.026
    assert np.median(steps) == pytest.approx(1 / FPS, abs=0.005)
    assert (clock[a == b] == times).all()  # every frame is there, as it is
    x = np.arange(400, dtype=np.float32).reshape(200, 2)
    assert mix(x, rows).dtype == np.float32 and (mix(x, rows)[a == b] == x).all()
    assert len(on_clock(clock)[0]) == len(clock)  # twice changes nothing more


@pytest.mark.parametrize("n", [3, FIRST, FIRST + 1, 90])
def test_a_slow_stream_is_read_as_the_whole_clip_on_the_clock(n):
    times = _uneven(n, 30)
    x = np.random.default_rng(1).normal(size=(n, 1))

    class Watch(EchoModel):
        def middle(self, features):
            return _probs([0])[0]

    dec = SequenceDecoder(Watch())
    for f, t in zip(x, times, strict=True):
        dec.update(f, t)
    dec.flush()
    rows = on_clock(times)
    assert np.allclose([t for t, *_ in dec.log], mix(times, rows))
    assert np.allclose([f for *_, f in dec.log], mix(x, rows), atol=2e-3)  # kept as float16


def test_a_turn_filmed_at_30_fps_reaches_the_network_as_long_as_at_60():
    """A network that hears a move only in at least three frames, as one trained at 60 fps."""

    class Long(EchoModel):
        def middle(self, features):
            on = features[self.context - 1 : self.context + 2, 0] >= 0.4
            return _probs([7 if on.all() else 0])[0]

    for step in (1, 2):  # 60 fps, 30 fps
        level = np.array([0.0] * 20 + [1.0] * 4 + [0.0] * 20)
        dec, out = SequenceDecoder(Long()), []
        for i in range(0, len(level), step):
            out += dec.update(level[i : i + 1], i / 60)
        assert [m[0] for m in out + dec.flush()] == [7]


def test_align_places_known_moves_where_the_network_hears_them():
    p = _probs([0, 0, 5, 5, 0, 5, 9, 0, 0])
    got = align_tokens(p, [5, 5, 9])
    assert [(h.token, h.first, h.last) for h in got] == [(5, 2, 3), (5, 5, 5), (9, 6, 6)]
    assert all(h.score > 0.8 for h in got)


def test_align_uses_the_known_order_where_the_network_is_unsure():
    p = _probs([0, 0, 5, 0, 0, 0, 0, 9, 0])
    p[4, 7] = 0.3  # a move it half hears, and would not write down by itself
    got = align_tokens(p, [5, 7, 9])
    assert [(h.token, h.first) for h in got] == [(5, 2), (7, 4), (9, 7)]
    assert got[1].score < 0.5
    with pytest.raises(ValueError, match="do not fit"):
        align_tokens(_probs([0, 0]), [5, 6, 7])


def test_two_quick_flicks_are_one_double():
    q, other, double = token(0, [0], 1), token(2, [-1], 1), token(0, [0], 2)
    heard = [Heard(q, 0, 2, 0.9), Heard(q, 9, 10, 0.8), Heard(other, 14, 15, 0.9),
             Heard(q, 20, 21, 0.9), Heard(q, 60, 61, 0.9), Heard(double, 64, 66, 0.9)]  # fmt: skip
    got = join_doubles(heard, gap=12)
    assert [h.token for h in got] == [double, other, q, q, double]
    assert (got[0].first, got[0].last, got[0].score) == (0, 10, 0.8)
    three = join_doubles([Heard(q, i, i, 1.0) for i in (0, 5, 10)], gap=12)
    assert [h.token for h in three] == [double, q]


def test_decode_without_a_prior_is_reading_the_best_symbols():
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = rng.dirichlet(np.full(N_TOKENS, 0.1), size=30)
        want = [(h.token, h.first, h.last) for h in read_out(p)]
        assert [(h.token, h.first, h.last) for h in decode(p)] == want


def test_the_prior_drops_a_doubtful_move_that_undoes_the_last():
    r, back, u = token(0, [1], 1), token(0, [1], -1), token(1, [-1], 1)
    p = _probs([0, r, r, 0, 0, back, 0, 0, u, 0])
    p[5] = 0.001
    p[5, back], p[5, BLANK] = 0.5, 0.4  # just above "nothing"
    assert [h.token for h in decode(p)] == [r, back, u]
    assert [h.token for h in decode(p, move_prior(undo=-2))] == [r, u]
    assert [h.token for h in decode(p, move_prior(insert=-1))] == [r, u]
    clear = _probs([0, r, r, 0, 0, back, back, 0, u, 0])
    assert [h.token for h in decode(clear, move_prior(undo=-2))] == [r, back, u]
    w = move_prior(undo=-2, again=-1)
    assert w[r, back - 1] == -2 and w[r, r - 1] == 0 and w[r, token(0, [1], 2) - 1] == -1
    assert w[0].max() == 0 and w[r, u - 1] == 0


class HalfSure(EchoModel):
    """Like EchoModel, but only half sure of symbol 9 (0.4 nothing)."""

    def probabilities(self, features):
        p = _probs(features[:, 0].astype(int))
        doubt = features[:, 0] == 9
        p[doubt, 9], p[doubt, BLANK] = 0.5, 0.4
        return p

    def middle(self, features):
        return self.probabilities(features)[self.context]


def test_weighing_nothing_more_drops_a_half_heard_move():
    symbols = [0] * 3 + [7] * 2 + [0] * 3 + [9] * 2 + [0] * 3
    for blank, want in ((1.0, [7, 9]), (1.5, [7])):
        dec = SequenceDecoder(HalfSure(), blank)
        out = [m for i, s in enumerate(symbols) for m in dec.update(np.array([float(s)]), i / 60)]
        assert [m[0] for m in out + dec.flush()] == want
        assert len(dec.log) == len(symbols)


def test_the_network_runs_the_same_without_pytorch(tmp_path):
    torch = pytest.importorskip("torch")
    nets = [build_sequence_net(6, width=8) for _ in range(2)]
    for net in nets:
        net.mean[:], net.std[:] = torch.randn(6), torch.rand(6) + 0.5
        net.eval()
    path = tmp_path / "seq.pt"
    config = {"n_in": 6, "width": 8, "blocks": BLOCKS}
    torch.save({"config": config, "state_dicts": [n.state_dict() for n in nets]}, path)
    save_weights(path, tmp_path / "seq.npz")
    x = np.random.default_rng(0).normal(size=(40, 6)).astype(np.float32)
    with torch.no_grad():
        want = sum(n(torch.from_numpy(x.T[None])).softmax(1) for n in nets)[0].T.numpy() / 2
    for model in (SequenceModel(path), SequenceModel(tmp_path / "seq.npz")):
        assert np.abs(model.probabilities(x) - want).max() < 1e-6
        window = x[: 2 * model.context + 1]
        middle = model.probabilities(window)[model.context]
        assert np.abs(model.middle(window) - middle).max() < 1e-6
