import numpy as np
import pytest

from mlcube.analytics.trace import SolveTrace
from mlcube.detection.cube import CubeDetection
from mlcube.moves.reader import SequenceReader, read_trace
from mlcube.moves.tokens import N_TOKENS, token_of, undoes
from mlcube.moves.view import SolverView

VIEW = SolverView("overhead")
CUBE = CubeDetection((10, 10, 40, 40), np.zeros((4, 2), np.int32), 0.9)


class Frames:
    """A turn model whose "feature" is the number painted into the frame."""

    def __init__(self):
        self.resets = 0

    def remember(self, frame, timestamp): ...

    def crop(self, frame, det):
        return frame[:1, :1]

    def features(self, crop):
        return np.array([[float(crop[0, 0, 0])]])

    def reset(self):
        self.resets += 1


class Echo:
    """A sequence network that writes whatever token the feature says."""

    context = 7

    def probabilities(self, features):
        p = np.full((len(features), N_TOKENS), 0.001)
        p[np.arange(len(features)), features[:, 0].astype(int)] = 0.9
        return p

    def middle(self, features):
        return self.probabilities(features)[self.context]


def _read(reader, tokens, cubes=None, t0=0.0):
    out = []
    for i, k in enumerate(tokens):
        cube = CUBE if cubes is None or cubes[i] else None
        out += reader.update(np.full((4, 4, 3), k, np.uint8), cube, t0 + i / 60)
    return out


def test_reads_every_kind_of_move_in_the_solvers_notation():
    names = ["R", "Rw'", "S", "x", "U2", "y'", "M'", "Fw"]
    stream = []
    for n in names:
        stream += [0] * 5 + [token_of(n, VIEW)] * 2
    reader = SequenceReader(Frames(), Echo(), VIEW)
    moves = _read(reader, stream + [0] * 3) + reader.flush()
    assert [str(m.move) for m in moves] == names
    assert all(a.end <= b.start for a, b in zip(moves, moves[1:], strict=False))
    assert moves[0].start == pytest.approx(5 / 60 - reader.SPREAD)


def test_back_to_back_moves_do_not_overlap():
    r, u = token_of("R", VIEW), token_of("U", VIEW)
    reader = SequenceReader(Frames(), Echo(), VIEW)
    moves = _read(reader, [0, 0, r, u, r, u, 0]) + reader.flush()
    assert [str(m.move) for m in moves] == ["R", "U", "R", "U"]
    assert all(m.start <= m.end for m in moves)
    assert all(a.end <= b.start for a, b in zip(moves, moves[1:], strict=False))


def test_a_lost_cube_is_bridged_briefly_then_the_stream_restarts():
    r = token_of("R", VIEW)
    model = Frames()
    reader = SequenceReader(model, Echo(), VIEW)
    moves = _read(reader, [0] * 5 + [r, r] + [0] * 30, [True] * 5 + [False] * 4 + [True] * 28)
    assert [str(m.move) for m in moves] == ["R"] and model.resets == 0
    _read(reader, [0] * 60, [False] * 60, t0=1.0)
    assert model.resets == 1
    assert reader.update(np.zeros((4, 4, 3), np.uint8), None, 9.0) == []


def test_two_flicks_become_a_double_and_a_lone_quarter_still_arrives():
    m, u = token_of("M'", VIEW), token_of("U", VIEW)
    reader = SequenceReader(Frames(), Echo(), VIEW)
    flicks = [0, m, m] + [0] * 6 + [m, m] + [0] * 2 + [u] + [0] * 40
    assert [str(x.move) for x in _read(reader, flicks)] == ["M2", "U"]  # without flush
    reader = SequenceReader(Frames(), Echo(), VIEW)
    slow = [0, m, m] + [0] * 30 + [m, m] + [0] * 40
    assert [str(x.move) for x in _read(reader, slow)] == ["M'", "M'"]


def test_trace_keeps_every_frame_across_gaps_and_after_flush(tmp_path):
    r, u = token_of("R", VIEW), token_of("U", VIEW)
    reader = SequenceReader(Frames(), Echo(), VIEW)
    assert len(reader.trace().times) == 0
    stream = [0] * 5 + [r, r] + [0] * 73 + [u] * 2 + [0] * 3
    seen = [i < 10 or i >= 70 for i in range(len(stream))]  # a full second without a cube
    moves = _read(reader, stream, seen, t0=5.0) + reader.flush()
    assert [str(m.move) for m in moves] == ["R", "U"]
    trace = reader.trace()
    frames = np.round((trace.times - 5.0) * 60).astype(int)
    assert len(set(frames)) == len(frames) and set(np.flatnonzero(seen)) <= set(frames)
    assert 60 not in frames  # lost for longer than LOST
    assert trace.probs.shape == (len(frames), N_TOKENS) and trace.probs.dtype == np.float16
    assert trace.features.shape == (len(frames), 1)
    assert [int(v) for v in trace.probs.argmax(1)] == [stream[i] for i in frames]
    trace.save(tmp_path / "t.npz")
    assert np.allclose(SolveTrace.load(tmp_path / "t.npz").probs, trace.probs)


class Doubtful(Echo):
    """Writes the token of the feature; of a token plus 100 it is only 0.6 sure (0.35 nothing)."""

    def probabilities(self, features):
        k = features[:, 0].astype(int)
        p = np.full((len(features), N_TOKENS), 0.001)
        p[np.arange(len(k)), k % 100] = np.where(k >= 100, 0.6, 0.9)
        p[k >= 100, 0] = 0.35
        return p

    def middle(self, features):
        return self.probabilities(features)[self.context]


def test_a_doubtful_move_that_undoes_the_last_is_left_out():
    r, back, u = token_of("R", VIEW), token_of("R'", VIEW), token_of("U", VIEW)
    assert (
        undoes(r, back) and not undoes(r, u) and undoes(token_of("U2", VIEW), token_of("U2", VIEW))
    )
    stream = [0] * 5 + [r] * 2 + [0] * 20 + [100 + back] * 2 + [0] * 20 + [u] * 2 + [0] * 20
    reader = SequenceReader(Frames(), Doubtful(), VIEW)
    assert [str(m.move) for m in _read(reader, stream) + reader.flush()] == ["R", "U"]
    sure = [0] * 5 + [r] * 2 + [0] * 20 + [back] * 2 + [0] * 20
    reader = SequenceReader(Frames(), Doubtful(), VIEW)
    assert [str(m.move) for m in _read(reader, sure) + reader.flush()] == ["R", "R'"]


def test_a_trace_is_read_again_with_the_prior():
    r, back, u = token_of("R", VIEW), token_of("R'", VIEW), token_of("U", VIEW)
    stream = [0] * 5 + [r] * 2 + [0] * 20 + [100 + back] * 2 + [0] * 20 + [u, u] + [0] * 9
    reader = SequenceReader(Frames(), Doubtful(), VIEW)
    _read(reader, stream, t0=2.0)
    reader.flush()
    trace = reader.trace()
    assert [str(m.move) for m in read_trace(trace, VIEW, None)] == ["R", "R'", "U"]
    moves = read_trace(trace, VIEW)
    assert [str(m.move) for m in moves] == ["R", "U"]
    assert moves[0].start == pytest.approx(2.0 + 5 / 60 - SequenceReader.SPREAD)
    assert read_trace(SequenceReader(Frames(), Echo(), VIEW).trace()) == []
