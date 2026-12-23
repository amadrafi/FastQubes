//! The hot loops of `mlcube.moves.heal`, for Python (`mlcube._heal`, handed out by `fast.py`).
//!
//! Python decides what to search; these answer exactly as the numpy code they stand in for: the
//! same sums in the same order (so the same rounding) and results in the same order (so the same
//! ties). `tests/test_fast.py` holds them to it. The work is shared by a pool of its own
//! (`set_threads`), without Python's lock.

mod cube;
mod place;
mod score;

use cube::{set_tables, tables, Perm, Tables};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use score::{gather, Back, Forward, Kept, Matcher, Places, Prior, Seen};
use std::sync::{OnceLock, RwLock};

static POOL: OnceLock<RwLock<rayon::ThreadPool>> = OnceLock::new();

fn pool(n: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("threads")
}

/// `f` without Python's lock, on the pool.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> T + Send) -> T {
    py.detach(|| POOL.get_or_init(|| RwLock::new(pool(0))).read().unwrap().install(f))
}

fn small<T: Copy + TryInto<usize>>(x: &[T]) -> Vec<usize> {
    x.iter().map(|&v| v.try_into().unwrap_or(usize::MAX)).collect()
}

fn grid<'py, T: numpy::Element>(py: Python<'py>, flat: Vec<T>, width: usize) -> Bound<'py, PyArray2<T>> {
    let n = flat.len() / width.max(1);
    flat.into_pyarray(py).reshape([n, width]).expect("shape")
}

type Scored<'py> =
    (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, f64, usize);

fn scored(py: Python<'_>, k: Kept) -> Scored<'_> {
    (k.rows.into_pyarray(py), k.cands.into_pyarray(py), k.score.into_pyarray(py), k.best, k.looked)
}

/// The places among the `k` largest of either array, in order (`heal._top_either`).
#[pyfunction]
fn top_either<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<f64>,
    b: PyReadonlyArray1<f64>,
    k: usize,
) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
    let (a, b) = (a.as_slice()?, b.as_slice()?);
    Ok(run(py, || score::top_either(a, b, k)).map(|x| x.into_pyarray(py)))
}

#[pyfunction]
fn set_threads(n: usize) {
    match POOL.get() {
        Some(p) => *p.write().unwrap() = pool(n),
        None => drop(POOL.set(RwLock::new(pool(n)))),
    }
}

/// The integer cube's tables (`mlcube.data.cfop`).
#[pyfunction]
#[pyo3(signature = (perms, perm_of, next_hold, held_at, home, places, turns, bottom, pairs, cross_edges, triggers, spins, between))]
#[allow(clippy::too_many_arguments)]
fn setup(
    perms: PyReadonlyArray2<u8>,
    perm_of: PyReadonlyArray2<i64>,
    next_hold: PyReadonlyArray2<i64>,
    held_at: PyReadonlyArray2<i64>,
    home: PyReadonlyArray1<u8>,
    places: Vec<Vec<u8>>,
    turns: Vec<u8>,
    bottom: Vec<u8>,
    pairs: Vec<[u32; 4]>,
    cross_edges: Vec<Vec<usize>>,
    triggers: Vec<Vec<Vec<u8>>>,
    spins: Vec<Vec<u8>>,
    between: Vec<Vec<u8>>,
) -> PyResult<()> {
    let bytes = |a: &[i64]| a.iter().map(|&x| x as u8).collect::<Vec<u8>>();
    let n = turns.len();
    set_tables(Tables {
        perms: perms.as_slice()?.chunks(54).map(Perm::from).collect(),
        perm_of: bytes(perm_of.as_slice()?),
        next_hold: bytes(next_hold.as_slice()?),
        held_at: held_at.as_slice()?.chunks(54).map(|h| bytes(h).try_into().unwrap()).collect(),
        home: home.as_slice()?.try_into()?,
        places,
        base: (0..n).map(|m| (m / 3) as u8).collect(),
        turns,
        bottom,
        pairs,
        cross_edges,
        triggers,
        spins,
        between,
        no_move: n as u8,
    });
    Ok(())
}

type Composed<'py> = (Bound<'py, PyArray2<u8>>, Bound<'py, PyArray1<i64>>);

/// `heal._compose`: (K, L) moves from one hold -> (K, 54) permutations, (K,) holds.
#[pyfunction]
fn compose<'py>(
    py: Python<'py>,
    moves: PyReadonlyArray2<i64>,
    hold: usize,
) -> PyResult<Composed<'py>> {
    let width = moves.as_array().ncols();
    let k = moves.as_array().nrows();
    let moves = moves.as_slice()?;
    let (perm, holds) = run(py, || {
        let mut perm = vec![0u8; k * 54];
        let mut holds = vec![0i64; k];
        perm.par_chunks_mut(54).zip(holds.par_iter_mut()).enumerate().with_min_len(512).for_each(
            |(i, (to, h))| {
                let t = tables();
                let (mut p, mut at) = (Perm::identity(), hold);
                for &m in &moves[i * width..(i + 1) * width] {
                    if m as u8 != t.no_move {
                        let (step, next) = t.step(m as u8, at);
                        p = p.then(step);
                        at = next;
                    }
                }
                to.copy_from_slice(&p.0[..54]);
                *h = at as i64;
            },
        );
        (perm, holds)
    });
    Ok((grid(py, perm, 54), holds.into_pyarray(py)))
}

/// `cfop.cross_solutions`'s search from one hold: (n, most turns) moves padded with "no move",
/// or None when there are more than `most`.
#[pyfunction]
fn crosses<'py>(
    py: Python<'py>,
    at: [u8; 4],
    steps: Vec<(u8, u8, [u8; 24])>,
    dist: PyReadonlyArray1<u8>,
    bound: u8,
    most: usize,
) -> PyResult<Option<Bound<'py, PyArray2<i64>>>> {
    let dist = dist.as_slice()?;
    let width = (bound as usize).max(1);
    let got = run(py, || {
        cube::crosses(at, &steps, dist, bound, most).map(|found| {
            let mut flat = vec![tables().no_move as i64; found.len() * width];
            for (row, q) in flat.chunks_mut(width).zip(&found) {
                row.iter_mut().zip(q).for_each(|(to, &m)| *to = m as i64);
            }
            flat
        })
    });
    Ok(got.map(|flat| grid(py, flat, width)))
}

/// `cfop.pair_solutions` for many (state, hold) at once.
#[pyfunction]
fn pair_solutions<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<u8>,
    holds: Vec<usize>,
    depth: usize,
    limit: usize,
) -> PyResult<Vec<Vec<Bound<'py, pyo3::types::PyTuple>>>> {
    let states = states.as_slice()?;
    let got: Vec<Vec<Vec<u8>>> = run(py, || {
        holds
            .par_iter()
            .enumerate()
            .map(|(i, &h)| tables().pair_solutions(&states[i * 20..(i + 1) * 20], h, depth, limit))
            .collect()
    });
    got.iter()
        .map(|qs| qs.iter().map(|q| pyo3::types::PyTuple::new(py, q)).collect())
        .collect()
}

#[pyclass(frozen, name = "Seen")]
struct PySeen(Seen);

#[pymethods]
impl PySeen {
    #[new]
    fn new(logl: PyReadonlyArray2<f64>, hold: PyReadonlyArray1<f64>, weight: f64, trust: f64, other: f64) -> PyResult<Self> {
        let pad = |r: &[f64]| std::array::from_fn(|i| r.get(i).copied().unwrap_or(0.0));
        Ok(PySeen(Seen {
            logl: logl.as_slice()?.chunks(7).map(pad).collect(),
            hold: hold.as_slice()?.to_vec(),
            weight,
            trust,
            other,
        }))
    }

    /// `Checkpoint.fit` of states (n, 54) all held alike, at the facelets `at`.
    fn fit<'py>(&self, py: Python<'py>, cols: PyReadonlyArray2<u8>, at: Vec<u8>, hold: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let cols = cols.as_slice()?;
        let plain = cols.len() > 54;
        let out: Vec<f64> = run(py, || {
            cols.par_chunks(54).with_min_len(1024).map(|c| self.0.fit(c, &at, hold, plain)).collect()
        });
        Ok(out.into_pyarray(py))
    }
}

/// The facelets (of the scan) each reading brings to the seen places.
#[pyclass(frozen, name = "Places")]
struct PyPlaces(Places);

#[pymethods]
impl PyPlaces {
    /// `inverse`: the readings are made from the states looked at (forward), so a place is
    /// followed back through them; else (from the end) forward.
    #[new]
    fn new(py: Python<'_>, perms: PyReadonlyArray2<u8>, holds: PyReadonlyArray1<i64>, facelets: Vec<usize>, inverse: bool) -> PyResult<Self> {
        let (perms, holds) = (perms.as_slice()?, holds.as_slice()?);
        let v = facelets.len();
        let mut at = vec![0u8; holds.len() * v];
        run(py, || {
            at.par_chunks_mut(v.max(1)).enumerate().with_min_len(512).for_each(|(k, to)| {
                let held = &tables().held_at[holds[k] as usize];
                let mut p = Perm::from(&perms[k * 54..(k + 1) * 54]);
                if inverse {
                    p = p.inverse();
                }
                for (to, &f) in to.iter_mut().zip(&facelets) {
                    *to = p.0[held[f] as usize];
                }
            })
        });
        Ok(PyPlaces(Places { at, v, holds: holds.iter().map(|&h| h as u8).collect() }))
    }
}

#[pyclass(frozen, name = "Matcher")]
struct PyMatcher {
    of: Matcher,
    firm: Vec<usize>,
    read: Vec<u8>,
}

#[pymethods]
impl PyMatcher {
    #[new]
    fn new(py: Python<'_>, cols: PyReadonlyArray2<u8>, firm: Vec<usize>, read: Vec<u8>) -> PyResult<Self> {
        let cols = cols.as_slice()?;
        Ok(PyMatcher { of: run(py, || Matcher::new(cols)), firm, read })
    }
}

#[pyclass(frozen, name = "Prior")]
struct PyPrior(Prior);

#[pymethods]
impl PyPrior {
    #[new]
    fn new(lm: PyReadonlyArray3<f64>, again: PyReadonlyArray2<f64>, weight: f64) -> PyResult<Self> {
        let moves = again.as_array().ncols();
        Ok(PyPrior(Prior { lm: lm.as_slice()?.to_vec(), again: again.as_slice()?.to_vec(), weight, moves }))
    }
}

#[pyclass(frozen, name = "Forward")]
struct PyForward(Forward);

#[pymethods]
impl PyForward {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        alpha: PyReadonlyArray1<f64>,
        ctx: PyReadonlyArray1<i64>,
        group: PyReadonlyArray1<i64>,
        cols: Option<PyReadonlyArray2<u8>>,
        read: PyReadonlyArray1<f64>,
        lm: PyReadonlyArray2<f64>,
        first: PyReadonlyArray1<i64>,
        at: PyReadonlyArray1<i64>,
        z: PyReadonlyArray3<f64>,
    ) -> PyResult<Self> {
        let groups = lm.as_array().ncols();
        Ok(PyForward(Forward {
            alpha: alpha.as_slice()?.to_vec(),
            ctx: small(ctx.as_slice()?),
            group: small(group.as_slice()?),
            cols: cols.map_or(Ok(vec![]), |c| c.as_slice().map(|c| c.to_vec()))?,
            read: read.as_slice()?.to_vec(),
            lm: lm.as_slice()?.to_vec(),
            groups,
            first: small(first.as_slice()?),
            at: small(at.as_slice()?),
            z: z.as_slice()?.to_vec(),
        }))
    }

    /// Every reading after each of the states `rows` (`_Search._block`).
    #[allow(clippy::too_many_arguments)]
    fn block<'py>(&self, py: Python<'py>, prior: &PyPrior, rows: PyReadonlyArray1<i64>, seen: Option<&PySeen>, places: Option<&PyPlaces>, floor: f64, reach: f64) -> PyResult<Scored<'py>> {
        let (me, rows) = (&self.0, rows.as_slice()?);
        let (k, plain) = (me.read.len(), rows.len() > 1);
        let got = run(py, || {
            gather(rows.len(), 1.max(20_000 / k.max(1)), floor, reach, |i, out, push| {
                let r = rows[i] as usize;
                for c in 0..k {
                    let mut sc = me.score(&prior.0, r, c);
                    if let (Some(seen), Some(at)) = (seen, places) {
                        let cols = &me.cols[r * 54..(r + 1) * 54];
                        sc += seen.0.fit(cols, at.0.row(c), at.0.holds[c] as usize, plain);
                    }
                    push(out, r, c, sc);
                }
            })
        });
        Ok(scored(py, got))
    }

    /// The pairs of `rows` (the matcher's, in order) and readings `lo..hi` whose state shows
    /// what was read, but for at most one sticker.
    #[allow(clippy::too_many_arguments)]
    fn matches<'py>(&self, py: Python<'py>, prior: &PyPrior, rows: PyReadonlyArray1<i64>, matcher: &PyMatcher, seen: &PySeen, places: &PyPlaces, lo: usize, hi: usize, floor: f64, reach: f64) -> PyResult<Scored<'py>> {
        let (me, rows) = (&self.0, rows.as_slice()?);
        let got = run(py, || {
            gather(hi - lo, 32, floor, reach, |i, out, push| {
                let (k, at) = (lo + i, places.0.row(lo + i));
                let mut room = Default::default();
                matcher.of.rows(at, &matcher.firm, &matcher.read, &mut room, |r| {
                    let r = rows[r] as usize;
                    let fit = seen.0.fit(&me.cols[r * 54..(r + 1) * 54], at, places.0.holds[k] as usize, false);
                    push(out, r, k, me.score(&prior.0, r, k) + fit);
                });
            })
        });
        Ok(scored(py, got))
    }

    /// The pairs given (`_Search._scores`).
    #[allow(clippy::too_many_arguments)]
    fn pairs<'py>(&self, py: Python<'py>, prior: &PyPrior, rows: PyReadonlyArray1<i64>, cands: PyReadonlyArray1<i64>, seen: Option<&PySeen>, places: Option<&PyPlaces>, floor: f64, reach: f64) -> PyResult<Scored<'py>> {
        let (me, rows, cands) = (&self.0, rows.as_slice()?, cands.as_slice()?);
        let got = run(py, || {
            gather(rows.len(), 4096, floor, reach, |i, out, push| {
                let (r, k) = (rows[i] as usize, cands[i] as usize);
                let mut sc = me.score(&prior.0, r, k);
                if let (Some(seen), Some(at)) = (seen, places) {
                    sc += seen.0.fit(&me.cols[r * 54..(r + 1) * 54], at.0.row(k), at.0.holds[k] as usize, false);
                }
                push(out, r, k, sc);
            })
        });
        Ok(scored(py, got))
    }
}

#[pyclass(frozen, name = "Back")]
struct PyBack(Back);

#[pymethods]
impl PyBack {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        beta: PyReadonlyArray1<f64>,
        next: PyReadonlyArray1<i64>,
        cols: Option<PyReadonlyArray2<u8>>,
        read: PyReadonlyArray1<f64>,
        any: PyReadonlyArray1<f64>,
        last: PyReadonlyArray1<i64>,
        after: PyReadonlyArray2<f64>,
        again: PyReadonlyArray2<f64>,
        weight: f64,
    ) -> PyResult<Self> {
        let moves = after.as_array().ncols();
        Ok(PyBack(Back {
            beta: beta.as_slice()?.to_vec(),
            next: small(next.as_slice()?),
            cols: cols.map_or(Ok(vec![]), |c| c.as_slice().map(|c| c.to_vec()))?,
            read: read.as_slice()?.to_vec(),
            any: any.as_slice()?.to_vec(),
            last: small(last.as_slice()?),
            after: after.as_slice()?.to_vec(),
            again: again.as_slice()?.to_vec(),
            weight,
            moves,
        }))
    }

    /// States `every` (the matcher's rows) and readings `lo..hi` (of `ks`) that show what was
    /// read, but for at most one sticker. The readings returned are indices into `ks`.
    #[allow(clippy::too_many_arguments)]
    fn matches<'py>(&self, py: Python<'py>, every: PyReadonlyArray1<i64>, ks: PyReadonlyArray1<i64>, matcher: &PyMatcher, seen: &PySeen, places: &PyPlaces, lo: usize, hi: usize, floor: f64, reach: f64) -> PyResult<Scored<'py>> {
        let (me, every, ks) = (&self.0, every.as_slice()?, ks.as_slice()?);
        let got = run(py, || {
            gather(hi - lo, 32, floor, reach, |i, out, push| {
                let (k, at) = (lo + i, places.0.row(lo + i));
                let mut room = Default::default();
                matcher.of.rows(at, &matcher.firm, &matcher.read, &mut room, |r| {
                    let r = every[r] as usize;
                    let fit = seen.0.fit(&me.cols[r * 54..(r + 1) * 54], at, places.0.holds[k] as usize, false);
                    push(out, r, k, me.score(r, ks[k] as usize) + fit);
                });
            })
        });
        Ok(scored(py, got))
    }

    /// The pairs given, or with no `cands` every reading of `ks` after each of `rows`.
    #[allow(clippy::too_many_arguments)]
    fn pairs<'py>(&self, py: Python<'py>, rows: PyReadonlyArray1<i64>, cands: Option<PyReadonlyArray1<i64>>, ks: PyReadonlyArray1<i64>, seen: Option<&PySeen>, places: Option<&PyPlaces>, floor: f64, reach: f64) -> PyResult<Scored<'py>> {
        let (me, rows, ks) = (&self.0, rows.as_slice()?, ks.as_slice()?);
        let cands = cands.as_ref().map(|c| c.as_slice()).transpose()?;
        let one = |r: usize, k: usize| {
            let mut sc = me.score(r, ks[k] as usize);
            if let (Some(seen), Some(at)) = (seen, places) {
                sc += seen.0.fit(&me.cols[r * 54..(r + 1) * 54], at.0.row(k), at.0.holds[k] as usize, false);
            }
            sc
        };
        let got = run(py, || match cands {
            Some(cands) => gather(rows.len(), 4096, floor, reach, |i, out, push| {
                let (r, k) = (rows[i] as usize, cands[i] as usize);
                push(out, r, k, one(r, k));
            }),
            None => gather(rows.len(), 1.max(20_000 / ks.len().max(1)), floor, reach, |i, out, push| {
                let r = rows[i] as usize;
                (0..ks.len()).for_each(|k| push(out, r, k, one(r, k)));
            }),
        });
        Ok(scored(py, got))
    }
}

#[pyclass(frozen, name = "Positions")]
struct PyPositions {
    of: Vec<place::Position>,
    rules: place::Rules,
}

fn sequences(padded: &PyReadonlyArray2<i64>) -> PyResult<Vec<Vec<u8>>> {
    let (n, width) = (padded.as_array().nrows(), padded.as_array().ncols());
    let (flat, none) = (padded.as_slice()?, tables().no_move);
    Ok((0..n)
        .map(|i| {
            let row = flat[i * width..(i + 1) * width].iter().map(|&m| m as u8);
            row.take_while(|&m| m != none).collect()
        })
        .collect())
}

type Parts<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<i16>>);

#[pymethods]
impl PyPositions {
    /// `positions`: (a slot, its log-probabilities, of a move, of none, dark) each; `missing`:
    /// `heal._missing(k)` for k = 0, 1, ... in a gap and in a dark one.
    #[new]
    fn new(positions: Vec<(bool, PyReadonlyArray1<f64>, f64, f64, bool)>, wide: usize, gap_wide: usize, missing: [Vec<f64>; 2]) -> PyResult<Self> {
        let of = positions
            .iter()
            .map(|(slot, logp, made, none, dark)| {
                Ok(place::Position { slot: *slot, logp: logp.as_slice()?.to_vec(), made: *made, none: *none, dark: *dark })
            })
            .collect::<PyResult<_>>()?;
        Ok(PyPositions { of, rules: place::Rules { wide, gap_wide, missing } })
    }

    /// The best score of each sequence made whole within any of the first positions.
    fn best<'py>(&self, py: Python<'py>, padded: PyReadonlyArray2<i64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let seqs = sequences(&padded)?;
        let out: Vec<f64> = run(py, || {
            seqs.par_iter()
                .with_min_len(16)
                .map_init(Default::default, |(best, how): &mut (Vec<f64>, Vec<u8>), q| {
                    place::align(q, &self.of, &self.rules, best, how);
                    best.iter().skip(q.len()).step_by(q.len() + 1).copied().fold(f64::NEG_INFINITY, f64::max)
                })
                .collect()
        });
        Ok(out.into_pyarray(py))
    }

    /// `_Search._place`: which sequences were placed, and per stretch the readings they are
    /// made of: (moves, padded), their scores, (n, positions * wide) what each position did.
    fn place<'py>(&self, py: Python<'py>, padded: PyReadonlyArray2<i64>, ends: Vec<usize>, keep: Option<usize>, bonus: PyReadonlyArray1<f64>) -> PyResult<(Vec<usize>, Vec<Parts<'py>>)> {
        let seqs = sequences(&padded)?;
        let (wide, bonus) = (self.rules.wide, bonus.as_slice()?);
        let (kept, parts) = run(py, || {
            let got = place::place(&seqs, &self.of, &ends, &self.rules, keep, bonus);
            let none = tables().no_move as i64;
            let parts: Vec<_> = got
                .parts
                .par_iter()
                .enumerate()
                .map(|(s, parts)| {
                    let n = ends[s] - if s > 0 { ends[s - 1] } else { 0 };
                    let width = parts.iter().map(|p| p.moves.len()).max().unwrap_or(0).max(1);
                    let mut moves = vec![none; parts.len() * width];
                    let mut acts = vec![-1i16; parts.len() * n * wide];
                    for (i, p) in parts.iter().enumerate() {
                        let mut at = 0;
                        for (j, &m) in p.moves.iter().enumerate() {
                            moves[i * width + j] = m as i64;
                        }
                        for (j, &c) in p.counts.iter().enumerate() {
                            for x in 0..c as usize {
                                acts[(i * n + j) * wide + x] = p.moves[at] as i16;
                                at += 1;
                            }
                        }
                    }
                    let score: Vec<f64> = parts.iter().map(|p| p.score).collect();
                    (moves, width, score, acts, n * wide)
                })
                .collect();
            (got.kept, parts)
        });
        let parts = parts
            .into_iter()
            .map(|(moves, w, score, acts, a)| (grid(py, moves, w), score.into_pyarray(py), grid(py, acts, a)))
            .collect();
        Ok((kept, parts))
    }
}

#[pymodule]
fn _heal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(top_either, m)?)?;
    m.add_function(wrap_pyfunction!(setup, m)?)?;
    m.add_function(wrap_pyfunction!(compose, m)?)?;
    m.add_function(wrap_pyfunction!(crosses, m)?)?;
    m.add_function(wrap_pyfunction!(pair_solutions, m)?)?;
    m.add_class::<PySeen>()?;
    m.add_class::<PyPlaces>()?;
    m.add_class::<PyMatcher>()?;
    m.add_class::<PyPrior>()?;
    m.add_class::<PyForward>()?;
    m.add_class::<PyBack>()?;
    m.add_class::<PyPositions>()?;
    Ok(())
}
