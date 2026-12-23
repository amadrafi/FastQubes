//! Scores of pairs (state, reading), as `mlcube.moves.heal._Search._scores`, `_block` and
//! `_back_step` work them out: the same sums in the same order, so the same bits.

use rayon::prelude::*;

/// numpy's `logaddexp`.
#[inline]
pub fn logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let d = x - y;
    if d > 0.0 {
        x + (-d).exp().ln_1p()
    } else if d <= 0.0 {
        y + d.exp().ln_1p()
    } else {
        d
    }
}

/// A checkpoint's colours (`Checkpoint.fit`).
pub struct Seen {
    pub logl: Vec<[f64; 8]>, // per facelet: by colour, then the unknown one
    pub hold: Vec<f64>,
    pub weight: f64,
    pub trust: f64, // log
    pub other: f64, // log(1 - trust) + the misread checkpoint's
}

impl Seen {
    /// The fit of a state's colours `cols` (54) at the facelets `at`. `plain`: summed one after
    /// the other; else as numpy sums a row that lies together in memory (eight at a time).
    #[inline]
    pub fn fit(&self, cols: &[u8], at: &[u8], hold: usize, plain: bool) -> f64 {
        let get = |v: usize| self.logl[v][cols[at[v] as usize] as usize & 7];
        let n = at.len();
        let sum = if plain || n < 8 {
            // numpy starts from the first element
            (1..n).fold(get(0), |s, v| s + get(v))
        } else {
            let mut r: [f64; 8] = std::array::from_fn(&get);
            let mut i = 8;
            while i < n - n % 8 {
                for (j, x) in r.iter_mut().enumerate() {
                    *x += get(i + j);
                }
                i += 8;
            }
            let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            (i..n).fold(s, |s, v| s + get(v))
        };
        let total = self.weight * (sum + self.hold[hold]);
        logaddexp(self.trust + total, self.other)
    }
}

/// Facelets (K, V) each reading brings to the seen places, and the holds they are seen from.
pub struct Places {
    pub at: Vec<u8>,
    pub v: usize,
    pub holds: Vec<u8>,
}

impl Places {
    #[inline]
    pub fn row(&self, k: usize) -> &[u8] {
        &self.at[k * self.v..(k + 1) * self.v]
    }
}

pub struct Prior {
    pub lm: Vec<f64>, // (groups, NONE + 1, moves)
    pub again: Vec<f64>,
    pub weight: f64,
    pub moves: usize,
}

/// The states of one checkpoint, and the readings of the stretch after it.
pub struct Forward {
    pub alpha: Vec<f64>,
    pub ctx: Vec<usize>,
    pub group: Vec<usize>,
    pub cols: Vec<u8>, // (n, 54); empty when no colours are needed
    pub read: Vec<f64>,
    pub lm: Vec<f64>, // (K, groups)
    pub groups: usize,
    pub first: Vec<usize>, // `moves`: none
    pub at: Vec<usize>,
    pub z: Vec<f64>, // (positions, groups, NONE + 1)
}

impl Forward {
    #[inline]
    pub fn score(&self, p: &Prior, r: usize, k: usize) -> f64 {
        let (g, ctx, first) = (self.group[r], self.ctx[r], self.first[k]);
        let mut add = 0.0;
        if first < p.moves {
            let none = p.moves + 1;
            let lm = p.lm[(g * none + ctx) * p.moves + first];
            add = p.weight * (lm + p.again[ctx * p.moves + first]);
            add = add - self.z[(self.at[k] * self.groups + g) * none + ctx] + self.lm[k * self.groups + g];
        }
        self.alpha[r] + self.read[k] + add
    }
}

/// The states after a stretch and its readings, looked at from the end.
pub struct Back {
    pub beta: Vec<f64>,
    pub next: Vec<usize>, // the move made next; `moves`: none
    pub cols: Vec<u8>,
    pub read: Vec<f64>,
    pub any: Vec<f64>, // the prior of each reading's own moves ('any' group)
    pub last: Vec<usize>,
    pub after: Vec<f64>, // ('any' group's rows of `Prior.lm`)
    pub again: Vec<f64>,
    pub weight: f64,
    pub moves: usize,
}

impl Back {
    #[inline]
    pub fn score(&self, row: usize, r: usize) -> f64 {
        let (last, next, m) = (self.last[r], self.next[row], self.moves);
        let link = if last < m && next < m {
            self.after[last * m + next] - self.after[m * m + next] + self.again[last * m + next]
        } else {
            0.0
        };
        self.beta[row] + self.read[r] + self.any[r] + self.weight * link
    }
}

/// Scored pairs at or above a floor, with the best score of all that were looked at.
#[derive(Default)]
pub struct Kept {
    pub rows: Vec<i64>,
    pub cands: Vec<i64>,
    pub score: Vec<f64>,
    pub best: f64,
    pub looked: usize,
}

/// Runs `one(i, out)` for `i` in `0..n` on every core; `out` gathers in the order of `i`. What is
/// below `floor`, or `reach` below the best, is left out.
pub fn gather(
    n: usize,
    grain: usize,
    floor: f64,
    reach: f64,
    one: impl Fn(usize, &mut Kept, &mut dyn FnMut(&mut Kept, usize, usize, f64)) + Sync,
) -> Kept {
    let parts: Vec<Kept> = (0..n.div_ceil(grain.max(1)))
        .into_par_iter()
        .map(|c| {
            let mut out = Kept { best: f64::NEG_INFINITY, ..Default::default() };
            let mut low = floor;
            let mut push = |out: &mut Kept, r: usize, k: usize, sc: f64| {
                out.looked += 1;
                if sc > out.best {
                    out.best = sc;
                    low = low.max(sc - reach);
                }
                if sc >= low {
                    out.rows.push(r as i64);
                    out.cands.push(k as i64);
                    out.score.push(sc);
                }
            };
            for i in c * grain..((c + 1) * grain).min(n) {
                one(i, &mut out, &mut push);
            }
            out
        })
        .collect();
    let best = parts.iter().fold(f64::NEG_INFINITY, |b, p| b.max(p.best));
    let floor = floor.max(best - reach);
    let mut all = Kept { best, looked: parts.iter().map(|p| p.looked).sum(), ..Default::default() };
    for p in parts {
        for i in 0..p.score.len() {
            if p.score[i] >= floor {
                all.rows.push(p.rows[i]);
                all.cands.push(p.cands[i]);
                all.score.push(p.score[i]);
            }
        }
    }
    all
}

/// Which rows show a colour at a facelet, as bits: `heal._bits`, for finding the pairs whose
/// state shows what was read but for at most one sticker (`heal._match_chunks`).
pub struct Matcher {
    words: usize,
    bits: Vec<u64>, // (54, 6, words)
    n: usize,
}

impl Matcher {
    pub fn new(cols: &[u8]) -> Self {
        let n = cols.len() / 54;
        let words = n.div_ceil(64);
        let mut bits = vec![0u64; 54 * 6 * words];
        bits.par_chunks_mut(6 * words.max(1)).enumerate().for_each(|(f, of)| {
            for r in 0..n {
                let c = cols[r * 54 + f] as usize;
                let bit = 1u64 << (r % 64);
                if c < 6 {
                    of[c * words + r / 64] |= bit;
                } else {
                    // a colour nobody knows matches any reading
                    (0..6).for_each(|c| of[c * words + r / 64] |= bit);
                }
            }
        });
        Matcher { words, bits, n }
    }

    /// Rows that show the colours `read` at `at[firm]`, but for at most one, in order.
    #[inline]
    pub fn rows(&self, at: &[u8], firm: &[usize], read: &[u8], room: &mut (Vec<u64>, Vec<u64>), mut hit: impl FnMut(usize)) {
        if firm.is_empty() {
            return; // nothing to tell them by
        }
        let (all, but_one) = room;
        all.clear();
        all.resize(self.words, !0);
        but_one.clear();
        but_one.resize(self.words, !0);
        for (&v, &c) in firm.iter().zip(read) {
            let lo = (at[v] as usize * 6 + c as usize) * self.words;
            let g = &self.bits[lo..lo + self.words];
            for ((a, b), g) in all.iter_mut().zip(but_one.iter_mut()).zip(g) {
                *b = (*b & g) | *a;
                *a &= g;
            }
        }
        for (w, &bits) in but_one.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let r = w * 64 + bits.trailing_zeros() as usize;
                if r >= self.n {
                    break;
                }
                hit(r);
                bits &= bits - 1;
            }
        }
    }
}

/// Which `k` values are largest, in order of place; `None` when equal values straddle the cut, so
/// that the choice is not clear.
pub fn top(x: &[f64], k: usize) -> Option<Vec<usize>> {
    if k >= x.len() {
        return Some((0..x.len()).collect());
    }
    let mut sorted = x.to_vec();
    let (kept, cut, _) = sorted.select_nth_unstable_by(k, |a, b| b.total_cmp(a));
    let cut = *cut;
    if !kept.iter().all(|&v| v > cut) {
        return None;
    }
    Some((0..x.len()).filter(|&i| x[i] > cut).collect())
}

/// The places in either `top`, in order.
pub fn top_either(a: &[f64], b: &[f64], k: usize) -> Option<Vec<i64>> {
    let (a, b) = rayon::join(|| top(a, k), || top(b, k));
    let mut both = a?;
    both.extend(b?);
    both.sort_unstable();
    both.dedup();
    Some(both.into_iter().map(|i| i as i64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_values_keep_their_order() {
        assert_eq!(top(&[1.0, 5.0, 3.0, 4.0], 2), Some(vec![1, 3]));
        assert_eq!(top(&[1.0, 5.0], 2), Some(vec![0, 1]));
        assert_eq!(top_either(&[1.0, 5.0, 3.0], &[9.0, 5.0, 3.0], 1), Some(vec![0, 1]));
    }

    #[test]
    fn equal_values_across_the_cut_are_left_to_the_caller() {
        assert_eq!(top(&[2.0, 5.0, 2.0], 2), None);
        assert_eq!(top(&[5.0, 5.0, 2.0], 2), Some(vec![0, 1]));
    }
}
