//! Whole move sequences fitted to what was heard: `heal._align_many`, `_backtrack`,
//! `_part_score` and the bookkeeping of `_Search._place`.

use rayon::prelude::*;
use std::collections::HashMap;

/// A slot (a move heard) or a gap (moves missed), as `heal.Slot` and `heal.Gap`.
pub struct Position {
    pub slot: bool,
    pub logp: Vec<f64>,
    pub made: f64, // slot: log P(a move); gap: log P(a move was missed)
    pub none: f64, // log P(no move)
    pub dark: bool,
}

pub struct Rules {
    pub wide: usize,     // most missed moves in a dark gap; also the width of acts
    pub gap_wide: usize, // in another gap
    pub missing: [Vec<f64>; 2], // `heal._missing(k)` by k, for a gap and a dark one
}

impl Rules {
    fn most(&self, p: &Position) -> usize {
        if p.dark { self.wide } else { self.gap_wide }
    }
}

/// `_align_many` for one sequence. `best` and `how` are (P + 1, n + 1).
pub fn align(mv: &[u8], positions: &[Position], rules: &Rules, best: &mut Vec<f64>, how: &mut Vec<u8>) {
    let (n, w) = (mv.len(), mv.len() + 1);
    best.clear();
    best.resize((positions.len() + 1) * w, f64::NEG_INFINITY);
    how.clear();
    how.resize((positions.len() + 1) * w, 0);
    best[0] = 0.0;
    let mut run = vec![0.0f64; n];
    for (p, pos) in positions.iter().enumerate() {
        let (before, after) = best.split_at_mut((p + 1) * w);
        let (cur, nxt) = (&before[p * w..], &mut after[..w]);
        let how = &mut how[(p + 1) * w..(p + 2) * w];
        for i in 0..w {
            nxt[i] = cur[i] + pos.none;
        }
        if pos.slot {
            for i in 0..n {
                let one = cur[i] + pos.made + pos.logp[mv[i] as usize];
                if one > nxt[i + 1] {
                    nxt[i + 1] = one;
                    how[i + 1] = 1;
                }
            }
            continue;
        }
        for i in 0..n {
            run[i] = pos.logp[mv[i] as usize];
        }
        for k in 1..=rules.most(pos).min(n) {
            let missing = rules.missing[pos.dark as usize][k];
            for i in 0..=n - k {
                if k > 1 {
                    run[i] += pos.logp[mv[i + k - 1] as usize];
                }
                let got = cur[i] + pos.made + missing + run[i];
                if got > nxt[i + k] {
                    nxt[i + k] = got;
                    how[i + k] = k as u8;
                }
            }
        }
    }
}

/// `_part_score`: the reading score of `counts[p]` moves at each position.
fn part_score(positions: &[Position], moves: &[u8], counts: &[u8], rules: &Rules) -> f64 {
    let (mut total, mut at) = (0.0, 0);
    for (pos, &k) in positions.iter().zip(counts) {
        let got = &moves[at..at + k as usize];
        at += k as usize;
        if got.is_empty() {
            total += pos.none;
        } else if pos.slot {
            total += pos.made + pos.logp[got[0] as usize];
        } else {
            let sum = got.iter().fold(0.0, |s, &m| s + pos.logp[m as usize]);
            total += pos.made + sum + rules.missing[pos.dark as usize][got.len()];
        }
    }
    total
}

/// One stretch's readings: the moves, their score and what each position did.
pub struct Part {
    pub moves: Vec<u8>,
    pub counts: Vec<u8>,
    pub score: f64,
}

pub struct Placed {
    pub kept: Vec<usize>,      // sequences placed, by their index
    pub parts: Vec<Vec<Part>>, // per stretch, in the order first met
}

/// `sequences` aligned whole to the first one, two, ... stretches (`ends`: positions up to each
/// one's end); the best `keep` by their best alignment plus `bonus`.
pub fn place(sequences: &[Vec<u8>], positions: &[Position], ends: &[usize], rules: &Rules, keep: Option<usize>, bonus: &[f64]) -> Placed {
    // sequences of one length together, lengths in the order met
    let mut order: Vec<usize> = Vec::with_capacity(sequences.len());
    let mut lengths: Vec<Vec<usize>> = Vec::new();
    let mut which: HashMap<usize, usize> = HashMap::new();
    for (k, q) in sequences.iter().enumerate() {
        let g = *which.entry(q.len()).or_insert_with(|| {
            lengths.push(vec![]);
            lengths.len() - 1
        });
        lengths[g].push(k);
    }
    lengths.iter().for_each(|g| order.extend(g));
    let ranks: Vec<f64> = order
        .par_iter()
        .with_min_len(16)
        .map_init(Default::default, |(best, how): &mut (Vec<f64>, Vec<u8>), &k| {
            let q = &sequences[k];
            align(q, positions, rules, best, how);
            let top = ends
                .iter()
                .fold(f64::NEG_INFINITY, |t, &e| t.max(best[e * (q.len() + 1) + q.len()]));
            top + bonus[k]
        })
        .collect();
    let mut placed: Vec<(f64, usize)> =
        ranks.into_iter().zip(order).filter(|(r, _)| r.is_finite()).collect();
    if let Some(keep) = keep {
        if placed.len() > keep {
            placed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); // stable, as Python's
            placed.truncate(keep);
        }
    }
    // per sequence and stretch it may end in: how many moves each position took
    let ways: Vec<(usize, Vec<Vec<u8>>)> = placed
        .par_iter()
        .with_min_len(16)
        .map_init(Default::default, |(best, how): &mut (Vec<f64>, Vec<u8>), &(_, k)| {
            let (q, w) = (&sequences[k], sequences[k].len() + 1);
            align(q, positions, rules, best, how);
            let mut out = Vec::new();
            for &e in ends {
                if !best[e * w + q.len()].is_finite() {
                    out.push(vec![]);
                    continue;
                }
                let (mut counts, mut i) = (vec![0u8; e], q.len());
                for p in (1..=e).rev() {
                    counts[p - 1] = how[p * w + i];
                    i -= counts[p - 1] as usize;
                }
                out.push(counts);
            }
            (k, out)
        })
        .collect();
    let parts = (0..ends.len())
        .into_par_iter()
        .map(|s| {
            let (lo, hi) = (if s > 0 { ends[s - 1] } else { 0 }, ends[s]);
            let here = &positions[lo..hi];
            let mut seen: HashMap<Vec<u8>, usize> = HashMap::new();
            let mut out: Vec<Part> = Vec::new();
            for (k, ends_in) in &ways {
                for counts in &ends_in[s..] {
                    if counts.is_empty() {
                        continue;
                    }
                    let skip: usize = counts[..lo].iter().map(|&c| c as usize).sum();
                    let counts = &counts[lo..hi];
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    let moves = &sequences[*k][skip..skip + n];
                    let score = part_score(here, moves, counts, rules);
                    match seen.get(moves) {
                        Some(&i) => {
                            if out[i].score < score {
                                out[i].score = score;
                                out[i].counts = counts.to_vec();
                            }
                        }
                        None => {
                            seen.insert(moves.to_vec(), out.len());
                            out.push(Part { moves: moves.to_vec(), counts: counts.to_vec(), score });
                        }
                    }
                }
            }
            out
        })
        .collect();
    Placed { kept: placed.iter().map(|&(_, k)| k).collect(), parts }
}
