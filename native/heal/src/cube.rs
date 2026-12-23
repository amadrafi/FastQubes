//! The integer cube of `mlcube.data.cfop`: its tables, given once by Python, and moves on them.

use std::collections::HashSet;
use std::sync::OnceLock;

/// A facelet permutation, padded to 64 bytes so that it fills four vector registers.
#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct Perm(pub [u8; 64]);

impl Perm {
    pub fn identity() -> Self {
        Perm(std::array::from_fn(|i| i as u8))
    }

    pub fn from(p: &[u8]) -> Self {
        let mut out = Self::identity();
        out.0[..54].copy_from_slice(&p[..54]);
        out
    }

    /// `self` and then `step`: `step[self[i]]`, as `cfop.PERMS[..][perm]`.
    #[inline]
    pub fn then(&self, step: &Perm) -> Perm {
        let mut out = Perm([0; 64]);
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 CPU; all loads and stores are of 64 byte arrays.
        unsafe {
            use std::arch::aarch64::*;
            let table = vld1q_u8_x4(step.0.as_ptr());
            for k in (0..64).step_by(16) {
                let at = vld1q_u8(self.0.as_ptr().add(k));
                vst1q_u8(out.0.as_mut_ptr().add(k), vqtbl4q_u8(table, at));
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for i in 0..64 {
            out.0[i] = step.0[self.0[i] as usize & 63];
        }
        out
    }

    pub fn inverse(&self) -> Perm {
        let mut out = Self::identity();
        for i in 0..54 {
            out.0[self.0[i] as usize] = i as u8;
        }
        out
    }
}

pub struct Tables {
    pub perms: Vec<Perm>,
    pub perm_of: Vec<u8>,   // (moves + 1, 24)
    pub next_hold: Vec<u8>, // (moves + 1, 24)
    pub held_at: Vec<[u8; 54]>,
    pub home: [u8; 20],
    pub places: Vec<Vec<u8>>, // the facelets of each piece
    pub base: Vec<u8>,        // which layer each move turns
    pub turns: Vec<u8>,
    pub bottom: Vec<u8>, // colour at the bottom, by hold
    pub pairs: Vec<[u32; 4]>,
    pub cross_edges: Vec<Vec<usize>>,
    /// Short inserts by open slots (bits: FR, FL, BR, BL).
    pub triggers: Vec<Vec<Vec<u8>>>,
    pub spins: Vec<Vec<u8>>,   // whole-cube turns tried before a pair
    pub between: Vec<Vec<u8>>, // and between two inserts
    pub no_move: u8,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub fn set_tables(t: Tables) {
    let _ = TABLES.set(t); // the same tables every time
}

pub fn tables() -> &'static Tables {
    TABLES.get().expect("set_tables first")
}

impl Tables {
    #[inline]
    pub fn step(&self, m: u8, hold: usize) -> (&Perm, usize) {
        let i = m as usize * 24 + hold;
        (&self.perms[self.perm_of[i] as usize], self.next_hold[i] as usize)
    }

    pub fn sequence(&self, moves: &[u8], mut hold: usize) -> (Perm, usize) {
        let mut perm = Perm::identity();
        for &m in moves {
            if m == self.no_move {
                continue;
            }
            let (step, h) = self.step(m, hold);
            perm = perm.then(step);
            hold = h;
        }
        (perm, hold)
    }

    /// Join turns of one layer in a row, as `cfop._tidy`.
    fn tidy(&self, moves: impl Iterator<Item = u8>, out: &mut Vec<u8>) {
        out.clear();
        for m in moves {
            match out.last() {
                Some(&last) if self.base[last as usize] == self.base[m as usize] => {
                    out.pop();
                    let t = (self.turns[last as usize] + self.turns[m as usize]) % 4;
                    if t > 0 {
                        // the moves of one layer follow each other: 1, 2, 3 quarter turns
                        out.push(m + t - self.turns[m as usize]);
                    }
                }
                _ => out.push(m),
            }
        }
    }

    /// The open slots, as held in `hold`: bit (FR 1, FL 2, BR 4, BL 8) and the pair's pieces.
    fn slots(&self, todo: &[u32], hold: usize) -> Vec<(usize, [usize; 2])> {
        let held = &self.held_at[hold];
        todo.iter()
            .map(|&p| {
                let piece: Vec<usize> = (0..20).filter(|i| p >> i & 1 == 1).collect();
                let mut side = [false; 6];
                for &f in &self.places[piece[1]] {
                    let at = held.iter().position(|&x| x == f).unwrap();
                    side[at / 9] = true;
                }
                // faces are in URFDLB order
                let bit = match (side[2], side[1]) {
                    (true, true) => 1,
                    (true, false) => 2,
                    (false, true) => 4,
                    (false, false) => 8,
                };
                (bit, [piece[0], piece[1]])
            })
            .collect()
    }

    /// `cfop.pair_solutions`, unsorted inputs aside: the same set, sorted, at most `limit`.
    pub fn pair_solutions(&self, state: &[u8], hold: usize, depth: usize, limit: usize) -> Vec<Vec<u8>> {
        let bottom = self.bottom[hold] as usize;
        let home = (0..20).fold(0u32, |b, i| b | ((state[i] == self.home[i]) as u32) << i);
        let mut keep = self.cross_edges[bottom].clone();
        if keep.iter().any(|&i| home >> i & 1 == 0) {
            return vec![];
        }
        let (done, todo): (Vec<u32>, Vec<u32>) =
            self.pairs[bottom].iter().copied().partition(|&p| home & p == p);
        for p in &done {
            keep.extend((0..20).filter(|i| p >> i & 1 == 1));
        }
        if todo.is_empty() {
            return vec![];
        }
        let mut found: HashSet<Vec<u8>> = HashSet::new();
        let mut tidied = Vec::new();
        for spin in &self.spins {
            let (_, h) = self.sequence(spin, hold);
            let slots = self.slots(&todo, h);
            let open = |s: &[(usize, [usize; 2])]| s.iter().fold(0, |b, x| b | x.0);
            let texts = &self.triggers[open(&slots)];
            let perms: Vec<Perm> = texts.iter().map(|t| self.sequence(t, h).0).collect();
            let mut last: Vec<Vec<u8>> = Vec::new();
            for b in &self.between {
                let (_, hb) = self.sequence(b, h);
                for t in &self.triggers[open(&self.slots(&todo, hb))] {
                    last.push(b.iter().chain(t).copied().collect());
                }
            }
            // where each piece must be before the last insert for it to go home
            let before: Vec<Perm> = last.iter().map(|t| self.sequence(t, h).0.inverse()).collect();
            let (n, mut plain) = (texts.len(), false);
            for d in 1..=depth + 1 {
                if d > depth && plain {
                    break;
                }
                for (_, piece) in &slots {
                    let track: Vec<usize> = keep.iter().chain(piece).copied().collect();
                    let goals: Vec<Vec<u8>> = before
                        .iter()
                        .map(|p| track.iter().map(|&i| p.0[self.home[i] as usize]).collect())
                        .collect();
                    let start: Vec<u8> = track.iter().map(|&i| state[i]).collect();
                    let mut stack = vec![0usize; d - 1];
                    let mut at = vec![start; d];
                    let mut level = 0;
                    // every choice of d - 1 inserts, then the last one looked up
                    loop {
                        if level == d - 1 {
                            for (c, goal) in goals.iter().enumerate() {
                                if &at[level] == goal {
                                    plain |= c < n;
                                    let made = spin
                                        .iter()
                                        .chain(stack.iter().flat_map(|&j| &texts[j]))
                                        .chain(&last[c]);
                                    self.tidy(made.copied(), &mut tidied);
                                    found.insert(tidied.clone());
                                }
                            }
                            // on to the next choice
                            loop {
                                if level == 0 {
                                    break;
                                }
                                level -= 1;
                                stack[level] += 1;
                                if stack[level] < n {
                                    break;
                                }
                                if level == 0 {
                                    level = usize::MAX;
                                    break;
                                }
                            }
                            if level == usize::MAX || d == 1 {
                                break;
                            }
                        } else if stack[level] >= n {
                            break; // no inserts at all
                        }
                        let (a, b) = at.split_at_mut(level + 1);
                        let perm = &perms[stack[level]];
                        for (to, &from) in b[0].iter_mut().zip(&a[level]) {
                            *to = perm.0[from as usize];
                        }
                        level += 1;
                        if level < d - 1 {
                            stack[level] = 0;
                        }
                    }
                }
            }
        }
        let mut out: Vec<Vec<u8>> = found.into_iter().collect();
        out.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
        out.truncate(limit);
        out
    }
}

/// `cfop._crosses`: every sequence of at most `bound` turns that first solves the cross, in the
/// order a depth-first search finds them; None when there are more than `most`.
/// `steps`: (move, layer, where each of the 24 edge stickers goes).
pub fn crosses(
    at: [u8; 4],
    steps: &[(u8, u8, [u8; 24])],
    dist: &[u8],
    bound: u8,
    most: usize,
) -> Option<Vec<Vec<u8>>> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Search<'a> {
        steps: &'a [(u8, u8, [u8; 24])],
        dist: &'a [u8],
        bound: usize,
        most: usize,
        count: &'a AtomicUsize,
        path: Vec<u8>,
        found: Vec<Vec<u8>>,
    }
    fn far(dist: &[u8], at: &[u8; 4]) -> usize {
        let key = at.iter().rev().fold(0usize, |k, &x| k * 24 + x as usize);
        dist[key] as usize
    }
    impl Search<'_> {
        fn go(&mut self, at: [u8; 4], last: u8) -> bool {
            if far(self.dist, &at) == 0 {
                self.found.push(self.path.clone());
                return self.count.fetch_add(1, Ordering::Relaxed) < self.most;
            }
            let steps = self.steps;
            for (m, base, to) in steps {
                if *base == last || self.bound < self.path.len() + 1 {
                    continue;
                }
                let room = self.bound - self.path.len() - 1;
                let next = at.map(|x| to[x as usize]);
                if far(self.dist, &next) <= room {
                    self.path.push(*m);
                    let ok = self.go(next, *base);
                    self.path.pop();
                    if !ok {
                        return false;
                    }
                }
            }
            true
        }
    }
    let count = AtomicUsize::new(0);
    if far(dist, &at) == 0 {
        return (most >= 1).then(|| vec![vec![]]);
    }
    let bound = bound as usize;
    if bound == 0 {
        return Some(vec![]);
    }
    let parts: Option<Vec<Vec<Vec<u8>>>> = steps
        .par_iter()
        .map(|(m, base, to)| {
            let next = at.map(|x| to[x as usize]);
            let mut s =
                Search { steps, dist, bound, most, count: &count, path: vec![*m], found: vec![] };
            if far(dist, &next) > bound - 1 || s.go(next, *base) {
                Some(s.found)
            } else {
                None
            }
        })
        .collect();
    parts.map(|p| p.into_iter().flatten().collect())
}
