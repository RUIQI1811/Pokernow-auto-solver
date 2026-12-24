//! Three-player postflop CFR to the river, made to be fast on a CPU.
//!
//! Every hand combo is kept (no card abstraction). Cards shared with the traverser's own hand
//! are removed exactly. The one approximation is in the terminals: how many pairs of opponents'
//! hands share a card with each other is worked out once per group of equal hands, not for every
//! hand. A terminal then costs a few additions per hand instead of GTOpen's sums over 52 cards.
//!
//! Discounted CFR (Brown & Sandholm 2019; 1.5, 0, 2), alternating updates, f32. Amounts are
//! chips put in since the root; the pot at the root is dead money. Stacks are equal.
//! Called from Python through the C functions at the bottom (apai.solvers.multiway_cfr).

use std::cell::{RefCell, UnsafeCell};

const NP: usize = 3;
const ACTION: u8 = 0;
const CHANCE: u8 = 1;
const FOLD: u8 = 2;
const SHOWDOWN: u8 = 3;

struct Node {
    kind: u8,
    street: usize,
    player: usize,
    live: [bool; NP],
    put: [f32; NP],
    children: Vec<usize>,
    off: usize, // actions before this node on its street, within one runout
    names: Vec<u8>, // 0 fold, 1 check, 2 call, 3 bet, 4 raise
    to: Vec<f32>,   // the player's total on this street after the action
    end: usize, // the nodes below this one are the next ones up to here
}

struct Shape {
    bets: [Vec<f32>; 3],
    raises: [Vec<f32>; 3],
    max_raises: usize,
    allin: f32,
}

struct Builder<'a> {
    shape: &'a Shape,
    pot: f32,
    stack: f32,
    nodes: Vec<Node>,
    width: [usize; 3], // actions per runout on every street
}

impl Builder<'_> {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self, street: usize, start: f32, put: [f32; NP], live: [bool; NP], todo: &[usize], raises: usize,
    ) -> usize {
        let at = self.nodes.len();
        let mut node = Node {
            kind: ACTION, street, player: 0, live, put, children: vec![], off: 0, names: vec![], to: vec![],
            end: at + 1,
        };
        let n_live = live.iter().filter(|&&x| x).count();
        let top = put.iter().cloned().fold(0.0, f32::max);
        if n_live == 1 {
            node.kind = FOLD;
            self.nodes.push(node);
            return at;
        }
        if todo.is_empty() {
            node.kind = if street == 2 { SHOWDOWN } else { CHANCE };
            self.nodes.push(node);
            if street < 2 {
                let next: Vec<usize> =
                    if top >= self.stack - 1e-4 { vec![] } else { (0..NP).filter(|&p| live[p]).collect() };
                let c = self.add(street + 1, top, put, live, &next, 0);
                self.nodes[at].children.push(c);
                self.nodes[at].end = self.nodes.len();
            }
            return at;
        }
        let p = todo[0];
        node.player = p;
        self.nodes.push(node);
        let total = self.pot + put.iter().sum::<f32>();
        let (mut names, mut to, mut kids) = (vec![], vec![], vec![]);
        let facing = top > put[p] + 1e-6;
        if facing {
            let mut l = live;
            l[p] = false;
            names.push(0);
            to.push(put[p] - start);
            kids.push(self.add(street, start, put, l, &todo[1..], raises));
        }
        let mut called = put;
        called[p] = top;
        names.push(if facing { 2 } else { 1 });
        to.push(top - start);
        kids.push(self.add(street, start, called, live, &todo[1..], raises));
        let open = top <= start + 1e-6;
        if top < self.stack - 1e-4 && (open || raises < self.shape.max_raises) {
            let sizes = if open { &self.shape.bets[street] } else { &self.shape.raises[street] };
            let after_call = total + top - put[p];
            let mut tos: Vec<f32> = sizes
                .iter()
                .map(|s| {
                    let x = top + after_call * s / 100.0;
                    let behind = self.stack - start; // on this street
                    if x - start >= self.shape.allin * behind { self.stack } else { x }
                })
                .collect();
            tos.sort_by(f32::total_cmp);
            tos.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
            for x in tos {
                let mut new = put;
                new[p] = x;
                let rest: Vec<usize> = (1..NP).map(|k| (p + k) % NP).filter(|&j| live[j]).collect();
                names.push(if open { 3 } else { 4 });
                to.push(x - start);
                kids.push(self.add(street, start, new, live, &rest, raises + usize::from(!open)));
            }
        }
        let end = self.nodes.len();
        let n = &mut self.nodes[at];
        n.end = end;
        n.off = self.width[street];
        self.width[street] += names.len();
        n.names = names;
        n.to = to;
        n.children = kids;
        at
    }
}

/// Total weight of a set of hands, and its weight by card held.
#[derive(Clone)]
struct Sums {
    total: f32,
    card: [f32; 52],
}

impl Sums {
    fn new() -> Self {
        Sums { total: 0.0, card: [0.0; 52] }
    }
    #[inline(always)]
    fn add(&mut self, c: [u8; 2], w: f32) {
        self.total += w;
        self.card[c[0] as usize] += w;
        self.card[c[1] as usize] += w;
    }
    /// The weight left without the hands that hold one of two cards. The hand made of both is
    /// taken off twice: add it back if it is in the set.
    #[inline(always)]
    fn without(&self, c: [u8; 2]) -> f32 {
        self.total - self.card[c[0] as usize] - self.card[c[1] as usize]
    }
}

const LANES: usize = 8;

/// Eight numbers handled together.
#[derive(Copy, Clone)]
#[repr(align(32))]
struct V([f32; LANES]);

impl V {
    const ZERO: V = V([0.0; LANES]);
    #[inline(always)]
    fn all(x: f32) -> V {
        V([x; LANES])
    }
    #[inline(always)]
    fn with(self, o: V, f: impl Fn(f32, f32) -> f32) -> V {
        V(std::array::from_fn(|k| f(self.0[k], o.0[k])))
    }
}

impl std::ops::Add for V {
    type Output = V;
    #[inline(always)]
    fn add(self, o: V) -> V {
        self.with(o, |a, b| a + b)
    }
}
impl std::ops::Sub for V {
    type Output = V;
    #[inline(always)]
    fn sub(self, o: V) -> V {
        self.with(o, |a, b| a - b)
    }
}
impl std::ops::Mul for V {
    type Output = V;
    #[inline(always)]
    fn mul(self, o: V) -> V {
        self.with(o, |a, b| a * b)
    }
}

/// `Sums` of eight sets.
struct Many {
    total: V,
    card: [V; 52],
}

impl Many {
    fn new() -> Self {
        Many { total: V::ZERO, card: [V::ZERO; 52] }
    }
    #[inline(always)]
    fn add(&mut self, c: [u8; 2], w: V) {
        self.total = self.total + w;
        self.card[c[0] as usize] = self.card[c[0] as usize] + w;
        self.card[c[1] as usize] = self.card[c[1] as usize] + w;
    }
    #[inline(always)]
    fn without(&self, c: [u8; 2]) -> V {
        self.total - self.card[c[0] as usize] - self.card[c[1] as usize]
    }
    fn scaled(&self, by: V) -> Self {
        Many { total: self.total * by, card: self.card.map(|x| x * by) }
    }
    #[inline(always)]
    fn together(q: &Many, r: &Many, same: V) -> V {
        let mut clash = V::ZERO;
        for (a, b) in q.card.iter().zip(&r.card) {
            clash = clash + *a * *b;
        }
        let all = q.total * r.total;
        (clash - same).with(all, |c, a| if a > 0.0 { (1.0 - c / a).max(0.0) } else { 1.0 })
    }
}

/// One end of the river's betting, seen from the traverser.
struct End<'a> {
    node: usize,
    q: &'a [f32], // reach of an opponent who is in, if one is
    r: &'a [f32],
    base: f32,  // chips won or lost whatever the hands
    total: f32, // pot of a showdown he is in, else 0
    both: bool,
}

/// Hands of one final board in order of strength, blocked hands left out.
struct Order {
    hand: Vec<u16>,
    ends: Vec<u16>, // end of every group of equal hands in `hand`
}

/// Numbers of one street. Threads work on different runouts, whose rows do not overlap.
struct Arena(UnsafeCell<Vec<f32>>);
unsafe impl Sync for Arena {}

impl Arena {
    fn new(len: usize) -> Self {
        Arena(UnsafeCell::new(vec![0.0; len]))
    }
    fn row(&self, at: usize, len: usize) -> &[f32] {
        unsafe { &(&*self.0.get())[at..at + len] }
    }
    /// # Safety
    /// Nobody else may use this row while the result lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row_mut(&self, at: usize, len: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut((*self.0.get()).as_mut_ptr().add(at), len)
    }
}

pub struct Solver {
    n: usize,              // hands (the union of the three ranges)
    cards: Vec<[u8; 2]>,
    weights: [Vec<f32>; NP],
    pot: f32,
    root: usize, // street of the root
    rest: Vec<u8>, // cards that can still come
    order: Vec<Order>, // by final board
    pair: Vec<u32>, // flop root: (turn place, river place) -> final board
    nodes: Vec<Node>,
    width: [usize; 3],
    regret: [Arena; 3],
    strat: [Arena; 3],
    locks: Vec<Option<Vec<f32>>>, // root street only
    pub iteration: u32,
    threads: usize,
}

#[derive(Copy, Clone, PartialEq)]
struct Disc {
    pos: f32,
    neg: f32,
    strat: f32,
}

#[derive(Copy, Clone, PartialEq)]
enum Mode {
    Train(Disc),
    Average,
    Best,
}

/// Cards dealt since the root: places in `rest`, and the row of each street's arrays.
#[derive(Copy, Clone)]
struct Deal {
    turn: usize,
    row: usize, // runout on the current street
}

thread_local! {
    static POOL: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
}

fn take(n: usize) -> Vec<f32> {
    let mut v = POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default();
    v.clear();
    v.resize(n, 0.0);
    v
}

fn give(v: Vec<f32>) {
    POOL.with(|p| p.borrow_mut().push(v));
}

impl Solver {
    /// Reach of one opponent that shares no card with each hand.
    fn apart(&self, reach: &[f32], out: &mut [f32]) -> Sums {
        let mut s = Sums::new();
        for (&c, &w) in self.cards.iter().zip(reach) {
            s.add(c, w);
        }
        for ((o, &c), &w) in out.iter_mut().zip(&self.cards).zip(reach) {
            *o = s.without(c) + w;
        }
        s
    }

    /// Share of the pairs (one hand of each set) that can be dealt together. `same`: products of
    /// the reaches of the hands that are in both.
    fn together(q: &Sums, r: &Sums, same: f32) -> f32 {
        let all = q.total * r.total;
        if all <= 0.0 {
            return 1.0;
        }
        let clash: f32 = q.card.iter().zip(&r.card).map(|(a, b)| a * b).sum::<f32>() - same;
        (1.0 - clash / all).max(0.0)
    }

    fn terminal(&self, node: &Node, d: Deal, p: usize, reach: [&[f32]; NP], out: &mut [f32]) {
        let n = self.n;
        let (mut q, mut r) = ((p + 1) % NP, (p + 2) % NP);
        if node.live[r] && !node.live[q] {
            std::mem::swap(&mut q, &mut r); // q is in if anybody is
        }
        let (rq, rr) = (reach[q], reach[r]);
        let mut aq = take(n);
        let mut ar = take(n);
        let sq = self.apart(rq, &mut aq);
        let sr = self.apart(rr, &mut ar);
        let same: f32 = rq.iter().zip(rr).map(|(a, b)| a * b).sum();
        let possible = Self::together(&sq, &sr, same);
        let mine = node.put[p];
        let total = self.pot + node.put.iter().sum::<f32>();
        if !node.live[p] || node.kind == FOLD {
            let u = possible * if node.live[p] { total - mine } else { -mine };
            for i in 0..n {
                out[i] = u * aq[i] * ar[i];
            }
        } else {
            for i in 0..n {
                out[i] = -mine * possible * aq[i] * ar[i];
            }
            // one pass over the hands by strength: what is weaker, what is equal
            let both = node.live[r];
            let ord = &self.order[self.final_board(d)];
            let (mut lq, mut lr) = (Sums::new(), if both { Sums::new() } else { sr });
            let mut same = 0f32;
            let mut a = 0usize;
            for &e in &ord.ends {
                let g = &ord.hand[a..e as usize];
                a = e as usize;
                let (bq, br) = (lq.clone(), lr.clone());
                for &h in g {
                    let h = h as usize;
                    lq.add(self.cards[h], rq[h]);
                    if both {
                        lr.add(self.cards[h], rr[h]);
                    }
                    same += rq[h] * rr[h];
                }
                let k = total * Self::together(&lq, &lr, same);
                for &h in g {
                    let h = h as usize;
                    let c = self.cards[h];
                    let low = bq.without(c);
                    let tie = lq.without(c) + rq[h] - low;
                    out[h] += k * if both {
                        let low2 = br.without(c);
                        let tie2 = lr.without(c) + rr[h] - low2;
                        low * (low2 + tie2 / 2.0) + tie * (low2 / 2.0 + tie2 / 3.0)
                    } else {
                        (low + tie / 2.0) * ar[h]
                    };
                }
            }
            if ord.hand.len() < n {
                let mut there = take(n);
                ord.hand.iter().for_each(|&h| there[h as usize] = 1.0);
                out.iter_mut().zip(&there).for_each(|(o, t)| *o *= t);
                give(there);
            }
        }
        give(aq);
        give(ar);
    }

    fn final_board(&self, d: Deal) -> usize {
        match self.root {
            2 => 0,
            1 => d.row,
            _ => self.pair[d.row] as usize,
        }
    }

    /// Where a node's numbers are on its street's arrays.
    fn at(&self, node: &Node, d: Deal) -> usize {
        (d.row * self.width[node.street] + node.off) * self.n
    }

    /// Strategy to play at a node, action by action.
    fn sigma(&self, idx: usize, d: Deal, mode: Mode, out: &mut [f32]) {
        let node = &self.nodes[idx];
        if let Some(l) = &self.locks[idx] {
            out.copy_from_slice(l);
            return;
        }
        let (n, na, at) = (self.n, node.names.len(), self.at(node, d));
        let from = if let Mode::Train(_) = mode { &self.regret } else { &self.strat };
        let x = from[node.street].row(at, na * n);
        let mut sum = take(n);
        for a in 0..na {
            for ((s, o), &r) in sum.iter_mut().zip(&mut out[a * n..(a + 1) * n]).zip(&x[a * n..(a + 1) * n]) {
                *o = r.max(0.0);
                *s += *o;
            }
        }
        let even = 1.0 / na as f32;
        for a in 0..na {
            for (o, &s) in out[a * n..(a + 1) * n].iter_mut().zip(&sum) {
                *o = if s > 0.0 { *o / s } else { even };
            }
        }
        give(sum);
    }

    /// Counterfactual values of player `p`'s hands (written over `out`).
    fn walk(&self, idx: usize, p: usize, reach: [&[f32]; NP], d: Deal, mode: Mode, out: &mut [f32]) {
        let n = self.n;
        if (0..NP).any(|o| o != p && reach[o].iter().all(|&x| x <= 0.0)) {
            out.fill(0.0);
            return;
        }
        let node = &self.nodes[idx];
        match node.kind {
            CHANCE => self.chance(node, p, reach, d, mode, out),
            ACTION if node.street == 2 => self.river(idx, p, reach, d, mode, out),
            ACTION => {
                let na = node.names.len();
                let mut sigma = take(na * n);
                self.sigma(idx, d, mode, &mut sigma);
                let mut next = take(n);
                let mut vals = take(if node.player == p { na * n } else { n });
                out.fill(0.0);
                for a in 0..na {
                    let sig = &sigma[a * n..(a + 1) * n];
                    for ((x, &r), &s) in next.iter_mut().zip(reach[node.player]).zip(sig) {
                        *x = r * s;
                    }
                    let mut r = reach;
                    r[node.player] = &next;
                    if node.player == p {
                        let v = &mut vals[a * n..(a + 1) * n];
                        self.walk(node.children[a], p, r, d, mode, v);
                        if mode == Mode::Best && self.locks[idx].is_none() {
                            for (o, &x) in out.iter_mut().zip(v.iter()) {
                                *o = if a == 0 { x } else { o.max(x) };
                            }
                        } else {
                            for ((o, &x), &s) in out.iter_mut().zip(v.iter()).zip(sig) {
                                *o += x * s;
                            }
                        }
                    } else {
                        self.walk(node.children[a], p, r, d, mode, &mut vals);
                        for (o, &x) in out.iter_mut().zip(vals.iter()) {
                            *o += x;
                        }
                    }
                }
                if node.player == p {
                    self.learn(idx, d, mode, reach[p], &sigma, &vals, out);
                }
                give(vals);
                give(next);
                give(sigma);
            }
            _ => self.terminal(node, d, p, reach, out),
        }
    }

    /// Regret and average strategy of a decision, after its values are known.
    #[allow(clippy::too_many_arguments)]
    fn learn(&self, idx: usize, d: Deal, mode: Mode, reach: &[f32], sigma: &[f32], vals: &[f32], out: &[f32]) {
        let (Mode::Train(disc), None) = (mode, &self.locks[idx]) else { return };
        let (node, n) = (&self.nodes[idx], self.n);
        let (na, at) = (node.names.len(), self.at(node, d));
        // the thread that has this runout is the only one here
        let (reg, avg) =
            unsafe { (self.regret[node.street].row_mut(at, na * n), self.strat[node.street].row_mut(at, na * n)) };
        for a in 0..na {
            let (reg, avg) = (&mut reg[a * n..(a + 1) * n], &mut avg[a * n..(a + 1) * n]);
            let (v, s) = (&vals[a * n..(a + 1) * n], &sigma[a * n..(a + 1) * n]);
            for i in 0..n {
                let k = if reg[i] > 0.0 { disc.pos } else { disc.neg };
                reg[i] = reg[i] * k + v[i] - out[i];
                avg[i] = avg[i] * disc.strat + reach[i] * s[i];
            }
        }
    }

    /// The river's betting in one go: first every reach, then the ends eight at a time, then the
    /// values back up. Same result as `walk`, several times faster.
    fn river(&self, root: usize, p: usize, reach: [&[f32]; NP], d: Deal, mode: Mode, out: &mut [f32]) {
        let (n, end) = (self.n, self.nodes[root].end);
        let (q, r) = ((p + 1) % NP, (p + 2) % NP);
        let here = &self.nodes[root..end];
        // where each node finds each player's reach: 0..3 the root's, then one per action
        let mut place = vec![[0usize, 1, 2]; here.len()];
        let acts: usize = here.iter().map(|x| x.names.len()).sum();
        let mut sigma = take(acts * n);
        let mut made = take(acts * n);
        let mut first = vec![0usize; here.len()]; // a node's first action among all
        let mut at = 0;
        for (i, node) in here.iter().enumerate() {
            let na = node.names.len();
            first[i] = at;
            if na == 0 {
                continue;
            }
            self.sigma(root + i, d, mode, &mut sigma[at * n..(at + na) * n]);
            let from = place[i][node.player];
            for a in 0..na {
                let (old, new) = made.split_at_mut((at + a) * n);
                let src = if from < NP { reach[from] } else { &old[(from - NP) * n..(from - NP + 1) * n] };
                for ((x, &w), &s) in new[..n].iter_mut().zip(src).zip(&sigma[(at + a) * n..(at + a + 1) * n]) {
                    *x = w * s;
                }
                let c = node.children[a] - root;
                place[c] = place[i];
                place[c][node.player] = NP + at + a;
            }
            at += na;
        }
        let find = |k: usize| if k < NP { reach[k] } else { &made[(k - NP) * n..(k - NP + 1) * n] };
        let mut ends: Vec<End> = vec![];
        for (i, node) in here.iter().enumerate() {
            if node.kind == ACTION {
                continue;
            }
            let (mine, total) = (node.put[p], self.pot + node.put.iter().sum::<f32>());
            let show = node.kind == SHOWDOWN && node.live[p];
            let (q, r) = if node.live[q] { (q, r) } else { (r, q) };
            ends.push(End {
                node: i,
                q: find(place[i][q]),
                r: find(place[i][r]),
                base: if node.kind == FOLD && node.live[p] { total - mine } else { -mine },
                total: if show { total } else { 0.0 },
                both: node.live[r],
            });
        }
        ends.sort_by_key(|e| e.total == 0.0);
        let mut vals = take(here.len() * n);
        let ord = &self.order[self.final_board(d)];
        for group in ends.chunks(LANES) {
            self.ends(ord, group, &mut vals);
        }
        let mut own = take(4 * n);
        for i in (0..here.len()).rev() {
            let node = &here[i];
            let na = node.names.len();
            if na == 0 {
                continue;
            }
            let (head, kids) = vals.split_at_mut((i + 1) * n);
            let v = &mut head[i * n..];
            let kid = |a: usize| {
                let c = node.children[a] - root - i - 1;
                &kids[c * n..(c + 1) * n]
            };
            v.fill(0.0);
            if node.player != p {
                (0..na).for_each(|a| v.iter_mut().zip(kid(a)).for_each(|(o, &x)| *o += x));
                continue;
            }
            let sig = &sigma[first[i] * n..(first[i] + na) * n];
            for a in 0..na {
                if mode == Mode::Best {
                    v.iter_mut().zip(kid(a)).for_each(|(o, &x)| *o = if a == 0 { x } else { o.max(x) });
                } else {
                    let s = &sig[a * n..(a + 1) * n];
                    v.iter_mut().zip(kid(a)).zip(s).for_each(|((o, &x), &s)| *o += x * s);
                }
            }
            if let Mode::Train(_) = mode {
                own.resize((na * n).max(own.len()), 0.0);
                (0..na).for_each(|a| own[a * n..(a + 1) * n].copy_from_slice(kid(a)));
                self.learn(root + i, d, mode, find(place[i][p]), sig, &own, v);
            }
        }
        out.copy_from_slice(&vals[..n]);
        [sigma, made, vals, own].into_iter().for_each(give);
    }

    /// Values of up to `LANES` ends of the same final board, as in `terminal`.
    fn ends(&self, ord: &Order, ends: &[End], vals: &mut [f32]) {
        let n = self.n;
        let lane = |f: &dyn Fn(&End) -> f32| {
            let mut v = V::ZERO;
            ends.iter().enumerate().for_each(|(k, e)| v.0[k] = f(e));
            v
        };
        let base = lane(&|e| e.base);
        let total = lane(&|e| e.total);
        let one = lane(&|e| f32::from(u8::from(!e.both)));
        let both = lane(&|e| f32::from(u8::from(e.both)));
        let (mut rq, mut rr) = (vec![V::ZERO; n], vec![V::ZERO; n]);
        for (k, e) in ends.iter().enumerate() {
            for i in 0..n {
                rq[i].0[k] = e.q[i];
                rr[i].0[k] = e.r[i];
            }
        }
        let (mut sq, mut sr, mut same) = (Many::new(), Many::new(), V::ZERO);
        for i in 0..n {
            sq.add(self.cards[i], rq[i]);
            sr.add(self.cards[i], rr[i]);
            same = same + rq[i] * rr[i];
        }
        let k = base * Many::together(&sq, &sr, same);
        let mut res = vec![V::ZERO; n];
        for i in 0..n {
            let c = self.cards[i];
            res[i] = k * (sq.without(c) + rq[i]) * (sr.without(c) + rr[i]);
        }
        if ends[0].total > 0.0 {
            let mut lq = Many::new();
            let mut lr = sr.scaled(one);
            let mut same = V::ZERO;
            let mut low: Vec<(V, V)> = vec![];
            let mut a = 0usize;
            for &e in &ord.ends {
                let g = &ord.hand[a..e as usize];
                a = e as usize;
                low.clear();
                for &h in g {
                    let c = self.cards[h as usize];
                    low.push((lq.without(c), lr.without(c) + one * rr[h as usize]));
                }
                for &h in g {
                    let h = h as usize;
                    lq.add(self.cards[h], rq[h]);
                    lr.add(self.cards[h], both * rr[h]);
                    same = same + rq[h] * rr[h];
                }
                let k = total * Many::together(&lq, &lr, same);
                for (&h, &(w, w2)) in g.iter().zip(&low) {
                    let h = h as usize;
                    let c = self.cards[h];
                    let t = lq.without(c) + rq[h] - w;
                    let t2 = lr.without(c) + rr[h] - w2;
                    let win = w * (w2 + t2 * V::all(0.5)) + t * (w2 * V::all(0.5) + t2 * V::all(1.0 / 3.0));
                    res[h] = res[h] + k * win;
                }
            }
        }
        for (k, e) in ends.iter().enumerate() {
            for (o, x) in vals[e.node * n..(e.node + 1) * n].iter_mut().zip(&res) {
                *o = x.0[k];
            }
        }
    }

    fn chance(&self, node: &Node, p: usize, reach: [&[f32]; NP], d: Deal, mode: Mode, out: &mut [f32]) {
        let n = self.n;
        let k = self.rest.len();
        let first = node.street == self.root;
        let one = |c: usize, sum: &mut [f32]| {
            let card = self.rest[c];
            let mut now = [take(n), take(n), take(n)];
            for (x, r) in now.iter_mut().zip(reach) {
                for ((x, &r), h) in x.iter_mut().zip(r).zip(&self.cards) {
                    *x = if h[0] == card || h[1] == card { 0.0 } else { r };
                }
            }
            let mut v = take(n);
            let deal = if first { Deal { turn: c, row: c } } else { Deal { turn: d.turn, row: d.turn * k + c } };
            self.walk(node.children[0], p, [&now[0], &now[1], &now[2]], deal, mode, &mut v);
            for ((s, &x), h) in sum.iter_mut().zip(&v).zip(&self.cards) {
                if h[0] != card && h[1] != card {
                    *s += x;
                }
            }
            give(v);
            now.into_iter().for_each(give);
        };
        out.fill(0.0);
        if first && self.threads > 1 {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..self.threads)
                    .map(|_| {
                        s.spawn(|| {
                            let mut sum = vec![0f32; n];
                            loop {
                                let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if c >= k {
                                    return sum;
                                }
                                one(c, &mut sum);
                            }
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for part in parts {
                for (o, x) in out.iter_mut().zip(part) {
                    *o += x;
                }
            }
        } else {
            for c in 0..k {
                if first || c != d.turn {
                    one(c, out);
                }
            }
        }
        // cards that miss the board and all three hands
        let left = (if first { k } else { k - 1 } - 6) as f32;
        out.iter_mut().for_each(|x| *x /= left);
    }

    fn root_reach(&self) -> [&[f32]; NP] {
        [&self.weights[0], &self.weights[1], &self.weights[2]]
    }

    fn run(&mut self, iterations: u32) {
        let mut out = vec![0f32; self.n];
        for _ in 0..iterations {
            self.iteration += 1;
            let t = self.iteration as f32;
            let a = (t - 1.0).powf(1.5);
            let disc = Disc { pos: a / (a + 1.0), neg: 0.5, strat: ((t - 1.0) / t).powi(2) };
            for p in 0..NP {
                self.walk(0, p, self.root_reach(), Deal { turn: 0, row: 0 }, Mode::Train(disc), &mut out);
            }
        }
    }

    /// Per hand of `p`: value in chips under the average strategies, and with his best response.
    fn values(&self, p: usize, best: bool, out: &mut [f32]) {
        let mode = if best { Mode::Best } else { Mode::Average };
        self.walk(0, p, self.root_reach(), Deal { turn: 0, row: 0 }, mode, out);
        let mut m = [vec![0f32; self.n], vec![0f32; self.n]];
        let (q, r) = (&self.weights[(p + 1) % NP], &self.weights[(p + 2) % NP]);
        let sums = [self.apart(q, &mut m[0]), self.apart(r, &mut m[1])];
        let same = q.iter().zip(r).map(|(a, b)| a * b).sum();
        let possible = Self::together(&sums[0], &sums[1], same);
        for i in 0..self.n {
            let mass = m[0][i] * m[1][i] * possible;
            out[i] = if mass > 1e-9 { out[i] / mass } else { f32::NAN };
        }
    }
}

// ------------------------------------------------------------------------------ C interface

/// `cards`: n pairs, `weights`: 3 x n, `scores`: strength of every hand on every final board
/// (boards x n, -1 = blocked), boards in the order of the cards still to come (flop: pairs i < j).
/// `live`: 1 for the players still in (two or three). `sizes`: for every street its bets then its raises in % of the pot, lengths in `counts`.
///
/// # Safety
/// The pointers must hold what is described above.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mw_new(
    n: usize, cards: *const u8, weights: *const f32, n_rest: usize, rest: *const u8, n_boards: usize,
    scores: *const i32, pot: f32, stack: f32, counts: *const usize, sizes: *const f32, max_raises: usize,
    allin: f32, threads: usize, live: *const u8,
) -> *mut Solver {
    use std::slice::from_raw_parts as raw;
    let cards: Vec<[u8; 2]> = raw(cards, 2 * n).chunks(2).map(|c| [c[0], c[1]]).collect();
    let w = raw(weights, NP * n);
    let rest = raw(rest, n_rest).to_vec();
    let root = 2 - match n_boards { 1 => 0, b if b == n_rest => 1, _ => 2 };
    let order = raw(scores, n_boards * n)
        .chunks(n)
        .map(|s| {
            let mut hand: Vec<u16> = (0..n as u16).filter(|&i| s[i as usize] >= 0).collect();
            hand.sort_by_key(|&i| s[i as usize]);
            let ends = (1..=hand.len())
                .filter(|&k| k == hand.len() || s[hand[k] as usize] != s[hand[k - 1] as usize])
                .map(|k| k as u16)
                .collect();
            Order { hand, ends }
        })
        .collect();
    let mut pair = vec![];
    if root == 0 {
        pair = vec![0u32; n_rest * n_rest];
        let mut b = 0;
        for i in 0..n_rest {
            for j in i + 1..n_rest {
                pair[i * n_rest + j] = b;
                pair[j * n_rest + i] = b;
                b += 1;
            }
        }
    }
    let counts = raw(counts, 6);
    let mut from = raw(sizes, counts.iter().sum()).iter().copied();
    let lists: Vec<Vec<f32>> = counts.iter().map(|&c| from.by_ref().take(c).collect()).collect();
    let shape = Shape {
        bets: std::array::from_fn(|s| lists[2 * s].clone()),
        raises: std::array::from_fn(|s| lists[2 * s + 1].clone()),
        max_raises,
        allin,
    };
    let mut b = Builder { shape: &shape, pot, stack, nodes: vec![], width: [0; 3] };
    let live: [bool; NP] = std::array::from_fn(|p| *live.add(p) != 0);
    let todo: Vec<usize> = (0..NP).filter(|&p| live[p]).collect();
    b.add(root, 0.0, [0.0; NP], live, &todo, 0);
    let (nodes, width) = (b.nodes, b.width);
    let len = |s: usize| if s < root { 0 } else { n_rest.pow((s - root) as u32) * width[s] * n };
    let locks = nodes.iter().map(|_| None).collect();
    Box::into_raw(Box::new(Solver {
        n,
        cards,
        weights: std::array::from_fn(|p| w[p * n..(p + 1) * n].to_vec()),
        pot,
        root,
        rest,
        order,
        pair,
        nodes,
        width,
        regret: std::array::from_fn(|s| Arena::new(len(s))),
        strat: std::array::from_fn(|s| Arena::new(len(s))),
        locks,
        iteration: 0,
        threads,
    }))
}

/// # Safety
/// `s` comes from `mw_new` and is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn mw_free(s: *mut Solver) {
    drop(Box::from_raw(s));
}

/// # Safety
/// `s` comes from `mw_new`.
#[no_mangle]
pub unsafe extern "C" fn mw_run(s: *mut Solver, iterations: u32) {
    (*s).run(iterations);
}

/// Values of all three players, [3, n]; hands that cannot be dealt: NaN.
///
/// # Safety
/// `s` comes from `mw_new`, `out` holds 3 x n numbers.
#[no_mangle]
pub unsafe extern "C" fn mw_values(s: *const Solver, best: bool, out: *mut f32) {
    let s = &*s;
    for (p, o) in std::slice::from_raw_parts_mut(out, NP * s.n).chunks_mut(s.n).enumerate() {
        s.values(p, best, o);
    }
}

/// Turn root: equity of every hand against each opponent alone if nobody bets any more,
/// [player, next / next but one, n].
///
/// # Safety
/// `s` comes from `mw_new` with four board cards, `out` holds 6 x n numbers.
#[no_mangle]
pub unsafe extern "C" fn mw_equity(s: *const Solver, out: *mut f32) {
    let s = &*s;
    let out = std::slice::from_raw_parts_mut(out, 2 * NP * s.n);
    let mut left = vec![0f32; s.n];
    for q in 0..NP {
        let reach = &s.weights[q];
        let mut won = vec![0f32; s.n];
        for ord in &s.order {
            let (mut sum, mut a) = (Sums::new(), 0);
            for &e in &ord.ends {
                let g = &ord.hand[a..e as usize];
                a = e as usize;
                g.iter().for_each(|&h| won[h as usize] += sum.without(s.cards[h as usize]) / 2.0);
                g.iter().for_each(|&h| sum.add(s.cards[h as usize], reach[h as usize]));
                g.iter().for_each(|&h| won[h as usize] += (sum.without(s.cards[h as usize]) + reach[h as usize]) / 2.0);
            }
        }
        s.apart(reach, &mut left);
        let rivers = (s.order.len() - 4) as f32; // those that miss both hands
        for (p, k) in [((q + 2) % NP, 0), ((q + 1) % NP, 1)] {
            for i in 0..s.n {
                out[(2 * p + k) * s.n + i] = if left[i] > 1e-9 { won[i] / left[i] / rivers } else { 0.0 };
            }
        }
    }
}

/// One node of the root street as numbers: kind, player, live (3), actions, then per action its
/// name, child and total. Returns how many were written.
///
/// # Safety
/// `s` comes from `mw_new`, `out` holds at least 64 numbers.
#[no_mangle]
pub unsafe extern "C" fn mw_node(s: *const Solver, node: usize, out: *mut f64) -> usize {
    let nd = &(&(*s).nodes)[node];
    let mut v = vec![f64::from(nd.kind), nd.player as f64];
    v.extend(nd.live.iter().map(|&x| f64::from(u8::from(x))));
    v.push(nd.names.len() as f64);
    for a in 0..nd.names.len() {
        v.extend([f64::from(nd.names[a]), nd.children[a] as f64, f64::from(nd.to[a])]);
    }
    std::ptr::copy_nonoverlapping(v.as_ptr(), out, v.len());
    v.len()
}

/// Average strategy of a decision on the root street, [actions, n].
///
/// # Safety
/// `s` comes from `mw_new`, `out` holds actions x n numbers.
#[no_mangle]
pub unsafe extern "C" fn mw_strategy(s: *const Solver, node: usize, out: *mut f32) {
    let s = &*s;
    let len = s.nodes[node].names.len() * s.n;
    s.sigma(node, Deal { turn: 0, row: 0 }, Mode::Average, std::slice::from_raw_parts_mut(out, len));
}

/// Fix the strategy of a decision on the root street, [actions, n].
///
/// # Safety
/// `s` comes from `mw_new`, `strategy` holds actions x n numbers.
#[no_mangle]
pub unsafe extern "C" fn mw_lock(s: *mut Solver, node: usize, strategy: *const f32) {
    let s = &mut *s;
    let len = (&s.nodes)[node].names.len() * s.n;
    s.locks[node] = Some(std::slice::from_raw_parts(strategy, len).to_vec());
}
