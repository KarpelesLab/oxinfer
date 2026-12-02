//! A small tree-structured Parzen estimator (TPE) for the search of [`super`]: one or two
//! objectives, all minimized, over floats in a range and categorical choices.
//!
//! This follows the published algorithm (Bergstra et al. 2011, "Algorithms for Hyper-Parameter
//! Optimization"; Ozaki et al. 2020 for several objectives) with the settings Heretic gives
//! Optuna's `TPESampler`: uniform random startup trials, a joint ("multivariate") density over
//! all parameters, 128 candidates per trial drawn from the density of the good trials and ranked
//! by the ratio of the two densities. With two objectives the good trials are the first
//! non-dominated fronts, the last front cut by greedy hypervolume selection, and they are
//! weighted by their hypervolume contribution. It is written from those descriptions, shares no
//! code with Optuna, and does not reproduce Optuna's trial sequence for a seed.
//!
//! A suggestion depends only on the seed, the trial number and the trials before it, so a
//! search stopped and resumed from its journal continues as it would have.

/// What a parameter ranges over.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Dist {
    /// A float in `low..=high`.
    Float { low: f64, high: f64 },
    /// One of `n` choices, as an index.
    Choice { n: usize },
}

/// A finished trial: its point (a choice as its index) and its objective values.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub x: Vec<f64>,
    pub values: Vec<f64>,
}

/// The sampler's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tpe {
    /// Trials drawn uniformly before the estimator is used.
    pub n_startup: usize,
    /// Candidates drawn per trial.
    pub n_candidates: usize,
    pub seed: u64,
}

impl Default for Tpe {
    fn default() -> Self {
        Tpe {
            n_startup: 30,
            n_candidates: 128,
            seed: 0,
        }
    }
}

/// splitmix64 seeded per trial; xorshift64* after.
struct Rng(u64);

impl Rng {
    fn new(seed: u64, trial: u64) -> Self {
        let mut z = seed ^ trial.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng((z ^ (z >> 31)) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Standard normal (Box-Muller).
    fn normal(&mut self) -> f64 {
        let u = (1.0 - self.unit()).max(f64::MIN_POSITIVE);
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
    /// An index drawn with the probabilities `w` (which sum to 1).
    fn pick(&mut self, w: &[f64]) -> usize {
        let mut u = self.unit();
        for (i, p) in w.iter().enumerate() {
            if u < *p {
                return i;
            }
            u -= p;
        }
        w.len() - 1
    }
}

/// The error function (Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let y = 1.0 - poly * (-x * x).exp();
    if x < 0.0 { -y } else { y }
}

fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))
}

/// Whether `a` dominates `b`: no worse in every objective and better in one.
pub fn dominates(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y) && a.iter().zip(b).any(|(x, y)| x < y)
}

/// The indices of the points no other point dominates (duplicates of a front point included),
/// in their order.
pub fn pareto_front(values: &[Vec<f64>]) -> Vec<usize> {
    (0..values.len())
        .filter(|&i| !values.iter().any(|v| dominates(v, &values[i])))
        .collect()
}

/// The area dominated by `points` (two objectives, minimized) up to the reference point `r`.
fn hypervolume2(points: &[[f64; 2]], r: [f64; 2]) -> f64 {
    let mut p: Vec<[f64; 2]> = points.iter().copied().filter(|q| q[0] < r[0] && q[1] < r[1]).collect();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let (mut area, mut best) = (0.0, r[1]);
    for q in p {
        if q[1] < best {
            area += (r[0] - q[0]) * (best - q[1]);
            best = q[1];
        }
    }
    area
}

/// The good trials of `obs` (indices) and their weights.
fn split(obs: &[Observation]) -> (Vec<usize>, Vec<f64>) {
    let n = obs.len();
    let n_below = (n as f64 * 0.1).ceil().min(25.0) as usize;
    let m = obs[0].values.len();
    if m == 1 {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| obs[a].values[0].total_cmp(&obs[b].values[0]).then(a.cmp(&b)));
        idx.truncate(n_below);
        let w = vec![1.0; idx.len()];
        return (idx, w);
    }
    assert_eq!(m, 2, "one or two objectives");
    let pt = |i: usize| [obs[i].values[0], obs[i].values[1]];
    // The reference point: a little past the worst value of each objective.
    let mut r = [f64::NEG_INFINITY; 2];
    for o in obs {
        for (k, slot) in r.iter_mut().enumerate() {
            *slot = slot.max(o.values[k]);
        }
    }
    for v in r.iter_mut() {
        *v = if *v > 0.0 {
            *v * 1.1
        } else if *v < 0.0 {
            *v * 0.9
        } else {
            1e-12
        };
    }
    // Whole non-dominated fronts while they fit.
    let mut left: Vec<usize> = (0..n).collect();
    let mut below: Vec<usize> = Vec::new();
    while below.len() < n_below && !left.is_empty() {
        let front: Vec<usize> = left
            .iter()
            .copied()
            .filter(|&i| !left.iter().any(|&j| dominates(&obs[j].values, &obs[i].values)))
            .collect();
        left.retain(|i| !front.contains(i));
        if below.len() + front.len() <= n_below {
            below.extend(front);
        } else {
            // The front that does not fit: the points that add the most hypervolume, one by one.
            let mut rest = front;
            while below.len() < n_below {
                let have: Vec<[f64; 2]> = below.iter().map(|&i| pt(i)).collect();
                let base = hypervolume2(&have, r);
                let (mut best, mut gain) = (0, f64::NEG_INFINITY);
                for (k, &i) in rest.iter().enumerate() {
                    let mut with = have.clone();
                    with.push(pt(i));
                    let g = hypervolume2(&with, r) - base;
                    if g > gain {
                        (best, gain) = (k, g);
                    }
                }
                below.push(rest.remove(best));
            }
        }
    }
    below.sort_unstable();
    // Weights: each good trial's own share of the hypervolume.
    let all: Vec<[f64; 2]> = below.iter().map(|&i| pt(i)).collect();
    let total = hypervolume2(&all, r);
    let mut w: Vec<f64> = (0..all.len())
        .map(|k| {
            let without: Vec<[f64; 2]> = all.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, p)| *p).collect();
            (total - hypervolume2(&without, r)).max(0.0)
        })
        .collect();
    let max = w.iter().copied().fold(0.0, f64::max);
    for v in w.iter_mut() {
        *v = if max > 0.0 { (*v / max).max(1e-12) } else { 1.0 };
    }
    (below, w)
}

/// A mixture of product kernels over the space: one per trial and a wide one for the prior.
struct Parzen {
    /// Mixture weights, summing to 1.
    w: Vec<f64>,
    /// Per parameter, per component.
    dims: Vec<DimKernel>,
}

enum DimKernel {
    /// Truncated normals: (mean, sigma) per component.
    Float { low: f64, high: f64, k: Vec<(f64, f64)> },
    /// Probabilities of the choices per component.
    Choice { p: Vec<Vec<f64>> },
}

impl Parzen {
    fn new(space: &[Dist], xs: &[&[f64]], weights: &[f64]) -> Self {
        let n = xs.len();
        let mut w: Vec<f64> = weights.to_vec();
        w.push(1.0); // the prior
        let sum: f64 = w.iter().sum();
        w.iter_mut().for_each(|v| *v /= sum);
        let d = space.len() as f64;
        let dims = space
            .iter()
            .enumerate()
            .map(|(j, dist)| match *dist {
                Dist::Float { low, high } => {
                    let range = high - low;
                    // One bandwidth for the whole mixture, shrinking with the number of trials.
                    let sigma = (0.2 * (n.max(1) as f64).powf(-1.0 / (d + 4.0)) * range).clamp(range / (1 + n).min(100) as f64, range);
                    let mut k: Vec<(f64, f64)> = xs.iter().map(|x| (x[j], sigma)).collect();
                    k.push((0.5 * (low + high), range));
                    DimKernel::Float { low, high, k }
                }
                Dist::Choice { n: c } => {
                    let prior = 1.0 / (n + 1) as f64;
                    let mut p: Vec<Vec<f64>> = xs
                        .iter()
                        .map(|x| {
                            let mut row = vec![prior; c];
                            row[(x[j] as usize).min(c - 1)] += 1.0;
                            let s: f64 = row.iter().sum();
                            row.iter_mut().for_each(|v| *v /= s);
                            row
                        })
                        .collect();
                    p.push(vec![1.0 / c as f64; c]);
                    DimKernel::Choice { p }
                }
            })
            .collect();
        Parzen { w, dims }
    }

    fn sample(&self, rng: &mut Rng) -> Vec<f64> {
        let c = rng.pick(&self.w);
        self.dims
            .iter()
            .map(|dim| match dim {
                DimKernel::Float { low, high, k } => {
                    let (mu, sigma) = k[c];
                    for _ in 0..64 {
                        let v = mu + sigma * rng.normal();
                        if (*low..=*high).contains(&v) {
                            return v;
                        }
                    }
                    mu.clamp(*low, *high)
                }
                DimKernel::Choice { p } => rng.pick(&p[c]) as f64,
            })
            .collect()
    }

    fn log_pdf(&self, x: &[f64]) -> f64 {
        let mut terms: Vec<f64> = self.w.iter().map(|w| w.ln()).collect();
        for (dim, &v) in self.dims.iter().zip(x) {
            match dim {
                DimKernel::Float { low, high, k } => {
                    for (t, &(mu, sigma)) in terms.iter_mut().zip(k) {
                        let z = (v - mu) / sigma;
                        let mass = (normal_cdf((high - mu) / sigma) - normal_cdf((low - mu) / sigma)).max(1e-12);
                        *t += -0.5 * z * z - (sigma * (2.0 * std::f64::consts::PI).sqrt()).ln() - mass.ln();
                    }
                }
                DimKernel::Choice { p } => {
                    for (t, row) in terms.iter_mut().zip(p) {
                        *t += row[(v as usize).min(row.len() - 1)].ln();
                    }
                }
            }
        }
        let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        max + terms.iter().map(|t| (t - max).exp()).sum::<f64>().ln()
    }
}

impl Tpe {
    /// The point of trial `trial` (0-based) given the trials finished before it.
    pub fn suggest(&self, space: &[Dist], history: &[Observation], trial: usize) -> Vec<f64> {
        let mut rng = Rng::new(self.seed, trial as u64);
        if history.len() < self.n_startup.max(2) {
            return space
                .iter()
                .map(|d| match *d {
                    Dist::Float { low, high } => low + (high - low) * rng.unit(),
                    Dist::Choice { n } => ((rng.unit() * n as f64) as usize).min(n - 1) as f64,
                })
                .collect();
        }
        let (below, weights) = split(history);
        let good: Vec<&[f64]> = below.iter().map(|&i| &history[i].x[..]).collect();
        let rest: Vec<&[f64]> = (0..history.len())
            .filter(|i| !below.contains(i))
            .map(|i| &history[i].x[..])
            .collect();
        let l = Parzen::new(space, &good, &weights);
        let g = Parzen::new(space, &rest, &vec![1.0; rest.len()]);
        let mut best: Option<(f64, Vec<f64>)> = None;
        for _ in 0..self.n_candidates.max(1) {
            let x = l.sample(&mut rng);
            let score = l.log_pdf(&x) - g.log_pdf(&x);
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, x));
            }
        }
        best.unwrap().1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(tpe: Tpe, space: &[Dist], trials: usize, f: &dyn Fn(&[f64]) -> Vec<f64>) -> Vec<Observation> {
        let mut h: Vec<Observation> = Vec::new();
        for t in 0..trials {
            let x = tpe.suggest(space, &h, t);
            let values = f(&x);
            h.push(Observation { x, values });
        }
        h
    }

    #[test]
    fn erf_and_hypervolume() {
        for (x, want) in [(0.0, 0.0), (0.5, 0.520_499_877_8), (1.0, 0.842_700_792_9), (-2.0, -0.995_322_265)] {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x})");
        }
        let hv = hypervolume2(&[[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [3.0, 3.0]], [4.0, 4.0]);
        assert!((hv - 6.0).abs() < 1e-12, "{hv}");
        assert_eq!(
            pareto_front(&[vec![1.0, 3.0], vec![2.0, 2.0], vec![2.5, 2.5], vec![3.0, 1.0]]),
            vec![0, 1, 3]
        );
    }

    /// On a known function the estimator's trials end closer to the minimum than uniform draws
    /// do, over several seeds, and the choice parameter settles on the right branch.
    #[test]
    fn finds_the_minimum_of_a_known_function() {
        let space = [
            Dist::Float { low: -2.0, high: 2.0 },
            Dist::Float { low: -2.0, high: 2.0 },
            Dist::Choice { n: 2 },
        ];
        let f = |x: &[f64]| vec![(x[0] - 0.3).powi(2) + (x[1] + 0.7).powi(2) + if x[2] == 1.0 { 0.0 } else { 1.0 }];
        let best = |h: &[Observation]| h.iter().map(|o| o.values[0]).fold(f64::INFINITY, f64::min);
        let (mut tpe_sum, mut rnd_sum, mut right) = (0.0, 0.0, 0);
        for seed in 0..8 {
            let h = run(
                Tpe {
                    n_startup: 15,
                    n_candidates: 128,
                    seed,
                },
                &space,
                90,
                &f,
            );
            tpe_sum += best(&h);
            right += h[60..].iter().filter(|o| o.x[2] == 1.0).count();
            let r = run(
                Tpe {
                    n_startup: 1000,
                    n_candidates: 128,
                    seed,
                },
                &space,
                90,
                &f,
            );
            rnd_sum += best(&r);
        }
        assert!(tpe_sum / 8.0 < 0.01, "mean best {}", tpe_sum / 8.0);
        assert!(tpe_sum < 0.3 * rnd_sum, "tpe {tpe_sum} random {rnd_sum}");
        assert!(right > 8 * 30 * 8 / 10, "{right} of 240 late trials on the right branch");
    }

    /// Two objectives whose Pareto set is `0 <= x <= 1` in `-3..3`: the trials after the
    /// startup concentrate there (a sixth of the range, a little more with the margin).
    #[test]
    fn two_objectives_concentrate_on_the_pareto_set() {
        let space = [Dist::Float { low: -3.0, high: 3.0 }, Dist::Float { low: -3.0, high: 3.0 }];
        let f = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1], (x[0] - 1.0).powi(2) + x[1] * x[1]];
        let mut inside = 0;
        for seed in 0..4 {
            let h = run(
                Tpe {
                    n_startup: 20,
                    n_candidates: 128,
                    seed,
                },
                &space,
                100,
                &f,
            );
            inside += h[40..]
                .iter()
                .filter(|o| (-0.3..=1.3).contains(&o.x[0]) && o.x[1].abs() < 0.5)
                .count();
            // The front found covers both ends.
            let vals: Vec<Vec<f64>> = h.iter().map(|o| o.values.clone()).collect();
            let front = pareto_front(&vals);
            assert!(
                front.iter().any(|&i| h[i].values[0] < 0.1),
                "seed {seed}: no point near the first optimum"
            );
            assert!(
                front.iter().any(|&i| h[i].values[1] < 0.1),
                "seed {seed}: no point near the second optimum"
            );
        }
        // Uniform draws would put 1.6 / 6 * 1 / 6 = 4% of them there; a quarter is asked for.
        assert!(inside > 240 / 4, "{inside} of 240 late trials near the Pareto set");
    }

    #[test]
    fn a_suggestion_depends_only_on_seed_trial_and_history() {
        let space = [Dist::Float { low: 0.0, high: 1.0 }, Dist::Choice { n: 3 }];
        let f = |x: &[f64]| vec![(x[0] - 0.5).abs(), x[1]];
        let tpe = Tpe {
            n_startup: 5,
            n_candidates: 32,
            seed: 7,
        };
        let h = run(tpe, &space, 20, &f);
        // Resuming from the first 12 trials gives the same 13th.
        assert_eq!(tpe.suggest(&space, &h[..12], 12), h[12].x);
        assert_ne!(Tpe { seed: 8, ..tpe }.suggest(&space, &h[..12], 12), h[12].x);
        for o in &h {
            assert!((0.0..=1.0).contains(&o.x[0]) && o.x[1] < 3.0);
        }
    }
}
