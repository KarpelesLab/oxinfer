//! Numerical comparisons with Diffusers 0.44.0, CPU float32. Predictions
//! depend on the actual scaled latent and timestep at every evaluation.
use super::*;

fn schedule(name: &str, config: &str) -> Result<Schedule> {
    let dir = crate::testdir::TestDir::new(&format!("sd-sampler-{name}"));
    let path = dir.join("scheduler_config.json");
    std::fs::write(&path, config)?;
    Schedule::load(&path)
}

struct Case {
    sampler: Sampler,
    times: &'static [f64],
    eps: [[f64; 3]; 4],
    v: [[f64; 3]; 4],
}

// DPMSolverMultistepScheduler (order 2, midpoint), UniPCMultistepScheduler
// (BH2, order 2), DDIMScheduler (clip_sample=false), KDPM2DiscreteScheduler.
// Four steps, scaled_linear betas from 0.00085 to 0.012, 1000 training steps.
// For sde-dpmsolver++, variance_noise is the next 3 values from Rng(73).
const CASES: &[Case] = &[
    Case {
        sampler: Sampler::Dpmpp2m,
        times: &[999.0, 749.0, 500.0, 250.0],
        eps: [
            [0.83491081, -3.36096716, -0.36705136],
            [1.62531281, -6.04018068, -1.05916333],
            [2.32222843, -8.49174500, -1.60822034],
            [2.61621094, -9.45430660, -1.88892210],
        ],
        v: [
            [0.29052547, -1.53720617, 0.12440273],
            [0.25863355, -1.26032043, 0.03659234],
            [0.23190647, -1.05031502, -0.02188467],
            [0.16487937, -0.66222596, -0.07351618],
        ],
    },
    Case {
        sampler: Sampler::Dpmpp2mKarras,
        times: &[999.0, 687.0, 146.0, 0.0],
        eps: [
            [1.02808571, -3.95054913, -0.58092630],
            [2.58132863, -9.25993538, -1.91058207],
            [2.56160212, -9.54393196, -1.65271592],
            [2.55335212, -9.51319504, -1.64739311],
        ],
        v: [
            [0.27986747, -1.44392169, 0.09454174],
            [0.17266481, -0.70565772, -0.06864787],
            [0.23592198, -1.13439608, 0.02292122],
            [0.23496188, -1.12977958, 0.02282794],
        ],
    },
    Case {
        sampler: Sampler::Dpmpp2mSdeKarras,
        times: &[999.0, 687.0, 146.0, 0.0],
        eps: [
            [1.08238220, -3.09682727, -1.05753684],
            [2.60862732, -4.69325352, -3.48553348],
            [2.47985721, -3.18140674, -3.42782879],
            [2.47187066, -3.17116070, -3.41678905],
        ],
        v: [
            [0.17194223, -0.04673616, -0.23562008],
            [-0.09149863, 0.73280376, 0.29561451],
            [-0.13551405, 0.78512228, 0.60389000],
            [-0.13496257, 0.78192717, 0.60143244],
        ],
    },
    Case {
        sampler: Sampler::UniPc,
        times: &[999.0, 749.0, 500.0, 250.0],
        eps: [
            [0.83491081, -3.36096716, -0.36705136],
            [1.61008465, -6.04550791, -1.00677979],
            [2.28573132, -8.47897434, -1.50018585],
            [2.57492256, -9.43985939, -1.76670516],
        ],
        v: [
            [0.29052547, -1.53720617, 0.12440273],
            [0.26376474, -1.29888344, 0.04661562],
            [0.24259511, -1.12105465, -0.00758123],
            [0.17289002, -0.71524215, -0.06279638],
        ],
    },
    Case {
        sampler: Sampler::Ddim,
        times: &[750.0, 500.0, 250.0, 0.0],
        eps: [
            [0.58105564, -2.74040794, 0.01975888],
            [0.82866782, -3.68852925, -0.12245964],
            [0.92966235, -4.03865194, -0.20555797],
            [0.92666823, -4.02564478, -0.20489593],
        ],
        v: [
            [0.27063674, -1.39386463, 0.08975525],
            [0.22236767, -1.03518224, -0.00173731],
            [0.16240540, -0.67617750, -0.05603273],
            [0.16174449, -0.67342585, -0.05580471],
        ],
    },
    Case {
        sampler: Sampler::Kdpm2,
        times: &[999.0, 851.75927734375, 666.0, 505.71856689453125, 333.0, 28.21885108947754, 0.0],
        eps: [
            [3.11517334, -13.15292072, -0.94940877],
            [2.67891026, -10.76362228, -1.19174230],
            [2.40161991, -9.65135384, -1.06711102],
            [2.39286757, -9.61618042, -1.06322205],
        ],
        v: [
            [0.91191626, -4.83126640, 0.39473462],
            [0.38234496, -1.88356113, 0.06807986],
            [0.32859722, -1.63154113, 0.06725936],
            [0.32712084, -1.62421083, 0.06695718],
        ],
    },
];

#[test]
fn trajectories_match_diffusers() -> Result<()> {
    let mut s = schedule("trajectory", "{}")?;
    for &Case { sampler, times, eps, v } in CASES {
        for (prediction, expected) in [(Prediction::Epsilon, eps), (Prediction::V, v)] {
            s.prediction = prediction;
            let (ts, sigmas, init) = s.plan_for(4, sampler);
            let mut solver = s.solver(sampler, &ts, &sigmas);
            let mut x = [0.3125, -1.75, 0.2].map(|v| v * init as f32);
            let mut rng = Rng::new(73);
            let mut calls = 0;
            for (i, target) in expected.into_iter().enumerate() {
                solver.advance(&mut x, i, &mut rng, &mut |raw, t, sigma| {
                    assert!((t - times[calls]).abs() < 0.001, "{sampler:?} call {calls}: {t}");
                    calls += 1;
                    let scale = Schedule::scale_input(sigma);
                    Ok(raw
                        .iter()
                        .zip([0.0625, -0.875, 0.4])
                        .map(|(&v, b)| 0.125 * (v * scale) + b * t as f32 * 0.001)
                        .collect())
                })?;
                // KDPM2 also stores the unscaled latent between calls.
                let scale = if sampler == Sampler::Kdpm2 {
                    1.
                } else {
                    Schedule::scale_input(sigmas[i + 1])
                };
                for (out, reference) in x.into_iter().zip(target) {
                    let actual = (out * scale) as f64;
                    assert!(
                        (actual - reference).abs() < 2e-5,
                        "{sampler:?} {prediction:?} step {i}: {actual} vs {reference}"
                    );
                }
            }
            assert_eq!(calls, times.len());
        }
    }
    Ok(())
}

#[test]
fn discrete_grids_honor_offsets_and_reference_rounding() -> Result<()> {
    let s = schedule("rounding", "{}")?;
    // NumPy linspace multiplies by 999/30, just below 499.5 at the midpoint.
    assert_eq!(s.plan_for(30, Sampler::UniPc).0[15], 499.);
    let leading = schedule("leading", r#"{"timestep_spacing":"leading","steps_offset":1}"#)?;
    assert_eq!(leading.plan_for(4, Sampler::Ddim).0, [751., 501., 251., 1.]);
    assert_eq!(leading.plan_for(4, Sampler::Dpmpp2m).0, [801., 601., 401., 201.]);
    let trailing = schedule("trailing", r#"{"timestep_spacing":"trailing"}"#)?;
    assert_eq!(trailing.plan_for(4, Sampler::Ddim).0, [999., 749., 499., 249.]);
    assert_eq!(
        leading.plan_for(4, Sampler::Dpmpp2mKarras),
        trailing.plan_for(4, Sampler::Dpmpp2mKarras)
    );
    Ok(())
}

#[test]
fn a_partial_trajectory_starts_without_history() -> Result<()> {
    let s = schedule("partial", "{}")?;
    for c in CASES {
        let (ts, sigmas, _) = s.plan_for(5, c.sampler);
        let mut solver = s.solver(c.sampler, &ts, &sigmas);
        let mut rng = Rng::new(42);
        let mut x = [1.25];
        solver.advance(&mut x, 3, &mut rng, &mut |_, _, _| Ok(vec![0.25]))?;
        let expected = 1.25 + (sigmas[4] - sigmas[3]) * 0.25;
        if c.sampler != Sampler::Dpmpp2mSdeKarras {
            assert!((x[0] as f64 - expected).abs() < 1e-5, "{:?}", c.sampler);
        }
        assert!(solver.advance(&mut x, 3, &mut rng, &mut |_, _, _| unreachable!()).is_err());
        let mut calls = 0;
        solver.advance(&mut x, 4, &mut rng, &mut |_, _, _| {
            calls += 1;
            Ok(vec![0.125])
        })?;
        assert_eq!(calls, 1);
        assert!(x[0].is_finite());
        // SDE consumes exactly one increment here. No final-step noise.
        let mut other = Rng::new(42);
        if c.sampler == Sampler::Dpmpp2mSdeKarras {
            other.normal();
        }
        assert_eq!(rng.normal(), other.normal());
    }
    Ok(())
}

#[test]
fn midpoint_error_does_not_commit_the_first_half_step() -> Result<()> {
    let s = schedule("midpoint", "{}")?;
    let (ts, sigmas, _) = s.plan_for(3, Sampler::Kdpm2);
    let mut solver = s.solver(Sampler::Kdpm2, &ts, &sigmas);
    let mut rng = Rng::new(2);
    let mut x = [1.];
    let err = solver.advance(&mut x, 0, &mut rng, &mut |_, _, sigma| {
        if sigma < sigmas[0] {
            bail!("midpoint cancelled")
        }
        Ok(vec![0.25])
    });
    assert_eq!(err.unwrap_err().to_string(), "midpoint cancelled");
    assert_eq!(x, [1.]);
    assert!(solver.advance(&mut x, 0, &mut rng, &mut |_, _, _| Ok(Vec::new())).is_err());
    solver.advance(&mut x, 0, &mut rng, &mut |_, _, _| Ok(vec![0.25]))?;
    assert_ne!(x, [1.]);
    Ok(())
}
