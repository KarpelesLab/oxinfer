# Stable Diffusion samplers

Choose a sampler per image request. For example, to use deterministic DPM++ 2M with a Karras schedule on a local SD 1.5 checkpoint, run

```sh
oxinfer --model models/sd-v1-5 -p "a painted wooden lighthouse on a cliff" \
    --sampler dpmpp_2m_karras --steps 25 --guidance 7.5 --size 512x512 --seed 7 -o lighthouse.png
```

Use the same spelling for the `sampler` request field. The choice affects the denoising loop and leaves the model weights unchanged. See [Stable Diffusion](stable-diffusion.md) for checkpoint formats, image edits and LoRAs.

| Sampler | What it does | UNet evaluations for N steps |
|---|---|---:|
| `dpmpp_2m` | Deterministic DPM-Solver++ 2M, midpoint update with one previous prediction | N |
| `dpmpp_2m_karras` | Same solver, with a Karras noise grid | N |
| `dpmpp_2m_sde_karras` | Stochastic DPM-Solver++ 2M, Karras grid, η = 1 | N |
| `unipc` | Order-two UniPC with BH2 correction using the current prediction | N |
| `ddim` | Deterministic DDIM, η = 0, unclipped latents | N |
| `kdpm2` | Deterministic DPM2 with a second evaluation at a geometric midpoint | 2N − 1 |
| `euler`, `euler_trailing` | First-order Euler, with optional forced trailing spacing | N |
| `euler_a`, `euler_a_trailing` | Euler ancestral, with optional forced trailing spacing | N |
| `lcm` | Latent consistency boundary scaling for models such as LCM-LoRA | N |

Here N counts the intervals actually run. For image edits strength may select only the last part of the grid. Each evaluation includes all active guidance branches. KDPM2 at 20 steps therefore costs 39 evaluations, while UniPC at 20 costs 20. For few-step distillations, follow the checkpoint's recommended sampler and guidance.

Names are case insensitive. `DPMS`, `DPM++` and `DPM++ 2M` select `dpmpp_2m`. `Spot's DPM++2MSDEKarras` and `DPM++ 2M SDE Karras` select `dpmpp_2m_sde_karras`. Record the canonical name, seed, steps, size, prompt, guidance, model and any adapters to repeat a run. SDE consumes fresh noise from the image's seeded random stream on each nonterminal interval. Other implementations may use a different generator or a Brownian tree, so equal seed numbers alone do not imply identical images across applications.

## Grids and model input

A training timestep has cumulative signal power $\bar\alpha$ and noise ratio $s = \sqrt{(1-\bar\alpha)/\bar\alpha}$. The sampler stores $x=x_t/\sqrt{\bar\alpha}$. Each UNet call sees $x/\sqrt{1+s^2}$. For an epsilon model the denoised estimate is $D=x-s\epsilon$. For velocity prediction it is $D=x/(1+s^2)-sv/\sqrt{1+s^2}$.

DPM++ and UniPC start with a unit normal in model coordinates. With linspace or leading spacing they take the descending grid of N+1 points and drop its last point. DDIM uses N points and defaults to leading spacing. A checkpoint's `timestep_spacing` and leading `steps_offset` apply to these discrete grids. The Karras variants instead interpolate linearly from the largest to the smallest training sigma in $s^{1/7}$, raise the result to the seventh power and round the log-interpolated timestep for each UNet call. The solver retains the continuous sigmas.

DDIM uses the integer training stride $\lfloor T/N\rfloor$ for T training steps, including with linspace and trailing spacing. The scheduler's `set_alpha_to_one` determines whether the final boundary uses unit signal power or the first training value. The update uses $D+s_{\mathrm{target}}\epsilon$, converted to the next call's coordinates. KDPM2 follows the Euler grid. For a positive next sigma $s'$ it predicts a latent at $\sqrt{s s'}$, evaluates the model there and uses that derivative for the whole interval starting from the original latent.

## Multistep updates

For $s'>0$, write $q=s'/s$, $h=\log(s/s')$ and $r=h_{\mathrm{previous}}/h$. The second-order predictor is

$$
P=D+\frac{D-D_{\mathrm{previous}}}{2r}.
$$

The first step uses $P=D$, including when an image edit starts partway down the grid. The deterministic update is $q x+(1-q)P$. For SDE with η = 1 it becomes

$$
q^2x+(1-q^2)P+s'\sqrt{1-q^2}\,z,
\qquad z\sim\mathcal N(0,I).
$$

UniPC first corrects the **preceding** prediction using the new denoised estimate $D'$. For that preceding interval, put $B=\exp(-h)-1$, $F=B/(-h)-1$, $b_1=F/B$ and $b_2=2(F/(-h)-1/2)/B$. Solving the order-two BH2 system gives $\rho_0=(b_1-b_2)/(1+r)$ and $\rho_1=b_1-\rho_0$. Add

$$
-B\left[\frac{\rho_0-1/2}{r}(D-D_{\mathrm{previous}})+\rho_1(D'-D)\right]
$$

to the predicted latent. The first correction uses only $-B(D'-D)/2$. Subtracting the predictor's half coefficient allows the solver to keep just the last two denoised estimates. At $s'=0$ the multistep samplers return the current $D$ directly, with no logarithm of zero or extra noise draw.

## Implementation checks

In Rust, call `Schedule::plan_for`, create a fresh `Schedule::solver` for each image and call `Solver::advance` with consecutive grid indices. The callback receives an unscaled latent, timestep and sigma. It applies `Schedule::scale_input` and returns the guided epsilon or velocity prediction. A failed midpoint leaves the original latent available for a retry.

The [reference tests](../src/sd/sched/reference.rs) check every interval of four-step trajectories against Diffusers 0.44.0, including intermediate KDPM2 timesteps. They cover epsilon and velocity prediction and use the same injected Gaussian increments for SDE. A separate CPU comparison covered 768 synthetic trajectories across the six new samplers with 1 to 50 steps, default and explicit spacing, and full or partial runs. Maximum absolute latent differences were below 0.000014 for DPM++, UniPC and DDIM, and below 0.000067 for KDPM2 in its unscaled coordinates. The training grid and update coefficients here use double precision and the latent uses float32. The reference used float32. These are sampler comparisons with a synthetic denoiser, independent of model or image quality.
