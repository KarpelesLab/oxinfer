//! Local HunyuanWorld-1.0 generation, reconstruction and export.

use crate::{Args, flux_cli};
use anyhow::{Context, Result, bail, ensure};
use oxinfer::depth_pro::{self, DepthOptions, DepthPro};
use oxinfer::flux::Inputs;
use oxinfer::hunyuan_world::{self as world, Mode, depth, mesh, moge, scene, segment, sr};
use oxinfer::video::RgbImage;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "HunyuanWorld-1.0 (oxinfer world, or --model tencent/HunyuanWorld-1)
  oxinfer world -p 'A quiet cove at sunset' -o panorama.png
  oxinfer world --init-image photo.jpg -p 'A mountain valley' -o world.glb
  oxinfer world --panorama panorama.png --foreground boat --sky -o layers.glb
  -o FILE                  .glb (default world.glb), .ply, or .png (panorama only)
  --viewer FILE            also embed the GLB in an offline HTML viewer
  --panorama FILE          reconstruct an existing 2:1 panorama, skipping PanoDiT
  --world-mode MODE        text (default), image (with --init-image), scene or sky
                           (inpaint --init-image with --mask, white = repaint)
  --save-panorama FILE     save the generated RGB panorama as PNG before reconstruction
  --size WxH               generation, 2:1 with height divisible by 16 (1920x960)
  --steps N                flow steps per panorama (50)
  --true-cfg F             classifier-free guidance in addition to --guidance
  --base SPEC              FLUX.1 dev for text, Fill dev otherwise (folder or repo)
  --transformer SPEC       replace the base transformer, e.g. a matching GGUF
  --world-sr SPEC          2x panorama upscaling (auto or RealESRGAN_x2plus.pth)
  --depth-model SPEC       Ruicheng/moge-vitl (default), apple/DepthPro2-S, or path
  --depth-map FILE         use supplied radial distances, raw little-endian float32
  --save-depth FILE        write the initial radial distances in the same format
  --foreground LABEL       one foreground layer per label, repeat nearest first
  --fg-mask FILE           foreground mask (white = selected), repeat nearest first
  --sky | --sky-mask FILE  make a sky layer by label or explicit white-sky mask
  --segment-model SPEC     text masks (CIDAS/clipseg-rd64-refined or a folder)
  --mask-threshold P       text mask probability threshold (0.5)
  --inpaint-layers         fill occluded background and sky using PanoInpaint
  --fill-base SPEC         separate FLUX.1 Fill dev base for layer inpainting
  --fill-transformer SPEC  separate Fill transformer for layer inpainting
  --mesh-stride N          mesh sampling interval in pixels (1)
  --max-depth-jump F       relative depth jump to cut faces at (0.1, 0 disables)
  --no-backdrop            leave GLB gaps open at mask boundaries and depth cuts
  --layers-dir DIR         also write a PLY, panorama and mask for each layer
See docs/hunyuan-world.md for checkpoints, licenses and examples.";

#[derive(Debug)]
enum Selection {
    Label(String),
    Mask(PathBuf),
}

#[derive(Default, Debug)]
pub struct Flags {
    pub command: bool,
    pub seed_set: bool,
    mode: Option<Mode>,
    pano: Option<PathBuf>,
    save_pano: Option<PathBuf>,
    cfg: Option<f32>,
    super_resolution: Option<String>,
    depth_model: Option<String>,
    depth_map: Option<PathBuf>,
    save_depth: Option<PathBuf>,
    foreground: Vec<Selection>,
    sky: Option<Selection>,
    segment_model: Option<String>,
    threshold: Option<f32>,
    inpaint: bool,
    fill_base: Option<String>,
    fill_transformer: Option<String>,
    mesh: mesh::MeshOptions,
    layers: Option<PathBuf>,
    viewer: Option<PathBuf>,
}

impl Flags {
    pub fn parse(&mut self, key: &str, val: &mut dyn FnMut() -> Result<String>) -> Result<bool> {
        match key {
            "--world-mode" => {
                self.mode = Some(match val()?.as_str() {
                    "text" => Mode::Text,
                    "image" => Mode::Image,
                    "scene" => Mode::Scene,
                    "sky" => Mode::Sky,
                    _ => bail!("--world-mode expects text, image, scene or sky"),
                })
            }
            "--panorama" => self.pano = Some(val()?.into()),
            "--save-panorama" => self.save_pano = Some(val()?.into()),
            "--true-cfg" => self.cfg = Some(val()?.parse()?),
            "--world-sr" => self.super_resolution = Some(val()?),
            "--depth-model" => self.depth_model = Some(val()?),
            "--depth-map" => self.depth_map = Some(val()?.into()),
            "--save-depth" => self.save_depth = Some(val()?.into()),
            "--foreground" => self.foreground.push(Selection::Label(val()?)),
            "--fg-mask" => self.foreground.push(Selection::Mask(val()?.into())),
            "--sky" | "--sky-mask" => {
                ensure!(self.sky.is_none(), "specify --sky or --sky-mask once");
                self.sky = Some(if key == "--sky" {
                    Selection::Label("sky".into())
                } else {
                    Selection::Mask(val()?.into())
                });
            }
            "--segment-model" => self.segment_model = Some(val()?),
            "--mask-threshold" => self.threshold = Some(val()?.parse()?),
            "--inpaint-layers" => self.inpaint = true,
            "--fill-base" => self.fill_base = Some(val()?),
            "--fill-transformer" => self.fill_transformer = Some(val()?),
            "--mesh-stride" => self.mesh.stride = val()?.parse()?,
            "--max-depth-jump" => self.mesh.max_depth_jump = val()?.parse()?,
            "--no-backdrop" => self.mesh.backdrop = false,
            "--layers-dir" => self.layers = Some(val()?.into()),
            "--viewer" => self.viewer = Some(val()?.into()),
            _ => return Ok(false),
        }
        Ok(true)
    }

    // Reserve the inputs before saving the panorama or depth. The set of
    // nonempty layers (and thus their file names) is only known later.
    fn output_guard(&self, images: &[&PathBuf], mask: Option<&Path>) -> impl FnMut(&Path) -> Result<()> + use<> {
        let key = |p: &Path| {
            p.canonicalize().unwrap_or_else(|_| {
                let parent = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
                parent
                    .canonicalize()
                    .unwrap_or_else(|_| parent.into())
                    .join(p.file_name().unwrap_or_default())
            })
        };
        let mut used: std::collections::HashSet<_> = images
            .iter()
            .map(|p| p.as_path())
            .chain(mask)
            .chain(self.pano.as_deref())
            .chain(self.depth_map.as_deref())
            .chain(self.foreground.iter().chain(&self.sky).filter_map(|s| match s {
                Selection::Mask(p) => Some(p.as_path()),
                _ => None,
            }))
            .map(key)
            .collect();
        move |p| {
            ensure!(
                used.insert(key(p)),
                "{} is used more than once, choose distinct input and output paths",
                p.display()
            );
            Ok(())
        }
    }

    fn configure_fill(&self, from_text: bool, load: &mut oxinfer::flux::LoadOptions) {
        // The text transformer has only 64 channels. A separately selected
        // Fill transformer can still share its companion encoders and VAE.
        if from_text || self.fill_base.is_some() {
            load.transformer = None;
            if self.fill_transformer.is_none() || self.fill_base.is_some() {
                load.base = self.fill_base.clone();
            }
        }
        if let Some(tr) = &self.fill_transformer {
            load.transformer = Some(tr.clone());
        }
    }

    fn validate(&self, images: usize, mask: bool, png: bool) -> Result<Option<Mode>> {
        let has_layers = !self.foreground.is_empty() || self.sky.is_some();
        ensure!(
            !png || !(has_layers
                || self.depth_model.is_some()
                || self.depth_map.is_some()
                || self.save_depth.is_some()
                || self.layers.is_some()),
            "depth and layers need .glb or .ply output"
        );
        ensure!(!self.inpaint || has_layers, "--inpaint-layers needs a foreground or sky selection");
        ensure!(
            self.depth_model.is_none() || self.depth_map.is_none(),
            "choose --depth-model or --depth-map"
        );
        ensure!(
            self.mesh.stride > 0 && self.mesh.max_depth_jump.is_finite() && self.mesh.max_depth_jump >= 0.,
            "invalid mesh stride or depth jump"
        );
        ensure!(
            self.threshold.is_none_or(|t| t > 0. && t < 1.),
            "mask threshold must be between 0 and 1"
        );
        ensure!(images <= 1, "HunyuanWorld accepts a single input image");
        if self.pano.is_some() {
            ensure!(
                images == 0 && !mask && self.mode.is_none(),
                "--panorama already supplies a complete panorama, omit --init-image, --mask and --world-mode"
            );
            return Ok(None);
        }
        let mode = self.mode.unwrap_or(if images == 0 {
            Mode::Text
        } else if mask {
            Mode::Scene
        } else {
            Mode::Image
        });
        match mode {
            Mode::Text => ensure!(images == 0 && !mask, "PanoDiT-Text accepts a prompt only"),
            Mode::Image => ensure!(images == 1, "PanoDiT-Image needs --init-image"),
            Mode::Scene | Mode::Sky => ensure!(images == 1 && mask, "PanoInpaint needs --init-image and --mask"),
        }
        Ok(Some(mode))
    }
}

pub fn download(args: &Args) -> Result<()> {
    for mode in [Mode::Text, Mode::Image, Mode::Scene, Mode::Sky] {
        if args.world.mode.is_none_or(|m| m == mode) {
            let p = world::resolve_adapter(&args.model, mode, args.cache_dir.as_deref())?;
            eprintln!("[{mode:?} adapter at {}]", p.display());
        }
    }
    eprintln!("[FLUX bases and scene models are separate downloads]");
    Ok(())
}

fn write_png(path: &Path, image: &RgbImage) -> Result<()> {
    std::fs::write(path, oxinfer::png::encode_rgb(image.width, image.height, &image.data))
        .with_context(|| format!("write {}", path.display()))
}

fn render(args: &Args, mode: Mode, prompt: &str, image: Option<&RgbImage>, mask: Option<&RgbImage>, layer: bool) -> Result<RgbImage> {
    let f = &args.world;
    let mut opts = mode.options();
    let size = if layer {
        image.map(|i| (i.width, i.height))
    } else {
        args.size.or_else(|| image.filter(|_| mask.is_some()).map(|i| (i.width, i.height)))
    };
    if let Some((w, h)) = size {
        ensure!(
            (16..=4096).contains(&h) && h.is_multiple_of(16) && h * 2 == w,
            "HunyuanWorld needs a 2:1 size with height divisible by 16 up to 4096"
        );
        opts.width = Some(w);
        opts.height = Some(h);
    }
    if f.seed_set {
        opts.seed = args.seed;
    }
    opts.steps = args.steps.or(opts.steps);
    if !layer {
        opts.guidance = args.guidance.or(opts.guidance);
        if !args.negative.is_empty() {
            opts.negative_prompt = Some(args.negative.clone());
        }
        if let Some(cfg) = f.cfg {
            opts.true_cfg_scale = cfg;
        }
    }
    let mut load = flux_cli::load_options(args, mode != Mode::Text)?;
    if layer {
        f.configure_fill(f.pano.is_none() && args.init_images.is_empty() && args.images.is_empty(), &mut load);
    }
    eprintln!("[loading HunyuanWorld {mode:?}, {}]", mode.adapter());
    let pipe = world::load(&args.model, mode, load)?;
    let mut inputs = Inputs::default();
    inputs.init = image;
    inputs.mask = mask;
    let start = Instant::now();
    let (out, tm) = pipe.panorama(mode, prompt, &inputs, &opts, &mut |i, n| {
        eprint!("\r[{mode:?} {i}/{n}, {:.2}s]", start.elapsed().as_secs_f64());
        true
    })?;
    eprintln!(
        "\n[{}x{}, load {:.2}s, text {:.2}s, encode {:.2}s, denoise {:.2}s ({} passes of {} tokens), decode {:.2}s]",
        out.width, out.height, pipe.load_secs, tm.text, tm.encode, tm.denoise, tm.transformer_calls, tm.tokens, tm.decode
    );
    Ok(out.into_rgb())
}

fn generate(args: &Args, mode: Mode, input: Option<&Path>) -> Result<RgbImage> {
    let image = input.map(flux_cli::load_image).transpose()?;
    let mask = args.mask.as_deref().map(flux_cli::load_image).transpose()?;
    if let (Some(img), Some(m)) = (&image, &mask) {
        ensure!(
            img.width == m.width && img.height == m.height && img.width == 2 * img.height,
            "expected a 2:1 panorama and a matching mask"
        );
    }
    let mut prompt = args.prompt.clone().unwrap_or_default();
    if mode == Mode::Text && args.prompt.is_none() {
        std::io::stdin().read_to_string(&mut prompt)?;
    }
    ensure!(
        mode != Mode::Text || !prompt.trim().is_empty(),
        "PanoDiT-Text needs a prompt (-p TEXT)"
    );
    render(args, mode, prompt.trim(), image.as_ref(), mask.as_ref(), false)
}

fn selections(args: &Args, pano: &RgbImage) -> Result<scene::Masks> {
    let f = &args.world;
    let all = || f.foreground.iter().chain(f.sky.iter());
    let labels: Vec<_> = all()
        .filter_map(|s| match s {
            Selection::Label(l) => Some(l.as_str()),
            _ => None,
        })
        .collect();
    let automatic = if labels.is_empty() {
        vec![]
    } else {
        let spec = f.segment_model.as_deref().unwrap_or(segment::REPO);
        eprintln!("[segmenting {} with {spec}]", labels.join(", "));
        let dir = oxinfer::engine::resolve_model(spec, args.cache_dir.as_deref())?;
        segment::ClipSeg::load(&dir)?.masks(pano, &labels, f.threshold.unwrap_or(0.5))?
    };
    let mut automatic = automatic.into_iter();
    let mut masks = Vec::new();
    for s in all() {
        let mask = match s {
            Selection::Label(_) => automatic.next().context("missing label mask")?,
            Selection::Mask(p) => {
                let m = flux_cli::load_image(p)?;
                ensure!(
                    m.width == pano.width && m.height == pano.height,
                    "{} must match the {}x{} panorama",
                    p.display(),
                    pano.width,
                    pano.height
                );
                m.data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[r, g, b]| {
                        if 299 * r as u32 + 587 * g as u32 + 114 * b as u32 >= 128000 {
                            255
                        } else {
                            0
                        }
                    })
                    .collect()
            }
        };
        let n = mask.iter().filter(|&&m| m != 0).count();
        eprintln!("[{s:?} selected {n} pixels]");
        masks.push(mask);
    }
    let sky = if f.sky.is_some() { masks.pop() } else { None };
    Ok(scene::Masks { foreground: masks, sky })
}

enum Depth {
    Given(Vec<f32>),
    MoGe(Box<moge::MoGe>),
    Pro(Box<DepthPro>),
}

impl Depth {
    fn load(args: &Args, n: usize) -> Result<Self> {
        let f = &args.world;
        if let Some(path) = &f.depth_map {
            let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            ensure!(
                n.checked_mul(4) == Some(bytes.len()),
                "{} expected {n} little-endian f32 distances, got {} bytes",
                path.display(),
                bytes.len()
            );
            let d: Vec<_> = bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            ensure!(
                d.iter().all(|&x| x > 0. && x.is_finite()),
                "{} expected finite positive radial distances",
                path.display()
            );
            return Ok(Self::Given(d));
        }
        let spec = f.depth_model.as_deref().unwrap_or("Ruicheng/moge-vitl");
        let path = Path::new(spec);
        eprintln!("[loading depth model {spec}]");
        if depth_pro::is_repo_id(spec) || depth_pro::is_depth_pro(path) || path.extension().is_some_and(|s| s == "safetensors") {
            let mut opts = DepthOptions::default();
            opts.focal = None;
            opts.device = args.device;
            opts.cache_dir = args.cache_dir.clone();
            return Ok(Self::Pro(Box::new(DepthPro::load(spec, &opts)?)));
        }
        let file = if path.is_dir() {
            path.join("model.pt")
        } else if path.is_file() {
            path.into()
        } else {
            oxinfer::engine::resolve_file(&format!("{spec}/model.pt"), args.cache_dir.as_deref())?
        };
        Ok(Self::MoGe(Box::new(moge::MoGe::load(&file)?)))
    }

    fn estimate(&self, pano: &RgbImage, cache: &mut depth::ViewCache) -> Result<Vec<f32>> {
        if let Self::Given(d) = self {
            return Ok(d.clone());
        }
        let start = Instant::now();
        let mut i = 0;
        let map = cache.estimate(pano, 512, |view| {
            i += 1;
            eprint!("\r[depth view {i}/12, {:.1}s]", start.elapsed().as_secs_f64());
            match self {
                Self::MoGe(net) => net.infer(view),
                Self::Pro(net) => net
                    .infer_rgb(&view.data, view.width, view.height, Some(view.width as f32 * 0.5))?
                    .depth()
                    .context("missing metric depth"),
                Self::Given(_) => unreachable!(),
            }
        })?;
        eprintln!(
            "\n[panorama depth {:.2}s, {i} new views, {} pixels at far plane]",
            start.elapsed().as_secs_f64(),
            map.valid.iter().filter(|&&v| v == 0).count()
        );
        Ok(map.distance)
    }
}

fn layer_paths(dir: &Path, scene: &scene::Scene) -> Vec<[PathBuf; 3]> {
    scene
        .surfaces
        .iter()
        .enumerate()
        .map(|(i, s)| {
            [
                dir.join(format!("{}.png", s.name)),
                dir.join(format!("{}-mask.png", s.name)),
                dir.join(format!("mesh_layer{i}.ply")),
            ]
        })
        .collect()
}

fn write_layers(paths: &[[PathBuf; 3]], scene: &scene::Scene, opts: &mesh::MeshOptions) -> Result<()> {
    for ([rgb, mask_path, ply], s) in paths.iter().zip(&scene.surfaces) {
        let (w, h) = (s.image.width, s.image.height);
        write_png(rgb, &s.image)?;
        let mask = RgbImage {
            width: w,
            height: h,
            data: s.mask.iter().flat_map(|&m| [m; 3]).collect(),
        };
        write_png(mask_path, &mask)?;
        if mesh::write_nonempty(ply, w, h, &[s.layer()], opts)
            .with_context(|| format!("export layer {}", s.name))?
            .is_none()
        {
            eprintln!("[{} has no triangles, skipped PLY]", s.name);
        }
    }
    Ok(())
}

pub fn run(args: &Args) -> Result<()> {
    let f = &args.world;
    let out = args.output.as_deref().unwrap_or(Path::new("world.glb"));
    let ext = out.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    ensure!(matches!(ext.as_str(), "png" | "ply" | "glb"), "expected .png, .ply or .glb output");
    ensure!(f.viewer.is_none() || ext == "glb", "--viewer requires a .glb output");
    let images: Vec<_> = args.init_images.iter().chain(&args.images).collect();
    let mode = f.validate(images.len(), args.mask.is_some(), ext == "png")?;
    ensure!(
        args.steps != Some(0) && args.strength.is_none_or(|x| x == 1.),
        "HunyuanWorld needs at least one step and full strength"
    );
    ensure!(
        args.guidance.is_none_or(f32::is_finite) && f.cfg.is_none_or(f32::is_finite),
        "guidance must be finite"
    );
    ensure!(
        f.pano.is_none() || args.size.is_none(),
        "--panorama keeps its original size, omit --size"
    );
    let mut reserve = f.output_guard(&images, args.mask.as_deref());
    reserve(out)?;
    for path in f.save_pano.iter().chain(&f.save_depth).chain(&f.viewer) {
        reserve(path)?;
    }
    if args.profile {
        oxinfer::gpu::set_profiling(true);
    }
    let pano = match mode {
        None => flux_cli::load_image(f.pano.as_ref().context("missing --panorama")?)?,
        Some(mode) => generate(args, mode, images.first().map(|p| p.as_path()))?,
    };
    ensure!(
        pano.height >= 2 && pano.width == 2 * pano.height,
        "expected a 2:1 panorama, got {}x{}",
        pano.width,
        pano.height
    );
    let pano = if let Some(spec) = &f.super_resolution {
        let file = sr::resolve(spec, args.cache_dir.as_deref())?;
        oxinfer::gpu::ensure(args.device)?;
        eprintln!("[upscaling {}x{} panorama with {}]", pano.width, pano.height, file.display());
        sr::Upsampler::load(&file)?.upscale(&pano)?
    } else {
        pano
    };
    if let Some(path) = &f.save_pano {
        write_png(path, &pano)?;
        eprintln!("[wrote {}]", path.display());
    }
    if ext == "png" {
        write_png(out, &pano)?;
        eprintln!("[wrote {}]", out.display());
    } else {
        if f.inpaint {
            ensure!(
                pano.height.is_multiple_of(16) && pano.height <= 4096,
                "inpainting requires panorama height divisible by 16 up to 4096"
            );
        }
        if f.depth_map.is_none() || f.foreground.iter().chain(f.sky.iter()).any(|s| matches!(s, Selection::Label(_))) {
            oxinfer::gpu::ensure(args.device)?;
        }
        let masks = selections(args, &pano)?;
        let range = Depth::load(args, pano.width * pano.height)?;
        let mut cache = depth::ViewCache::default();
        let mut save_depth = f.save_depth.as_deref();
        let scene = scene::reconstruct(
            pano,
            masks,
            f.inpaint,
            |image| {
                let d = range.estimate(image, &mut cache)?;
                if let Some(path) = save_depth.take() {
                    std::fs::write(path, d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                        .with_context(|| format!("write {}", path.display()))?;
                }
                Ok(d)
            },
            |mode, image, mask| render(args, mode, "", Some(image), Some(mask), true),
        )?;
        let layers = f.layers.as_ref().map(|dir| layer_paths(dir, &scene));
        if let Some(paths) = &layers {
            for path in paths.iter().flatten() {
                reserve(path)?;
            }
        }
        let stats = scene.write(out, &f.mesh)?;
        eprintln!(
            "[wrote {} with {} layers{}, {} vertices and {} triangles]",
            out.display(),
            stats.layers,
            if stats.backdrop { " plus backdrop" } else { "" },
            stats.vertices,
            stats.triangles
        );
        if let Some(path) = &f.viewer {
            let glb = std::fs::File::open(out)?;
            let html = std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
            mesh::write_viewer(glb, html).with_context(|| format!("write {}", path.display()))?;
            eprintln!("[wrote {}]", path.display());
        }
        if let (Some(dir), Some(paths)) = (&f.layers, layers) {
            std::fs::create_dir_all(dir)?;
            write_layers(&paths, &scene, &f.mesh)?;
        }
    }
    if args.profile {
        eprint!("{}", oxinfer::sd::ops::timing::report());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_fill_and_output_files() {
        let mut f = Flags::default();
        let mut load = oxinfer::flux::LoadOptions::default();
        load.base = Some("dev".into());
        load.transformer = Some("dev.gguf".into());
        f.configure_fill(true, &mut load);
        assert!(load.base.is_none() && load.transformer.is_none());
        f.fill_transformer = Some("fill.gguf".into());
        load.base = Some("companions".into());
        f.configure_fill(true, &mut load);
        assert_eq!(load.transformer.as_deref(), Some("fill.gguf"));
        assert_eq!(load.base.as_deref(), Some("companions"));
        let mut reserve = f.output_guard(&[], None);
        reserve(Path::new("same")).unwrap();
        assert!(reserve(Path::new("./same")).is_err());
        f.foreground.push(Selection::Mask("same".into()));
        assert!(f.output_guard(&[], None)(Path::new("same")).is_err());
    }

    #[test]
    fn world_mode_follows_inputs() {
        let mut f = Flags::default();
        assert_eq!(f.validate(0, false, true).unwrap(), Some(Mode::Text));
        assert_eq!(f.validate(1, false, true).unwrap(), Some(Mode::Image));
        assert_eq!(f.validate(1, true, true).unwrap(), Some(Mode::Scene));
        assert!(f.validate(0, true, true).is_err());
        f.pano = Some("pano.png".into());
        assert_eq!(f.validate(0, false, false).unwrap(), None);
        assert!(f.validate(1, false, false).is_err());
        f.inpaint = true;
        assert!(f.validate(0, false, false).is_err());
        f.sky = Some(Selection::Label("sky".into()));
        assert!(f.validate(0, false, true).is_err());
    }
}
