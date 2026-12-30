//! Reconstruct a layered scene from equirectangular RGB and **radial** distances.
//!
//! Faces point toward the original viewpoint at the origin. PLY uses Z up, with the
//! panorama centre on −X. GLB uses glTF's Y up, −Z forward and includes the camera at
//! that viewpoint. The layers are independent, so an inpainted background can extend
//! behind foreground objects without triangles stretching between them.

use anyhow::{Context, Result, ensure};
use std::cell::OnceCell;
use std::f32::consts::{PI, TAU};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

mod glb;

/// Wrap an oxinfer scene GLB in a standalone HTML viewer. The viewer uses
/// WebGL 2, reads only the layout produced by this module and needs no server.
pub fn write_viewer(mut glb: impl std::io::Read, mut html: impl Write) -> Result<()> {
    use std::io::Read;
    let (before, after) = include_str!("mesh/viewer.html").split_once("{{GLB}}").context("missing GLB slot")?;
    html.write_all(before.as_bytes())?;
    // Encode in multiples of three to keep the padding at the end without
    // holding another copy of a potentially large scene in memory.
    const BLOCK: usize = 48 * 1024;
    let mut bytes = Vec::with_capacity(BLOCK);
    loop {
        bytes.clear();
        let n = glb.by_ref().take(BLOCK as u64).read_to_end(&mut bytes)?;
        html.write_all(crate::b64::encode(&bytes).as_bytes())?;
        if n < BLOCK {
            break;
        }
    }
    html.write_all(after.as_bytes())?;
    Ok(html.flush()?)
}

/// One sheet of the scene. All buffers are top to bottom, left to right.
#[derive(Clone, Copy)]
pub struct Layer<'a> {
    /// Name of the corresponding GLB node.
    pub name: &'a str,
    /// Interleaved 8-bit sRGB. GLB embeds the entire panorama of each included layer.
    pub rgb: &'a [u8],
    /// Distance from the camera along the ray through each pixel centre. A single
    /// value gives a sphere, useful for sky. Non-positive or non-finite samples are holes.
    pub depth: &'a [f32],
    /// Optional one byte per pixel. Any nonzero value includes that pixel.
    pub mask: Option<&'a [u8]>,
}

#[derive(Clone, Debug)]
pub struct MeshOptions {
    /// Sample vertices at most this many pixels apart. Larger steps reduce geometry
    /// while retaining full-resolution GLB textures. Even skipped pixels veto bridges.
    pub stride: usize,
    /// Reject triangles whose depth range exceeds this fraction of their smallest
    /// depth. Use zero to disable this test. Mask and hole rejection stays enabled.
    pub max_depth_jump: f32,
    /// In a GLB, put a panorama behind gaps left by masks or depth cuts.
    /// Disable when exporting an isolated object or inspecting the cuts.
    pub backdrop: bool,
}

impl Default for MeshOptions {
    fn default() -> Self {
        Self {
            stride: 1,
            max_depth_jump: 0.1,
            backdrop: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshStats {
    /// Number of nonempty input layers, excluding the optional backdrop.
    pub layers: usize,
    pub backdrop: bool,
    pub vertices: usize,
    pub triangles: usize,
}

/// Write a binary, vertex-coloured `.ply` or a textured `.glb` with separate named
/// nodes. For a PLY per layer, call with one layer at a time. An empty layer is
/// skipped, and a scene with no valid triangles is an error.
pub fn write_scene(path: &Path, width: usize, height: usize, layers: &[Layer<'_>], options: &MeshOptions) -> Result<MeshStats> {
    write_nonempty(path, width, height, layers, options)?.context("world mesh has no triangles, check depth, masks, stride and depth jump")
}

/// Like [`write_scene`], but skip creating a file when no triangle survives.
/// This lets per-layer exports handle tiny isolated selections in the same
/// way as a combined scene.
pub fn write_nonempty(path: &Path, width: usize, height: usize, layers: &[Layer<'_>], options: &MeshOptions) -> Result<Option<MeshStats>> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or_default();
    let textured = ext.eq_ignore_ascii_case("glb");
    ensure!(
        textured || ext.eq_ignore_ascii_case("ply"),
        "world mesh output must end in .glb or .ply"
    );
    ensure!(options.stride > 0, "mesh stride must be positive");
    ensure!(
        options.max_depth_jump.is_finite() && options.max_depth_jump >= 0.0,
        "invalid mesh depth jump"
    );
    ensure!(width >= 3 && height >= 2, "world panorama requires at least 3 × 2 pixels");
    let pixels = width.checked_mul(height).context("world panorama dimensions overflow")?;
    // Also bounds the u32 vertex indices, including seam and pole copies.
    ensure!(pixels <= u32::MAX as usize / 4, "world panorama too large");
    for layer in layers {
        ensure!(layer.rgb.len() == 3 * pixels, "wrong RGB length for {}", layer.name);
        ensure!(
            layer.depth.len() == 1 || layer.depth.len() == pixels,
            "wrong depth length for {}",
            layer.name
        );
        ensure!(layer.mask.is_none_or(|m| m.len() == pixels), "wrong mask length for {}", layer.name);
    }

    let mut scene = Vec::new();
    for &layer in layers {
        let geometry = Geometry::build(width, height, layer, options, textured);
        if !geometry.faces.is_empty() {
            scene.push((layer, geometry));
        }
    }
    if scene.is_empty() {
        return Ok(None);
    }
    let layers = scene.len();
    // Every latitude ring contributes two triangles per longitude, including
    // the two pole caps. A closed surface (e.g. completed sky) already covers
    // all viewing directions. Otherwise keep cuts in the actual geometry and
    // reveal the last panorama behind them on a separate, removable sphere.
    let columns = width.div_ceil(options.stride.min(width / 3));
    let rings = 1 + (height - 1).div_ceil(options.stride);
    let radius;
    if textured && options.backdrop && scene.iter().all(|(_, g)| g.faces.len() < 2 * columns * rings) {
        let far = scene
            .iter()
            .flat_map(|(l, _)| l.depth)
            .copied()
            .filter(|x| x.is_finite())
            .fold(0., f32::max);
        radius = [(far * 2.).min(f32::MAX)];
        let backdrop = Layer {
            name: "backdrop",
            rgb: scene.last().unwrap().0.rgb,
            depth: &radius,
            mask: None,
        };
        let coarse = MeshOptions {
            stride: width.div_ceil(160),
            ..*options
        };
        let geometry = Geometry::build(width, height, backdrop, &coarse, true);
        scene.push((backdrop, geometry));
    }
    let stats = MeshStats {
        layers,
        backdrop: scene.len() > layers,
        vertices: scene.iter().map(|(_, g)| g.vertices.len()).sum(),
        triangles: scene.iter().map(|(_, g)| g.faces.len()).sum(),
    };
    if textured {
        glb::write(path, width, height, &scene)
    } else {
        write_ply(path, &scene, stats)
    }
    .with_context(|| format!("write world mesh {}", path.display()))?;
    Ok(Some(stats))
}

impl Layer<'_> {
    fn radius(&self, index: usize) -> f32 {
        let d = if self.depth.len() == 1 { self.depth[0] } else { self.depth[index] };
        if d.is_finite() && d > 0.0 && self.mask.is_none_or(|m| m[index] != 0) {
            d
        } else {
            0.0
        }
    }

    fn color(&self, index: usize) -> [u8; 3] {
        self.rgb[3 * index..3 * index + 3].try_into().unwrap()
    }
}

#[derive(Clone, Copy)]
struct Vertex {
    xyz: [f32; 3],
    uv: [f32; 2],
    rgb: [u8; 3],
}

// Only keep two rings live. Assign indices on the first *accepted* face to avoid
// unused vertices, especially for sparse masks cut from a 4K panorama.
struct Point {
    vertex: Vertex,
    radius: f32,
    index: OnceCell<u32>,
}

impl Point {
    fn new(vertex: Vertex, radius: f32) -> Self {
        Self {
            vertex,
            radius,
            index: OnceCell::new(),
        }
    }
}

#[derive(Default)]
struct Geometry {
    vertices: Vec<Vertex>,
    faces: Vec<[u32; 3]>,
}

/// The range of depths covered by a triangle, including pixels between its vertices.
#[derive(Clone, Copy)]
struct Span(f32, f32);

impl Span {
    fn include(&mut self, radius: f32) {
        self.0 = self.0.min(radius);
        self.1 = self.1.max(radius);
    }

    fn ok(self, jump: f32) -> bool {
        self.0 > 0.0 && (jump == 0.0 || self.1 - self.0 <= jump * self.0)
    }
}

impl Geometry {
    fn triangle(&mut self, points: [&Point; 3]) {
        let face = points.map(|p| {
            *p.index.get_or_init(|| {
                let index = self.vertices.len() as u32;
                self.vertices.push(p.vertex);
                index
            })
        });
        self.faces.push(face);
    }

    fn build(w: usize, h: usize, layer: Layer<'_>, options: &MeshOptions, textured: bool) -> Self {
        let mut mesh = Self::default();
        // Leave at least three longitudes and never span half a turn in one edge.
        let columns: Vec<_> = (0..w)
            .step_by(options.stride.min(w / 3))
            .map(|x| {
                let u = (x as f32 + 0.5) / w as f32;
                let (sin, cos) = ((u - 0.5) * TAU).sin_cos();
                (x, u, sin, cos)
            })
            .collect();
        let ring = |y: usize| {
            let v = (y as f32 + 0.5) / h as f32;
            let (sin, cos) = (v * PI).sin_cos();
            let mut row = Vec::with_capacity(columns.len() + 1);
            for &(x, u, east, forward) in &columns {
                let i = y * w + x;
                let r = layer.radius(i);
                let xyz = [r * sin * east, r * cos, -r * sin * forward];
                row.push(Point::new(
                    Vertex {
                        xyz,
                        uv: [u, v],
                        rgb: layer.color(i),
                    },
                    r,
                ));
            }
            if textured {
                // Repeat S in the sampler. Reuse the exact position of the first
                // point with U + 1 so the last cell never samples across the image.
                let mut copy = row[0].vertex;
                copy.uv[0] += 1.0;
                row.push(Point::new(copy, row[0].radius));
            }
            row
        };
        let mut y0 = 0usize;
        let mut top = ring(0);
        mesh.cap(&top, &columns, layer, 0..w, true, options.max_depth_jump);
        while y0 < h - 1 {
            let y1 = y0.saturating_add(options.stride).min(h - 1);
            let bottom = ring(y1);
            for (i, &(x0, ..)) in columns.iter().enumerate() {
                let j = (i + 1) % top.len();
                let x1 = columns.get(i + 1).map_or(w, |c| c.0);
                let points = [&top[i], &bottom[i], &bottom[j], &top[j]];
                mesh.cell(points, layer, w, x0..x1, y0..y1, options.max_depth_jump);
            }
            top = bottom;
            y0 = y1;
        }
        mesh.cap(&top, &columns, layer, (h - 1) * w..h * w, false, options.max_depth_jump);
        mesh
    }

    fn cell(&mut self, points: [&Point; 4], layer: Layer<'_>, w: usize, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>, jump: f32) {
        // Corners are TL, BL, BR, TR. Choose the diagonal preserving more
        // triangles, breaking ties in favour of the smaller radial difference.
        const FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]];
        let r = points.map(|p| p.radius);
        let mut spans = FACES.map(|[a, b, c]| {
            let mut span = Span(r[a], r[a]);
            span.include(r[b]);
            span.include(r[c]);
            span
        });
        let (dx, dy) = (xs.len(), ys.len());
        if (dx > 1 || dy > 1) && (layer.mask.is_some() || layer.depth.len() > 1) {
            // Check every skipped sample against the half-planes of both possible
            // diagonals. In particular a thin hole must survive a coarse stride.
            for y in 0..=dy {
                for x in 0..=dx {
                    if (x == 0 || x == dx) && (y == 0 || y == dy) {
                        continue;
                    }
                    let depth = layer.radius((ys.start + y) * w + (xs.start + x) % w);
                    let (a, b) = (x * dy, y * dx);
                    for (span, inside) in spans.iter_mut().zip([a <= b, a >= b, a + b <= dx * dy, a + b >= dx * dy]) {
                        if inside {
                            span.include(depth);
                        }
                    }
                }
            }
        }
        let keep = spans.map(|s| s.ok(jump));
        let score = |i: usize| u8::from(keep[i]) + u8::from(keep[i + 1]);
        let first = score(0) > score(2) || (score(0) == score(2) && (r[0] - r[2]).abs() <= (r[1] - r[3]).abs());
        for i in if first { 0..2 } else { 2..4 } {
            if keep[i] {
                self.triangle(FACES[i].map(|j| points[j]));
            }
        }
    }

    fn cap(
        &mut self,
        ring: &[Point],
        columns: &[(usize, f32, f32, f32)],
        layer: Layer<'_>,
        row: std::ops::Range<usize>,
        north: bool,
        jump: f32,
    ) {
        let mut depths = Vec::new();
        let mut color = [0u64; 3];
        for i in row.clone() {
            let d = layer.radius(i);
            if d > 0.0 {
                depths.push(d);
                for (sum, c) in color.iter_mut().zip(layer.color(i)) {
                    *sum += u64::from(c);
                }
            }
        }
        if depths.is_empty() {
            return;
        }
        let n = depths.len();
        let radius = *depths.select_nth_unstable_by(n / 2, f32::total_cmp).1;
        let xyz = [0.0, if north { radius } else { -radius }, 0.0];
        let rgb = color.map(|sum| (sum / n as u64) as u8);
        let pole = Point::new(
            Vertex {
                xyz,
                uv: [0.0, if north { 0.0 } else { 1.0 }],
                rgb,
            },
            radius,
        );
        for (i, &(x0, ..)) in columns.iter().enumerate() {
            let a = &ring[i];
            let b = &ring[(i + 1) % ring.len()];
            let x1 = columns.get(i + 1).map_or(row.len(), |c| c.0);
            let mut span = Span(radius, radius);
            span.include(a.radius);
            span.include(b.radius);
            for x in x0 + 1..x1 {
                span.include(layer.radius(row.start + x));
            }
            if !span.ok(jump) {
                continue;
            }

            // A single physical pole, separate UVs per wedge for texturing.
            let local;
            let tip = if ring.len() > columns.len() {
                let mut v = pole.vertex;
                v.uv[0] = (a.vertex.uv[0] + b.vertex.uv[0]) * 0.5;
                local = Point::new(v, radius);
                &local
            } else {
                &pole
            };
            self.triangle(if north { [tip, a, b] } else { [tip, b, a] });
        }
    }
}

fn write_ply(path: &Path, scene: &[(Layer<'_>, Geometry)], stats: MeshStats) -> Result<()> {
    ensure!(
        stats.vertices <= i32::MAX as usize,
        "too many vertices for PLY indices, increase mesh stride"
    );
    let mut out = BufWriter::new(File::create(path)?);
    writeln!(out, "ply\nformat binary_little_endian 1.0\nelement vertex {}", stats.vertices)?;
    writeln!(out, "property float x\nproperty float y\nproperty float z")?;
    writeln!(out, "property uchar red\nproperty uchar green\nproperty uchar blue")?;
    writeln!(
        out,
        "element face {}\nproperty list uchar int vertex_indices\nend_header",
        stats.triangles
    )?;
    for (_, geometry) in scene {
        for v in &geometry.vertices {
            let [x, y, z] = v.xyz;
            for f in [z, x, y] {
                out.write_all(&f.to_le_bytes())?;
            }
            out.write_all(&v.rgb)?;
        }
    }
    let mut offset = 0;
    for (_, geometry) in scene {
        for f in &geometry.faces {
            out.write_all(&[3])?;
            for index in f {
                out.write_all(&(index + offset).to_le_bytes())?;
            }
        }
        offset += geometry.vertices.len() as u32;
    }
    Ok(out.flush()?)
}

#[cfg(test)]
mod tests;
