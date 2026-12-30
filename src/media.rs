//! Media decoding through oxideav (pure-Rust codecs): images to RGB8, audio to 16 kHz mono f32.
//!
//! Conversions of already-decoded frames (no file or codec code) are in [`crate::av`].

use crate::av;
use anyhow::{Context, Result, anyhow, bail};
use oxideav_core::{Frame, MediaType, RuntimeContext};
use std::path::Path;

pub use crate::audio::resample;
pub use crate::video::RgbImage;

pub struct Media {
    ctx: RuntimeContext,
}

impl Default for Media {
    fn default() -> Self {
        Self::new()
    }
}

/// Registers the codecs and containers `media` depends on, in the order `oxideav_meta::register_all`
/// calls them (alphabetical). oxinfer depends on these crates directly rather than on oxideav-meta,
/// so that crates registered by oxideav-meta can depend on oxinfer without a dependency cycle.
pub fn register(ctx: &mut RuntimeContext) {
    oxideav_aac::register(ctx);
    oxideav_av1::register(ctx);
    oxideav_avi::register(ctx);
    oxideav_basic::register(ctx);
    oxideav_bmp::register(ctx);
    oxideav_flac::register(ctx);
    oxideav_gif::register(ctx);
    oxideav_h264::register(ctx);
    oxideav_h265::register(ctx);
    oxideav_mjpeg::register(ctx);
    oxideav_mkv::register(ctx);
    oxideav_mov::registry::register(ctx);
    oxideav_mp3::register(ctx);
    oxideav_mp4::register(ctx);
    oxideav_mpeg4video::register(ctx);
    oxideav_ogg::register(ctx);
    oxideav_opus::register(ctx);
    oxideav_png::register(ctx);
    oxideav_vorbis::register(ctx);
    oxideav_vp8::register(ctx);
    oxideav_vp9::register(ctx);
    oxideav_webp::register(ctx);
}

/// The most pixels an image may have: Pillow's limit (`Image.MAX_IMAGE_PIXELS` twice, past
/// which it raises `DecompressionBombError`), which the vision models' reference preprocessing
/// runs under.
pub const MAX_IMAGE_PIXELS: u64 = 178_956_970;

/// The size an image's header gives (PNG, JPEG, GIF, BMP, WebP) and, for a PNG or a Huffman-coded
/// JPEG, the fewest bytes of data that can hold it: a PNG's filtered scanlines deflated at the
/// most (deflate expands at most 1032 times; 1100 here), a JPEG's luma blocks at a bit each (each
/// codes at least its DC difference); None when `b` does not start as one of them or is cut
/// short.
fn header_size(b: &[u8]) -> Option<(u64, u64, Option<u64>)> {
    let be32 = |o: usize| Some(u32::from_be_bytes(b.get(o..o + 4)?.try_into().ok()?) as u64);
    let le16 = |o: usize| Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?) as u64);
    let le24 = |o: usize| Some(le16(o)? | (*b.get(o + 2)? as u64) << 16);
    let le32 = |o: usize| Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?));
    if b.starts_with(b"\x89PNG\r\n\x1a\n") && b.get(12..16) == Some(b"IHDR") {
        let (w, h) = (be32(16)?, be32(20)?);
        let (depth, color) = (*b.get(24)? as u64, *b.get(25)?);
        let channels = match color {
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 1,
        };
        // (Each row: a filter byte and its samples, whole bytes.)
        let row = (w * channels * depth).div_ceil(8) + 1;
        return Some((w, h, Some(h.saturating_mul(row) / 1100)));
    }
    if b.starts_with(b"GIF8") {
        return Some((le16(6)?, le16(8)?, None));
    }
    if b.starts_with(b"BM") {
        let (w, h) = (le32(18)? as i32, le32(22)? as i32);
        return Some((w.unsigned_abs() as u64, h.unsigned_abs() as u64, None));
    }
    if b.starts_with(b"RIFF") && b.get(8..12) == Some(b"WEBP") {
        return match b.get(12..16)? {
            b"VP8X" => Some((le24(24)? + 1, le24(27)? + 1, None)),
            b"VP8L" => {
                let bits = le32(21)? as u64;
                Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1, None))
            }
            b"VP8 " => Some((le16(26)? & 0x3fff, le16(28)? & 0x3fff, None)),
            _ => None,
        };
    }
    if b.starts_with(&[0xff, 0xd8]) {
        // The markers' segments, to the first start of frame.
        let mut p = 2;
        loop {
            while *b.get(p)? != 0xff {
                p += 1;
            }
            while *b.get(p)? == 0xff {
                p += 1;
            }
            let m = *b.get(p)?;
            p += 1;
            if matches!(m, 0xd0..=0xd9 | 0x01) {
                continue;
            }
            let len = u16::from_be_bytes(b.get(p..p + 2)?.try_into().ok()?) as usize;
            if matches!(m, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
                let h = u16::from_be_bytes(b.get(p + 3..p + 5)?.try_into().ok()?) as u64;
                let w = u16::from_be_bytes(b.get(p + 5..p + 7)?.try_into().ok()?) as u64;
                // (Arithmetic coding, SOF9 and up, can code a block in less than a bit.)
                let blocks = w.div_ceil(8) * h.div_ceil(8);
                return Some((w, h, (m < 0xc9).then_some(blocks / 8)));
            }
            p += len;
        }
    }
    None
}

/// Refuses an encoded image whose header claims more than [`MAX_IMAGE_PIXELS`], or, for a PNG
/// or a JPEG, more than its `len` bytes can hold (a PNG's scanlines deflated at the most, a
/// JPEG's luma blocks at a bit each): decoders size their buffers from the header before they
/// read the data, so a 70-byte PNG claiming 16383 x 16383 pixels had one allocate a gigabyte,
/// an 863-byte JPEG claiming 65302 x 254 pixels 224 MB.
pub fn check_image_header(head: &[u8], len: u64) -> Result<()> {
    let Some((w, h, least)) = header_size(head) else { return Ok(()) };
    if w.saturating_mul(h) > MAX_IMAGE_PIXELS {
        bail!("image of {w} x {h} pixels: more than {MAX_IMAGE_PIXELS}");
    }
    if least.is_some_and(|n| n > len.saturating_add(1024)) {
        bail!("image of {w} x {h} pixels in {len} bytes: its data cannot hold them");
    }
    Ok(())
}

/// [`check_image_header`] of a file.
fn check_image_file(path: &Path) -> Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = f.metadata()?.len();
    // (A JPEG's frame header can follow its EXIF and ICC segments: what is not in the first
    // 256 KiB is left to the decoder's own limits.)
    let mut head = Vec::new();
    f.by_ref().take(256 << 10).read_to_end(&mut head)?;
    check_image_header(&head, len).with_context(|| format!("decode image {}", path.display()))
}

/// Interleaved RGBA8 over the color `bg`, as RGB8 (Pillow's `BLEND` of `Paste.c`).
fn over(rgba: &[u8], bg: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for px in rgba.as_chunks::<4>().0 {
        let a = px[3] as u32;
        for c in 0..3 {
            let t = bg[c] as u32 * (255 - a) + px[c] as u32 * a + 128;
            out.push((((t >> 8) + t) >> 8) as u8);
        }
    }
    out
}

/// A JPEG as libjpeg decodes it by default, which is what Pillow, and so the reference
/// preprocessing of the vision models, sees: the accurate integer inverse DCT, triangular
/// ("fancy") chroma upsampling and the 16-bit fixed-point YCbCr conversion (oxideav-mjpeg's
/// `DecodeOptions::libjpeg_compatible`), where oxideav's own defaults are a float inverse DCT,
/// luma-guided chroma and exact conversion arithmetic, better pictures but other pixels (by up
/// to 32 of 255 on a 4:2:0 photograph). Grayscale and CMYK / YCCK come out as Pillow's
/// `convert("RGB")` gives them; the EXIF orientation is not applied, as Pillow does not.
/// `None` for bytes that are not a JPEG, or one this path does not decode (the caller's general
/// path then reports it).
fn jpeg_as_libjpeg(bytes: &[u8]) -> Option<RgbImage> {
    if !oxideav_mjpeg::probe(bytes) {
        return None;
    }
    let img = oxideav_mjpeg::decode_rgb8_with(bytes, &oxideav_mjpeg::DecodeOptions::libjpeg_compatible()).ok()?;
    let (width, height) = (img.width as usize, img.height as usize);
    Some(RgbImage {
        width,
        height,
        data: img.into_raw(),
    })
}

/// [`jpeg_as_libjpeg`] of a file: `None` unless it starts as a JPEG does.
fn jpeg_file(path: &Path) -> Result<Option<RgbImage>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut head = [0u8; 3];
    if file.read_exact(&mut head).is_err() || head != [0xff, 0xd8, 0xff] {
        return Ok(None);
    }
    let mut bytes = head.to_vec();
    file.read_to_end(&mut bytes).with_context(|| format!("read {}", path.display()))?;
    Ok(jpeg_as_libjpeg(&bytes))
}

impl Media {
    pub fn new() -> Self {
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        Self { ctx }
    }

    /// The oxideav registries (containers and codecs).
    pub fn context(&self) -> &RuntimeContext {
        &self.ctx
    }

    pub fn load_image(&self, path: &Path) -> Result<RgbImage> {
        check_image_file(path)?;
        if let Some(img) = jpeg_file(path)? {
            return Ok(img);
        }
        let file = oxideav_image::open(&self.ctx, path).map_err(|e| anyhow!("decode image {}: {e}", path.display()))?;
        let img = file.primary();
        let data = img.to_rgb8().map_err(|e| anyhow!("convert image to RGB: {e}"))?;
        Ok(RgbImage {
            width: img.width() as usize,
            height: img.height() as usize,
            data,
        })
    }

    /// [`Media::load_image`] with transparency composited onto the color `bg` (an image without
    /// transparency: as it is), as Pillow's `Image.paste` with the alpha channel as its mask
    /// does: `(bg * (255 - a) + c * a) / 255`, rounded.
    pub fn load_image_over(&self, path: &Path, bg: [u8; 3]) -> Result<RgbImage> {
        check_image_file(path)?;
        if let Some(img) = jpeg_file(path)? {
            return Ok(img);
        }
        let file = oxideav_image::open(&self.ctx, path).map_err(|e| anyhow!("decode image {}: {e}", path.display()))?;
        let img = file.primary();
        let data = if img.has_alpha() {
            let rgba = img.to_rgba8().map_err(|e| anyhow!("convert image to RGBA: {e}"))?;
            over(&rgba, bg)
        } else {
            img.to_rgb8().map_err(|e| anyhow!("convert image to RGB: {e}"))?
        };
        Ok(RgbImage {
            width: img.width() as usize,
            height: img.height() as usize,
            data,
        })
    }

    /// [`Media::load_image`] for an encoded image in memory (PNG, JPEG, WebP, GIF, BMP).
    pub fn decode_image(&self, bytes: &[u8]) -> Result<RgbImage> {
        check_image_header(bytes, bytes.len() as u64).context("decode image")?;
        if let Some(img) = jpeg_as_libjpeg(bytes) {
            return Ok(img);
        }
        let file = oxideav_image::decode_bytes(&self.ctx, bytes).map_err(|e| anyhow!("decode image: {e}"))?;
        let img = file.primary();
        let data = img.to_rgb8().map_err(|e| anyhow!("convert image to RGB: {e}"))?;
        Ok(RgbImage {
            width: img.width() as usize,
            height: img.height() as usize,
            data,
        })
    }

    /// Decodes the first audio stream of a file: its decoded frames and stream parameters (see
    /// [`av::AudioClip`]).
    pub fn decode_audio(&self, path: &Path) -> Result<av::AudioClip> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut input: Box<dyn oxideav_core::ReadSeek> = Box::new(file);
        let ext = path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase());
        let format = self
            .ctx
            .containers
            .probe_input(&mut *input, ext.as_deref())
            .map_err(|e| anyhow!("detect audio format of {}: {e}", path.display()))?;
        let mut demuxer = self
            .ctx
            .containers
            .open_demuxer(&format, input, &self.ctx.codecs)
            .map_err(|e| anyhow!("open {format} demuxer: {e}"))?;
        let stream = demuxer
            .streams()
            .iter()
            .find(|s| s.params.media_type == MediaType::Audio)
            .cloned()
            .ok_or_else(|| anyhow!("{}: no audio stream", path.display()))?;
        let mut decoder = oxideav_pipeline::make_decoder(&self.ctx.codecs, &stream.params)
            .map_err(|e| anyhow!("no decoder for {:?}: {e}", stream.params.codec_id))?;
        let adts = AdtsHeader::for_stream(&stream.params);
        let mut frames = Vec::new();
        let take = |frame: Frame, frames: &mut Vec<oxideav_core::AudioFrame>| {
            if let Frame::Audio(af) = frame {
                frames.push(af);
            }
        };
        loop {
            let pkt = match demuxer.next_packet() {
                Ok(p) => p,
                Err(e) if e.is_eof() => break,
                Err(e) => bail!("demux error: {e}"),
            };
            if pkt.stream_index != stream.index {
                continue;
            }
            let pkt = match adts.as_ref().and_then(|h| h.wrap(&pkt.data)) {
                Some(data) => oxideav_core::Packet { data, ..pkt },
                None => pkt,
            };
            decoder.send_packet(&pkt).map_err(|e| anyhow!("decode: {e}"))?;
            loop {
                match decoder.receive_frame() {
                    Ok(f) => take(f, &mut frames),
                    Err(e) if e.is_need_more() || e.is_eof() => break,
                    Err(e) => bail!("decode: {e}"),
                }
            }
        }
        let _ = decoder.flush();
        while let Ok(f) = decoder.receive_frame() {
            take(f, &mut frames);
        }
        Ok(av::AudioClip::new(frames, stream.params))
    }

    /// Decodes any supported audio container/codec and returns mono samples at `target_rate`.
    pub fn load_audio(&self, path: &Path, target_rate: usize) -> Result<Vec<f32>> {
        let clip = self.decode_audio(path)?;
        clip.to_mono(target_rate).with_context(|| path.display().to_string())
    }
}

/// The ADTS header of an AAC track whose packets are bare access units configured by an
/// `AudioSpecificConfig` (MP4's `esds`, Matroska's CodecPrivate): oxideav-aac 0.1.7, its latest
/// release, decodes only ADTS or LOAS ("packet has neither an ADTS nor a LOAS syncword"), so
/// those packets are given the ADTS header the configuration implies.
pub(crate) struct AdtsHeader {
    /// `profile_ObjectType` (`audioObjectType - 1`).
    profile: u8,
    /// `sampling_frequency_index`.
    rate_index: u8,
    /// `channel_configuration`.
    channels: u8,
}

impl AdtsHeader {
    /// For an `aac` stream with an AudioSpecificConfig ADTS can carry: AAC Main, LC, SSR or LTP
    /// (object types 1 to 4) at a tabulated rate, with a channel configuration of 1 to 7.
    pub(crate) fn for_stream(params: &oxideav_core::CodecParameters) -> Option<Self> {
        let asc = &params.extradata;
        if params.codec_id.as_str() != "aac" || asc.len() < 2 {
            return None;
        }
        let aot = asc[0] >> 3;
        let rate_index = ((asc[0] & 7) << 1) | (asc[1] >> 7);
        let channels = (asc[1] >> 3) & 15;
        ((1..=4).contains(&aot) && rate_index < 13 && (1..=7).contains(&channels)).then_some(Self {
            profile: aot - 1,
            rate_index,
            channels,
        })
    }

    /// `au` behind its 7-byte ADTS header; `None` when it already is an ADTS frame (a raw data
    /// block starts with a 3-bit element id below 7, never with the 12-bit syncword) or is too
    /// long for one.
    pub(crate) fn wrap(&self, au: &[u8]) -> Option<Vec<u8>> {
        let len = au.len() + 7;
        if (au.len() >= 2 && au[0] == 0xFF && au[1] & 0xF0 == 0xF0) || len >= 1 << 13 {
            return None;
        }
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(&[
            0xFF,
            // MPEG-4, layer 0, no CRC.
            0xF1,
            (self.profile << 6) | (self.rate_index << 2) | (self.channels >> 2),
            ((self.channels & 3) << 6) | (len >> 11) as u8,
            (len >> 3) as u8,
            ((len & 7) << 5) as u8 | 0x1F,
            // Buffer fullness 0x7FF (variable rate), one raw data block.
            0xFC,
        ]);
        out.extend_from_slice(au);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(has_test_data)]
    use super::Media;
    use super::over;

    /// JPEG files decode to the pixels Pillow 13 (libjpeg-turbo) gives, exactly: a 23x19 4:2:0
    /// baseline file and a 4:2:2 progressive one with strong colour edges (the files and their
    /// `Image.open(f).convert("RGB").tobytes()` are in `tests/data`). oxideav's default
    /// reconstruction differs by up to 96 and 61 of 255 on these two.
    #[cfg(has_test_data)]
    #[test]
    fn jpeg_decodes_as_pillow() {
        let media = Media::new();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
        for name in ["jpeg_420", "jpeg_422_progressive"] {
            let want = std::fs::read(dir.join(format!("{name}.rgb"))).unwrap();
            let path = dir.join(format!("{name}.jpg"));
            for (how, img) in [
                ("file", media.load_image(&path).unwrap()),
                ("file over", media.load_image_over(&path, [255; 3]).unwrap()),
                ("bytes", media.decode_image(&std::fs::read(&path).unwrap()).unwrap()),
            ] {
                assert_eq!((img.width, img.height), (23, 19), "{name} {how}");
                assert!(img.data == want, "{name} {how}: pixels differ from Pillow's");
            }
        }
    }

    /// Pillow 13's `Image.paste(rgba, mask=alpha)` onto white and onto gray for the same pixels.
    #[test]
    fn alpha_over_a_color() {
        #[rustfmt::skip]
        let rgba = [
            200, 100, 0, 128,  0, 0, 0, 0,  10, 20, 30, 255,  255, 255, 255, 1,
            1, 2, 3, 254,  77, 150, 233, 77,  0, 0, 0, 127,
        ];
        #[rustfmt::skip]
        let white = [
            227, 177, 127,  255, 255, 255,  10, 20, 30,  255, 255, 255,
            2, 3, 4,  201, 223, 248,  128, 128, 128,
        ];
        #[rustfmt::skip]
        let gray = [
            164, 113, 63,  127, 127, 127,  10, 20, 30,  128, 128, 128,
            1, 2, 3,  112, 134, 159,  64, 64, 64,
        ];
        assert_eq!(over(&rgba, [255; 3]), white);
        assert_eq!(over(&rgba, [127; 3]), gray);
    }
}
