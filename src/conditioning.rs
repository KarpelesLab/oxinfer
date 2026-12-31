//! Bounded, per-pipeline reuse for repeated generation jobs. The server
//! opts in when it loads a model. Never save the prompt or source media.

use anyhow::Result;
use purecrypto::hash::{Digest, Sha256};
use std::sync::{Arc, Mutex};

pub(crate) type Key = [u8; 32];

struct Entry<T> {
    key: Key,
    value: Arc<T>,
}

/// A single successful encoding. Callers may hold the previous value
/// while a new one is computed, without holding the lock around inference.
pub(crate) struct Cache<T> {
    pub enabled: bool,
    entry: Mutex<Option<Entry<T>>>,
}

impl<T> Default for Cache<T> {
    fn default() -> Self {
        Self {
            enabled: false,
            entry: Mutex::new(None),
        }
    }
}

impl<T> Cache<T> {
    pub fn resolve(&self, key: impl FnOnce() -> Key, build: impl FnOnce() -> Result<T>, bytes: impl FnOnce(&T) -> usize) -> Result<Arc<T>> {
        if !self.enabled {
            return build().map(Arc::new);
        }
        let key = key();
        if let Some(entry) = self.entry.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            && entry.key == key
        {
            return Ok(Arc::clone(&entry.value));
        }
        let value = Arc::new(build()?);
        if bytes(&value) <= 32 << 20 {
            *self.entry.lock().unwrap_or_else(|e| e.into_inner()) = Some(Entry {
                key,
                value: Arc::clone(&value),
            });
        }
        Ok(value)
    }
}

pub(crate) fn prompts(prompts: &[&str], media: Option<Key>) -> Key {
    let mut h = Sha256::new();
    h.update(&prompts.len().to_le_bytes());
    for prompt in prompts {
        h.update(&prompt.len().to_le_bytes());
        h.update(prompt.as_bytes());
    }
    if let Some(media) = media {
        h.update(&media);
    }
    h.finalize()
}

fn image(h: &mut Sha256, im: &crate::sd::Image) {
    h.update(&im.width.to_le_bytes());
    h.update(&im.height.to_le_bytes());
    h.update(&im.rgb.len().to_le_bytes());
    h.update(&im.rgb);
}

pub(crate) fn keyframes(frames: &[&crate::sd::Image]) -> Key {
    let mut h = Sha256::new();
    h.update(b"keyframes");
    for frame in frames {
        image(&mut h, frame);
    }
    h.finalize()
}

pub(crate) fn references(refs: &[crate::minimax_h3::ref2va::Reference]) -> Key {
    use crate::minimax_h3::ref2va::Reference;
    let mut h = Sha256::new();
    h.update(b"references");
    for r in refs {
        match r {
            Reference::Image(im) => {
                h.update(&[1]);
                image(&mut h, im);
            }
            Reference::Video { frames, .. } => {
                h.update(&[2]);
                h.update(&frames.len().to_le_bytes());
                for im in frames {
                    image(&mut h, im);
                }
            }
            Reference::Audio(_) => h.update(&[3]),
        }
        h.update(&[u8::from(r.has_audio())]);
        if let Reference::Audio(audio) | Reference::Video { audio: Some(audio), .. } = r {
            for ch in audio {
                h.update(&ch.len().to_le_bytes());
                for part in ch.chunks(1024) {
                    let mut buf = [0; 4096];
                    for (v, b) in part.iter().zip(buf.as_chunks_mut::<4>().0) {
                        *b = v.to_le_bytes();
                    }
                    h.update(&buf[..4 * part.len()]);
                }
            }
        }
    }
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_successful_bounded_encodings_are_shared() {
        let mut cache = Cache::default();
        let a = prompts(&["ab", "c"], None);
        let b = prompts(&["a", "bc"], None);
        assert_ne!(a, b);
        let first = cache.resolve(|| panic!(), || Ok(1), |_| 0).unwrap();
        cache.enabled = true;
        let second = cache.resolve(|| a, || Ok(2), |_| 4).unwrap();
        assert_ne!(first, second);
        assert!(cache.resolve(|| b, || anyhow::bail!("failure"), |_| 0).is_err());
        let _ = cache.resolve(|| b, || Ok(3), |_| 33 << 20).unwrap();
        assert!(Arc::ptr_eq(&second, &cache.resolve(|| a, || panic!(), |_| 4).unwrap()));
        assert_eq!(*cache.resolve(|| b, || Ok(4), |_| 4).unwrap(), 4);
        assert_eq!(*cache.resolve(|| a, || Ok(5), |_| 4).unwrap(), 5);
    }

    #[test]
    fn visual_and_audio_content_are_part_of_the_key() {
        use crate::minimax_h3::ref2va::Reference;
        let im = |w| crate::sd::Image {
            width: w,
            height: 2 / w,
            rgb: vec![20; 6],
        };
        assert_ne!(keyframes(&[&im(1)]), keyframes(&[&im(2)]));
        assert_ne!(keyframes(&[&im(1)]), references(&[Reference::Image(im(1))]));
        let clip = |x| Reference::Video {
            frames: vec![im(1)],
            audio: Some([vec![0.25], vec![x]]),
        };
        assert_ne!(references(&[clip(0.5)]), references(&[clip(0.0)]));
        assert_ne!(references(&[clip(0.5), clip(0.0)]), references(&[clip(0.0), clip(0.5)]));
    }
}
