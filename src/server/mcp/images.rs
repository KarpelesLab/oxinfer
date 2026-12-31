//! Short-lived, per-listener references for generated PNGs. Only the
//! frontend accepting the authenticated MCP call retains the result.
//! Resolve before ordinary HTTP routing, so a later edit can move nodes.
use super::Context;
use crate::server::openai::responses::store::owner;
use purecrypto::rng::{OsRng, RngCore};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const MAX_BYTES: usize = 64 << 20;
const MAX_IMAGES: usize = 128;
const LIFETIME: Duration = Duration::from_secs(30 * 60);
const MISSING: &str = "Unknown or expired image_id. Use the same MCP server and API key, or supply an inline image.";

struct Entry {
    owner: [u8; 32],
    id: String,
    created: Instant,
    png: Box<str>,
}

#[derive(Default)]
struct History {
    bytes: usize,
    entries: VecDeque<Entry>,
}

impl History {
    fn prune(&mut self, now: Instant, reserve: usize) {
        while self.entries.front().is_some_and(|first| {
            now.duration_since(first.created) >= LIFETIME
                || self.bytes + reserve > MAX_BYTES
                || (reserve > 0 && self.entries.len() >= MAX_IMAGES)
        }) {
            self.bytes -= self.entries.pop_front().unwrap().png.len();
        }
    }

    fn remember(&mut self, owner: [u8; 32], png: &str) -> Option<String> {
        if png.is_empty() || png.len() > MAX_BYTES {
            return None;
        }
        let mut bytes = [0; 16];
        OsRng.fill_bytes(&mut bytes);
        let id = format!("img_{:032x}", u128::from_le_bytes(bytes));
        let created = Instant::now();
        self.prune(created, png.len());
        self.bytes += png.len();
        self.entries.push_back(Entry {
            owner,
            id: id.clone(),
            created,
            png: png.into(),
        });
        Some(id)
    }

    fn resolve(&mut self, owner: [u8; 32], id: &str, remaining: &mut usize) -> Result<String, &'static str> {
        self.prune(Instant::now(), 0);
        let image = self.entries.iter().find(|e| e.owner == owner && e.id == id).ok_or(MISSING)?;
        *remaining = remaining
            .checked_sub(image.png.len())
            .ok_or("Combined images exceed the request size limit.")?;
        Ok(image.png.to_string())
    }
}

#[derive(Default)]
pub(in crate::server) struct Images(Mutex<History>);

pub(super) fn remember(ctx: &Context<'_>, result: &mut Value) {
    let Ok(key) = owner(ctx.api, ctx.req) else { return };
    let Some(items) = result.get_mut("data").and_then(Value::as_array_mut) else {
        return;
    };
    for item in items {
        let png = item["b64_json"]
            .as_str()
            .or_else(|| item["url"].as_str()?.strip_prefix("data:image/png;base64,"));
        if let Some(png) = png
            && let Some(id) = ctx.api.mcp_images.0.lock().unwrap_or_else(|e| e.into_inner()).remember(key, png)
        {
            item["image_id"] = json!(id);
        }
    }
}

pub(super) fn resolve(ctx: &Context<'_>, name: &str, data: &mut Value) -> Result<(), String> {
    let fields: &[&str] = match name {
        "edit_image" => &["image", "mask"],
        "segment" => &["image"],
        "depth" if data["kind"] != "video" => &["file"],
        "ocr" => &["file"],
        _ => return Ok(()),
    };
    // A repeated ID cannot expand an arbitrarily small request without bound.
    let mut remaining = ctx.api.opts.max_body;
    for &field in fields {
        let Some(value) = data.get_mut(field) else { continue };
        let inputs = match value {
            Value::Array(inputs) => inputs.as_mut_slice(),
            _ => std::slice::from_mut(value),
        };
        for input in inputs {
            if let Some(id) = input.as_str().filter(|s| s.starts_with("img_")) {
                let key = owner(ctx.api, ctx.req).map_err(|_| MISSING)?;
                let png = ctx
                    .api
                    .mcp_images
                    .0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .resolve(key, id, &mut remaining)?;
                *input = Value::String(png);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_scoped_expire_and_have_a_bounded_expansion() {
        let mut history = History::default();
        let id = history.remember([1; 32], "YQ==").unwrap();
        let mut remaining = 6;
        assert_eq!(history.resolve([2; 32], &id, &mut remaining).unwrap_err(), MISSING);
        assert_eq!(history.resolve([1; 32], &id, &mut remaining).unwrap(), "YQ==");
        assert!(history.resolve([1; 32], &id, &mut remaining).is_err());
        history.prune(Instant::now() + LIFETIME, 0);
        assert_eq!(history.resolve([1; 32], &id, &mut remaining).unwrap_err(), MISSING);
        assert_eq!(history.bytes, 0);
        for _ in 0..=MAX_IMAGES {
            history.remember([1; 32], "YQ==").unwrap();
        }
        assert_eq!(history.entries.len(), MAX_IMAGES);
        history.prune(Instant::now(), MAX_BYTES - 4);
        assert_eq!(history.bytes, 4);
    }
}
