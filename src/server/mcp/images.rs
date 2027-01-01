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

    fn resolve(&mut self, owner: [u8; 32], id: &str, remaining: &mut usize) -> Result<&str, &'static str> {
        self.prune(Instant::now(), 0);
        let image = self.entries.iter().find(|e| e.owner == owner && e.id == id).ok_or(MISSING)?;
        *remaining = remaining
            .checked_sub(image.png.len())
            .ok_or("Combined images exceed the request size limit.")?;
        Ok(&image.png)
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
    // Resolve only native image inputs. Never substitute IDs in prompts,
    // assistant text, tool arguments or other arbitrary JSON. All references
    // in the request share one budget, including repeated IDs.
    let mut remaining = ctx.api.opts.max_body;
    let mut replace = |input: &mut Value, url: bool| -> Result<(), String> {
        let Some(id) = input.as_str().filter(|s| s.starts_with("img_")) else {
            return Ok(());
        };
        let prefix = if url { "data:image/png;base64," } else { "" };
        remaining = remaining
            .checked_sub(prefix.len())
            .ok_or("Combined images exceed the request size limit.")?;
        let key = owner(ctx.api, ctx.req).map_err(|_| MISSING)?;
        let mut history = ctx.api.mcp_images.0.lock().unwrap_or_else(|e| e.into_inner());
        let png = history.resolve(key, id, &mut remaining)?;
        *input = Value::String(format!("{prefix}{png}"));
        Ok(())
    };
    let fields: &[&str] = match name {
        "generate_image" => &["control_image", "mask"],
        "edit_image" => &["image", "mask", "control_image"],
        "systemone" => &["images"],
        "decide" => {
            if let Some(images) = data.pointer_mut("/attachments/images").and_then(Value::as_array_mut) {
                for image in images {
                    replace(image, true)?;
                }
            }
            if let Some(parts) = data.get_mut("state").and_then(Value::as_array_mut) {
                for part in parts {
                    if let Some(image) = part.get_mut("image") {
                        replace(image, true)?;
                    } else if let Some(image) = image_part(part) {
                        replace(image, true)?;
                    }
                }
            }
            return Ok(());
        }
        "segment" => &["image"],
        "world" => &["image", "foreground_masks", "sky_mask"],
        "depth" if data["kind"] != "video" => &["file"],
        "ocr" => &["file"],
        "cua_act" => &["image", "history_frames"],
        "generate_video" => &["first_frame", "input_reference", "last_frame", "references"],
        "chat" | "responses" | "messages" | "count_tokens" => {
            let responses = name == "responses" || (name == "count_tokens" && data.get("input").is_some());
            let field = if responses { "input" } else { "messages" };
            let Some(messages) = data.get_mut(field).and_then(Value::as_array_mut) else {
                return Ok(());
            };
            for message in messages {
                if message["role"] != "user" {
                    continue;
                }
                let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
                    continue;
                };
                for part in parts {
                    if let Some(value) = image_part(part) {
                        replace(value, true)?;
                    }
                }
            }
            return Ok(());
        }
        _ => return Ok(()),
    };
    for &field in fields {
        let Some(value) = data.get_mut(field) else { continue };
        let inputs = match value {
            Value::Array(inputs) => inputs.as_mut_slice(),
            _ => std::slice::from_mut(value),
        };
        for input in inputs {
            if matches!(name, "generate_video" | "systemone") {
                let value = if field != "references" && input.get("image_url").is_some() {
                    &mut input["image_url"]
                } else {
                    input
                };
                replace(url_value(value), true)?;
            } else {
                replace(input, false)?;
            }
        }
    }
    Ok(())
}

// Only rewrite the URL in a recognized image part. Preserve detail
// flags and other siblings.
fn image_part(part: &mut Value) -> Option<&mut Value> {
    let keys: &[&str] = match part.get("type")?.as_str()? {
        "image" if part.get("source").is_some() => {
            let source = part.get_mut("source")?;
            if source.get("type")? != "url" {
                return None;
            }
            return source.get_mut("url");
        }
        "image" => &["image", "image_url", "url"],
        "image_url" | "input_image" => &["image_url", "image"],
        _ => return None,
    };
    let key = keys.iter().find(|&&key| part.get(key).is_some())?;
    part.get_mut(*key).map(url_value)
}

// The HTTP API accepts either a string or {"url": "...", ...}.
fn url_value(v: &mut Value) -> &mut Value {
    if v.get("url").is_some() { &mut v["url"] } else { v }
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
