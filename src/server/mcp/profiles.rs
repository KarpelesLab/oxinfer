//! Profile logs are an administrator feature, independent of response storage.
//! Ask the same learning endpoints as the web client. Omit the profile directories.
use super::super::learn;
use super::{Context, actions, failure, success, tool};
use serde_json::{Value, json};

pub(super) fn tools() -> Vec<Value> {
    let model = json!({"type":"string","minLength":1,"description":"Base ID of a model listed on this server, without @PROFILE."});
    let profile = json!({"type":"string","minLength":1,"maxLength":64,"description":"Profile name: letters, digits, hyphens, underscores or dots, no leading dot."});
    let id = json!({"type":"string","minLength":1,"description":"ID of a logged choice. Use the exact ID from oxinfer_episodes."});
    let session = json!({"type":"string","minLength":1,"description":"Conversation name from profile_session or X-Session-Id."});
    let outcome = json!({
        "id":id, "ids":{"type":"array","items":id,"minItems":1}, "session":session,
        "reward":{"type":"number","minimum":-1,"maximum":1},
        "result":{"enum":["good","bad"]}, "kind":{"type":"string"}, "note":{"type":"string"}
    });
    let mut report = outcome.clone();
    report["outcomes"] = json!({"type":"array","minItems":1,"items":{"type":"object","properties":outcome,"additionalProperties":false}});
    vec![
        tool(
            "oxinfer_profiles",
            "List this model's local chat profiles, episode and outcome counts and active adapter versions. With permission to log the conversation, pass profile to oxinfer_chat. The first logged reply creates the profile.",
            json!({"model":model}),
            &["model"],
            true,
        ),
        tool(
            "oxinfer_episodes",
            "Review local profile episode metadata and latest feedback, without prompt or response tokens. Use id alone to inspect one choice. Otherwise filter and page with last_id as after while has_more is true.",
            json!({"model":model, "profile":profile, "session":session, "id":id, "order":{"enum":["asc","desc"],"default":"desc"},
                "after":id, "limit":{"type":"integer","minimum":1,"maximum":1000,"default":50}}),
            &[],
            true,
        ),
        tool(
            "oxinfer_record_outcome",
            "Append observed feedback for a logged reply. Supply id or ids and either result (good or bad) or reward (-1 to 1). A session instead selects all its unjudged replies across profiles and models. For a batch supply only outcomes. Does not start training.",
            report,
            &[],
            false,
        ),
        tool(
            "oxinfer_delete_profile_adapter",
            "Delete the adapter files for one local profile, keeping its episodes and outcomes. Only do this at the user's explicit request.",
            json!({"model":model,"profile":profile}),
            &["model", "profile"],
            false,
        ),
    ]
}

fn base<'a>(ctx: &Context<'_>, args: &'a Value) -> Result<&'a str, &'static str> {
    args["model"]
        .as_str()
        .filter(|s| !s.contains(['?', '#']) && !s.chars().any(char::is_control) && ctx.api.models.lookup(s).is_some())
        .ok_or("Use an exact base model ID listed on this server.")
}

fn profile(args: &Value) -> Result<&str, &'static str> {
    args["profile"]
        .as_str()
        .filter(|s| learn::valid_profile(s))
        .ok_or("Invalid profile name.")
}

pub(super) fn chat(ctx: &Context<'_>, path: &str, mut body: Value) -> Result<super::ApiResponse, String> {
    if !ctx.profiles_enabled() {
        return Err("Chat profiles are unavailable.".into());
    }
    let model = base(ctx, &body)?;
    let profile = profile(&body)?;
    let target = format!("{model}@{profile}");
    if ctx.api.models.lookup(&target).is_some() {
        return Err("The requested profile name conflicts with a listed model ID.".into());
    }
    let fields = body.as_object_mut().unwrap();
    fields.remove("profile");
    let session = fields
        .remove("profile_session")
        .map(|s| {
            learn::session_name(s.as_str())
                .filter(|v| s == *v)
                .ok_or("profile_session must be 1 to 128 printable ASCII characters without spaces.")
        })
        .transpose()?;
    fields.insert("model".into(), target.into());
    let mut sub = ctx.internal_request("POST", path, "application/json", body.to_string().into_bytes());
    if session.is_some() {
        sub.session = session;
    }
    Ok(ctx.api.handle(&sub).collect())
}

pub(super) fn call(ctx: &Context<'_>, name: &str, args: &Value) -> Option<Value> {
    if !ctx.profiles_enabled() {
        return None;
    }
    let (method, path) = match name {
        "oxinfer_profiles" | "oxinfer_delete_profile_adapter" => {
            let model = match base(ctx, args) {
                Ok(m) => m,
                Err(e) => return Some(failure(e)),
            };
            if name == "oxinfer_profiles" {
                ("GET", format!("/v1/models/{model}/profiles"))
            } else {
                let profile = match profile(args) {
                    Ok(s) => s,
                    Err(e) => return Some(failure(e)),
                };
                ("DELETE", format!("/v1/models/{model}/profiles/{profile}/adapter"))
            }
        }
        "oxinfer_episodes" => {
            let path = if let Some(id) = args["id"].as_str() {
                if args.as_object()?.len() != 1 || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b)) {
                    return Some(failure("Use a single episode id without list filters."));
                }
                format!("/v1/episodes/{id}")
            } else {
                match actions::query(
                    "/v1/episodes".into(),
                    args,
                    &["model", "profile", "session", "after", "order", "limit"],
                ) {
                    Ok(path) => path,
                    Err(e) => return Some(failure(e)),
                }
            };
            ("GET", path)
        }
        "oxinfer_record_outcome" => {
            if args.get("outcomes").is_some() && args.as_object()?.len() != 1 {
                return Some(failure("Supply outcomes on its own for a batch."));
            }
            return Some(ctx.result(ctx.request("POST", "/v1/outcomes", args)));
        }
        _ => return None,
    };
    let r = ctx.request(method, &path, &Value::Null);
    if name == "oxinfer_profiles" && r.status == 200 {
        let Ok(mut data) = serde_json::from_slice::<Value>(&r.body) else {
            return Some(failure("Invalid profile listing."));
        };
        if let Some(rows) = data["data"].as_array_mut() {
            for row in rows.iter_mut().filter_map(Value::as_object_mut) {
                row.remove("path");
            }
        }
        return Some(success(data));
    }
    Some(ctx.result(r))
}
