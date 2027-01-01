//! The MCP call reserves storage under the caller's credentials. The host
//! transfers bytes directly over HTTP, never through the agent's context.
use super::{Context, failure, tool};
use serde_json::{Value, json};

pub(super) fn tools() -> Vec<Value> {
    let id = json!({"file_id":{"type":"string","pattern":"^file-[0-9a-fA-F]{32}_[0-9a-fA-F]{32}$"}});
    vec![
        tool(
            "oxinfer_create_file",
            "Reserve a temporary file. Have the host PUT raw bytes to upload_url on the configured server, without the API key. Keep signed URLs private. Use the ready file_id in media arguments.",
            json!({"filename":{"type":"string","minLength":1,"description":"Filename without a directory."},
                "content_type":{"type":"string","minLength":1,"description":"Media type, e.g. image/png."},
                "bytes":{"type":"integer","minimum":1,"description":"Expected upload size in bytes, if known."}}),
            &["filename", "content_type"],
            false,
        ),
        tool(
            "oxinfer_get_file",
            "Read temporary file metadata and renew its signed upload_url (pending) or download_url (ready). Use the same server and key.",
            id.clone(),
            &["file_id"],
            true,
        ),
        tool(
            "oxinfer_delete_file",
            "Delete a temporary file and invalidate its signed URLs, including an unfinished upload.",
            id,
            &["file_id"],
            false,
        ),
    ]
}

pub(super) fn call(ctx: &Context<'_>, name: &str, args: &Value) -> Option<Value> {
    let method = match name {
        "oxinfer_create_file" => return Some(ctx.result(ctx.request("POST", "/v1/files", args))),
        "oxinfer_get_file" => "GET",
        "oxinfer_delete_file" => "DELETE",
        _ => return None,
    };
    let Some(id) = args["file_id"].as_str().filter(|id| super::super::files::node_of(id).is_some()) else {
        return Some(failure("expected a file_id returned by this server"));
    };
    Some(ctx.result(ctx.request(method, &format!("/v1/files/{id}"), &Value::Null)))
}
