//! Install a fixed, keyless HTTP MCP entry in a local client's user settings.
//! Neither the URL, the config path, nor any client options come from a request.
use super::{Access, Api, ApiError, ApiRequest, ApiResult, Output, json_ok};
use crate::opencode::{WRITE, jsonc, save};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};

fn local_host(h: &str) -> bool {
    if h.starts_with('[') {
        return h == "[::1]" || h.parse::<SocketAddr>().is_ok_and(|a| a.ip().is_loopback());
    }
    let name = match h.split_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok() => name,
        Some(_) => return false,
        None => h,
    };
    name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')) && super::loopback_name(name)
}

fn loopback(mut addr: SocketAddr) -> Option<SocketAddr> {
    if addr.ip().is_unspecified() {
        addr.set_ip(if addr.is_ipv4() {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        } else {
            IpAddr::V6(Ipv6Addr::LOCALHOST)
        });
    }
    (addr.ip().is_loopback() && addr.port() != 0).then_some(addr)
}

fn url(api: &Api, req: &ApiRequest, access: Access) -> ApiResult<String> {
    if access != Access::Admin || !api.local(req) || req.hops != 0 || !req.host.as_deref().is_some_and(local_host) {
        return Err(ApiError::new(
            403,
            "MCP client settings require a local administrator connected directly over loopback",
        ));
    }
    // A port of 0 in the options may have been replaced when binding. The public
    // port and Host header need not be ports this server actually listens on.
    let addr = match api.tls() {
        Some(tls) => tls.listeners.iter().find_map(|l| loopback(l.addr)),
        None => std::iter::once(&api.opts.listen)
            .chain(api.opts.listen_more.iter().map(|l| &l.addr))
            .find_map(|a| loopback(a.to_socket_addrs().ok()?.next()?)),
    };
    addr.map(|a| format!("http://{a}/mcp"))
        .ok_or_else(|| ApiError::new(409, "MCP setup needs a listener reachable on loopback"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    client: String,
    action: String,
}

fn parse_change(body: &[u8]) -> ApiResult<Change> {
    // serde can also deserialize a struct from a positional array.
    if !body.trim_ascii_start().starts_with(b"{") {
        return Err(ApiError::bad("expected an MCP client settings object"));
    }
    serde_json::from_slice(body).map_err(|_| ApiError::bad("expected client and action (install or remove)"))
}

pub(super) fn route(api: &Api, req: &ApiRequest, access: Access, post: bool) -> ApiResult<Output> {
    let url = url(api, req, access)?;
    let change = post.then(|| parse_change(&req.body)).transpose()?;
    let env = |k| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = env("HOME").or_else(|| if cfg!(windows) { env("USERPROFILE") } else { None });
    // Also serializes with the OpenCode provider editor.
    let _guard = super::lock(&WRITE);
    let clients = clients(home, crate::opencode::config_dir(), env("CLAUDE_CONFIG_DIR"));
    json_ok(configure(&url, clients, change)?)
}

struct Client {
    id: &'static str,
    name: &'static str,
    path: Option<PathBuf>,
    detected: bool,
}

fn clients(home: Option<PathBuf>, opencode: Option<PathBuf>, claude: Option<PathBuf>) -> [Client; 4] {
    let home = home.filter(|p| p.is_absolute());
    let at_home = |name: &str| home.as_ref().map(|p| p.join(name));
    let config = |id, name, dir: Option<PathBuf>, file: &str| {
        let dir = dir.filter(|d| d.is_absolute());
        Client {
            id,
            name,
            detected: dir.as_ref().is_some_and(|p| p.is_dir()),
            path: dir.map(|d| d.join(file)),
        }
    };
    let mut code = config("opencode", "OpenCode", opencode, "opencode.json");
    if let Some(path) = &mut code.path {
        let jsonc = path.with_extension("jsonc");
        if fs::symlink_metadata(&jsonc).is_ok() {
            *path = jsonc;
        }
    }
    let claude = match claude {
        Some(dir) => config("claude", "Claude Code", Some(dir), ".claude.json"),
        None => Client {
            id: "claude",
            name: "Claude Code",
            path: at_home(".claude.json"),
            detected: at_home(".claude").is_some_and(|d| d.is_dir()) || at_home(".claude.json").is_some_and(|p| p.is_file()),
        },
    };
    [
        code,
        claude,
        config("cursor", "Cursor", at_home(".cursor"), "mcp.json"),
        config("gemini", "Gemini CLI", at_home(".gemini"), "settings.json"),
    ]
}

#[derive(Debug)]
enum Issue {
    Conflict(&'static str),
    Error(&'static str),
}

impl Issue {
    fn message(&self) -> &'static str {
        match self {
            Self::Conflict(m) | Self::Error(m) => m,
        }
    }
}

const INVALID: Issue = Issue::Error("Cannot parse the client settings as a JSON object");
const EDIT: Issue = Issue::Error("Cannot safely edit the client settings");

fn read(path: &Path) -> Result<Option<String>, Issue> {
    let error = Issue::Error("Cannot read the client settings as a regular file");
    match fs::metadata(path) {
        Ok(m) if m.is_file() => fs::read_to_string(path).map(Some).map_err(|_| error),
        // A dangling symlink is not an absent file.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && fs::symlink_metadata(path).is_err() => Ok(None),
        _ => Err(error),
    }
}

// JSON readers silently collapse duplicate keys. Never edit an ambiguous entry.
fn member<'a>(node: &'a jsonc::Node, name: &str) -> Result<Option<&'a jsonc::Node>, Issue> {
    let jsonc::Kind::Object(keys) = &node.kind else {
        return Err(Issue::Conflict("Expected an object for MCP settings"));
    };
    let mut matches = keys.iter().filter(|m| m.key == name);
    let first = matches.next();
    if matches.next().is_some() {
        return Err(Issue::Conflict("Duplicate MCP settings in the client configuration"));
    }
    Ok(first.map(|m| &m.value))
}

struct Settings {
    original: Option<String>,
    doc: jsonc::Doc,
    installed: bool,
}

impl Client {
    fn key(&self) -> [&'static str; 2] {
        [if self.id == "opencode" { "mcp" } else { "mcpServers" }, "oxinfer"]
    }

    fn entry(&self, url: &str) -> Value {
        match self.id {
            "opencode" => json!({"type":"remote","url":url,"enabled":true}),
            "claude" => json!({"type":"http","url":url}),
            "gemini" => json!({"httpUrl":url}),
            _ => json!({"url":url}),
        }
    }

    fn inspect(&self, text: &str, url: &str) -> Result<(jsonc::Doc, bool), Issue> {
        let doc = jsonc::parse(text).map_err(|_| INVALID)?;
        let value = doc.value(text).map_err(|_| INVALID)?;
        if !value.is_object() {
            return Err(INVALID);
        }
        let [section, key] = self.key();
        let mut installed = false;
        if let Some(root) = &doc.root
            && let Some(mcp) = member(root, section)?
            && let Some(entry) = member(mcp, key)?
        {
            let expected = self.entry(url);
            let same_size = matches!(&entry.kind, jsonc::Kind::Object(fields) if fields.len() == expected.as_object().unwrap().len());
            if !same_size || value[section][key] != expected {
                return Err(Issue::Conflict("The client already has a different oxinfer MCP entry"));
            }
            let edits = jsonc::remove(text, &doc, &self.key()).map_err(|_| EDIT)?.ok_or(EDIT)?;
            if doc.comments_in(&edits.iter().collect::<Vec<_>>()) != 0 {
                return Err(Issue::Conflict("Removing this entry would delete comments"));
            }
            installed = true;
        }
        Ok((doc, installed))
    }

    fn file(&self, path: &Path, url: &str) -> Result<Settings, Issue> {
        let original = read(path)?;
        let (doc, installed) = self.inspect(original.as_deref().unwrap_or_default(), url)?;
        Ok(Settings { original, doc, installed })
    }

    fn load(&mut self, url: &str) -> Result<Settings, Issue> {
        let path = self
            .path
            .as_ref()
            .ok_or(Issue::Error("No absolute configuration directory for this client"))?;
        let settings = self.file(path, url)?;
        // OpenCode reads both files. An entry in .json can be independent of
        // the provider configuration in .jsonc and vice versa.
        if self.id == "opencode" && path.extension().is_some_and(|e| e == "jsonc") {
            let other = path.with_extension("json");
            let alternate = self.file(&other, url)?;
            if alternate.installed {
                if settings.installed {
                    return Err(Issue::Conflict("Both OpenCode configuration files have an oxinfer MCP entry"));
                }
                self.path = Some(other);
                return Ok(alternate);
            }
        }
        Ok(settings)
    }

    fn write(&self, url: &str, settings: Settings) -> Result<Option<PathBuf>, Issue> {
        let path = self.path.as_ref().ok_or(EDIT)?;
        let Settings {
            original,
            mut doc,
            installed,
        } = settings;
        let mut text = std::borrow::Cow::Borrowed(original.as_deref().unwrap_or_default());
        if doc.root.is_none() {
            if !text.is_empty() && !text.ends_with('\n') {
                text.to_mut().push('\n');
            }
            text.to_mut().push_str("{}\n");
            doc = jsonc::parse(&text).map_err(|_| EDIT)?;
        }
        let edits = if installed {
            jsonc::remove(&text, &doc, &self.key()).map_err(|_| EDIT)?.ok_or(EDIT)?
        } else {
            vec![jsonc::set(&text, &doc, &self.key(), &self.entry(url)).map_err(|_| EDIT)?]
        };
        let new = jsonc::apply(&text, edits);
        if self.inspect(&new, url)?.1 == installed {
            return Err(EDIT);
        }
        if read(path)? != original {
            return Err(Issue::Conflict("The client settings changed. Refresh and retry"));
        }
        if original.is_none() {
            fs::create_dir_all(path.parent().ok_or(EDIT)?)
                .map_err(|_| Issue::Error("Cannot create the client's configuration directory"))?;
        }
        save(path, original.is_some(), &new).map_err(|_| Issue::Error("Cannot back up or replace the client settings"))
    }
}

fn configure(url: &str, mut clients: [Client; 4], change: Option<Change>) -> ApiResult<Value> {
    let mut result = json!({"url":url});
    if let Some(change) = change {
        let install = match change.action.as_str() {
            "install" => true,
            "remove" => false,
            _ => return Err(ApiError::bad("expected action install or remove")),
        };
        let client = clients
            .iter_mut()
            .find(|c| c.id == change.client)
            .ok_or_else(|| ApiError::bad("unknown MCP client"))?;
        let conflict = |e: Issue| ApiError::new(409, e.message());
        let settings = client.load(url).map_err(conflict)?;
        let changed = settings.installed != install;
        let backup = if changed {
            client.write(url, settings).map_err(conflict)?
        } else {
            None
        };
        result["client"] = json!(client.id);
        result["changed"] = json!(changed);
        result["backup"] = json!(backup.map(|p| p.display().to_string()));
        client.detected |= changed;
    }
    let mut list = Vec::new();
    for mut client in clients {
        let status = client.load(url);
        let mut item = json!({
            "id": client.id,
            "name": client.name,
            "path": client.path.as_deref().map(|p| p.display().to_string()).unwrap_or_default(),
            "detected": client.detected,
        });
        item["state"] = match status {
            Ok(settings) => json!(if settings.installed { "installed" } else { "absent" }),
            Err(e) => {
                item["error"] = json!(e.message());
                json!(if matches!(e, Issue::Conflict(_)) { "conflict" } else { "error" })
            }
        };
        list.push(item);
    }
    result["clients"] = Value::Array(list);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{KeyRole, ServerOptions};
    use crate::testdir::TestDir;

    const URL: &str = "http://127.0.0.1:7311/mcp";

    fn setup(home: &Path) -> [Client; 4] {
        clients(Some(home.to_owned()), Some(home.join("opencode")), None)
    }

    fn change(home: &Path, client: &str, action: &str) -> ApiResult<Value> {
        let body = json!({"client":client, "action":action});
        configure(URL, setup(home), Some(parse_change(body.to_string().as_bytes())?))
    }

    #[test]
    fn client_files_and_idempotence() {
        let dir = TestDir::new("web-mcp-clients");
        let status = configure(URL, setup(&dir), None).unwrap();
        assert!(status["clients"].as_array().unwrap().iter().all(|c| c["detected"] == false));
        for (i, (client, file, expected)) in [
            (
                "opencode",
                "opencode/opencode.json",
                json!({"mcp":{"oxinfer":{"type":"remote","url":URL,"enabled":true}}}),
            ),
            (
                "claude",
                ".claude.json",
                json!({"mcpServers":{"oxinfer":{"type":"http","url":URL}}}),
            ),
            ("cursor", ".cursor/mcp.json", json!({"mcpServers":{"oxinfer":{"url":URL}}})),
            ("gemini", ".gemini/settings.json", json!({"mcpServers":{"oxinfer":{"httpUrl":URL}}})),
        ]
        .into_iter()
        .enumerate()
        {
            let path = dir.join(file);
            let none = change(&dir, client, "remove").unwrap();
            assert_eq!(none["changed"], false);
            assert!(!path.exists());
            let added = change(&dir, client, "install").unwrap();
            assert_eq!(added["clients"][i]["state"], "installed");
            assert_eq!(added["clients"][i]["detected"], true);
            assert_eq!(added["changed"], true);
            assert!(added["backup"].is_null());
            let bytes = fs::read(&path).unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), expected);
            let again = change(&dir, client, "install").unwrap();
            assert_eq!(again["changed"], false);
            assert!(again["backup"].is_null());
            let removed = change(&dir, client, "remove").unwrap();
            assert_eq!(removed["clients"][i]["state"], "absent");
            assert_eq!(fs::read(removed["backup"].as_str().unwrap()).unwrap(), bytes);
            assert_eq!(change(&dir, client, "remove").unwrap()["changed"], false);
        }
        let override_dir = dir.join("claude-config");
        let c = clients(None, None, Some(override_dir.clone()));
        assert_eq!(c[1].path, Some(override_dir.join(".claude.json")));
        assert!(clients(None, None, Some(PathBuf::from("relative")))[1].path.is_none());
    }

    #[test]
    fn preserve_settings_and_respect_both_opencode_files() {
        let dir = TestDir::new("web-mcp-jsonc");
        let code = dir.join("opencode");
        fs::create_dir(&code).unwrap();
        let path = code.join("opencode.jsonc");
        let other = code.join("opencode.json");
        let provider = r#"{"provider":{"oxinfer": {"apiKey":"sensitive"}}}"#;
        let before = "// retain\n{\n  \"mcp\": { \"mytool\": { \"url\": \"somewhere\" }, },\n}\n";
        fs::write(&path, before).unwrap();
        fs::write(&other, provider).unwrap();
        let added = change(&dir, "opencode", "install").unwrap();
        assert!(!added.to_string().contains("sensitive"));
        assert_eq!(fs::read_to_string(added["backup"].as_str().unwrap()).unwrap(), before);
        assert_eq!(fs::read_to_string(&other).unwrap(), provider);
        let entry = fs::read_to_string(&path).unwrap();
        assert!(entry.starts_with("// retain"));
        assert!(entry.contains(r#""mytool": { "url": "somewhere" }"#));
        fs::write(&other, &entry).unwrap();
        assert_eq!(change(&dir, "opencode", "remove").unwrap_err().status, 409);
        fs::write(&path, provider).unwrap();
        let status = configure(URL, setup(&dir), None).unwrap();
        assert_eq!(status["clients"][0]["path"], other.display().to_string());
        change(&dir, "opencode", "remove").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), provider);
        let text = fs::read_to_string(&other).unwrap();
        assert!(text.contains("// retain") && text.contains("mytool") && !text.contains("oxinfer"));
    }

    #[test]
    fn never_write_over_a_conflict_or_damaged_settings() {
        let dir = TestDir::new("web-mcp-conflicts");
        let file = dir.join(".cursor/mcp.json");
        fs::create_dir(file.parent().unwrap()).unwrap();
        for text in [
            r#"{"key":"secret-in-file",broken}"#.into(),
            r#"[]"#.into(),
            r#"{"mcpServers":false}"#.into(),
            r#"{"mcpServers":{"oxinfer":{"url":"different"}}}"#.into(),
            r#"{"mcpServers":{},"mcpServers":{}}"#.into(),
            r#"{"mcpServers":{"oxinfer":null,"oxinfer":{"url":"URL"}}}"#.replace("URL", URL),
            r#"{"mcpServers":{"oxinfer":{"url":"other","url":"URL"}}}"#.replace("URL", URL),
            r#"{"mcpServers":{"oxinfer":{/* keep */"url":"URL"}}}"#.replace("URL", URL),
            json!({"mcpServers":{"oxinfer":{"url":URL,"headers":{"Authorization":"secret-in-file"}}}}).to_string(),
        ] {
            fs::write(&file, &text).unwrap();
            let status = configure(URL, setup(&dir), None).unwrap();
            assert!(matches!(status["clients"][2]["state"].as_str(), Some("conflict" | "error")));
            assert!(!status.to_string().contains("secret-in-file"));
            for action in ["install", "remove"] {
                let err = change(&dir, "cursor", action).unwrap_err();
                assert_eq!(err.status, 409);
                assert!(!err.message.contains("secret-in-file"));
                assert_eq!(fs::read_to_string(&file).unwrap(), text);
            }
        }
        fs::write(&file, "{}").unwrap();
        let mut cursor = setup(&dir).into_iter().nth(2).unwrap();
        let old = cursor.load(URL).unwrap();
        fs::write(&file, r#"{"other":1}"#).unwrap();
        assert!(cursor.write(URL, old).is_err());
        assert_eq!(fs::read_to_string(file).unwrap(), r#"{"other":1}"#);
    }

    #[test]
    fn strict_fields_only() {
        let dir = TestDir::new("web-mcp-fields");
        for field in ["url", "key", "headers", "path", "command"] {
            let body = json!({"client":"claude","action":"install",(field):"untrusted"});
            assert!(parse_change(body.to_string().as_bytes()).is_err());
        }
        assert!(parse_change(br#"{"client":"claude","client":"cursor","action":"install"}"#).is_err());
        assert!(parse_change(br#"{"client":"cursor","action":{"install":null}}"#).is_err());
        assert!(parse_change(br#"["cursor","install"]"#).is_err());
        assert_eq!(change(&dir, "../anything", "install").unwrap_err().status, 400);
        assert_eq!(change(&dir, "claude", "update").unwrap_err().status, 400);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    }

    #[test]
    fn only_direct_loopback_admins_even_with_a_key() {
        let dir = TestDir::new("web-mcp-access");
        let opts = ServerOptions::from_pairs(&format!(
            "listen=0.0.0.0:7311;web=1;api_key=boot;learn_dir=none;update_check=0;log=0;cache_dir={0}/cache;keys_dir={0}/keys",
            dir.path().display()
        ))
        .unwrap();
        let api = Api::new(opts).unwrap();
        let user = api.add_key(Some("alice"), KeyRole::User).unwrap();
        // Invalid body even if a gate fails. No test reads or modifies a real client file.
        let local = || {
            let mut req = ApiRequest::new("POST", "/api/web/mcp", Some("application/json"), b"{}".to_vec());
            req.host = Some("localhost:9876".into());
            req.peer = Some("127.0.0.1:7777".into());
            req.authorization = Some("Bearer boot".into());
            req
        };
        assert_eq!(url(&api, &local(), Access::Admin).unwrap(), URL);
        assert_eq!(loopback("[::]:70".parse().unwrap()).unwrap().to_string(), "[::1]:70");
        assert!(loopback("192.0.2.1:70".parse().unwrap()).is_none());
        assert!(loopback("127.0.0.1:0".parse().unwrap()).is_none());
        let denied = |req: &ApiRequest| {
            assert_eq!(api.handle(req).collect().status, 403);
        };
        let mut req = local();
        req.authorization = Some(format!("Bearer {user}"));
        denied(&req);
        for host in [None, Some("example.org"), Some("[::1]@example.org"), Some("127.0.0.1:bad")] {
            let mut req = local();
            req.host = host.map(str::to_owned);
            denied(&req);
        }
        let mut req = local();
        req.peer = Some("192.0.2.9:8999".into());
        denied(&req);
        let mut req = local();
        req.proxied = true;
        denied(&req);
        let mut req = local();
        req.forwarded = Some("other".into());
        denied(&req);
        let mut req = local();
        req.cluster = Some("node".into());
        denied(&req);
        let mut req = local();
        req.hops = 1;
        denied(&req);
        let mut req = local();
        req.origin = Some("https://example.org".into());
        denied(&req);
    }
}
