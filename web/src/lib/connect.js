// Shell arguments are separate from client-specific interpolation. Keep keys out
// of the clipboard and of persisted configuration, even when the UI shows one.
export const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";

function mcp(client, url, needsKey) {
  const endpoint = quote(url);
  if (client === 'claude') {
    return `claude mcp add --scope user --transport http oxinfer ${endpoint}` +
      (needsKey ? " --header 'Authorization: Bearer ${OXINFER_API_KEY}'" : '');
  }
  if (client === 'codex') {
    return `codex mcp add oxinfer --url ${endpoint}` + (needsKey ? ' --bearer-token-env-var OXINFER_API_KEY' : '');
  }
  if (client === 'opencode') {
    return `opencode mcp add oxinfer --url ${endpoint}` + (needsKey ? " --header 'Authorization=Bearer {env:OXINFER_API_KEY}'" : '');
  }
  return '';
}

// Only copy the metadata fields emitted by the model catalog. In particular,
// never copy provider options, custom headers or credentials from an entry.
function metadata(model, entry) {
  const out = { name: typeof entry?.name === 'string' ? entry.name : `${model} (oxinfer)` };
  for (const key of ['reasoning', 'tool_call', 'attachment', 'temperature']) {
    if (typeof entry?.[key] === 'boolean') out[key] = entry[key];
  }
  for (const key of ['input', 'output']) {
    const list = entry?.modalities?.[key];
    if (Array.isArray(list) && list.every((v) => typeof v === 'string')) (out.modalities ??= {})[key] = list;
  }
  for (const key of ['context', 'output']) {
    const n = entry?.limit?.[key];
    if (Number.isSafeInteger(n) && n > 0) (out.limit ??= {})[key] = n;
  }
  return out;
}

// OpenCode may have created a plain JSON file named opencode.jsonc when
// registering an MCP server. Stop before writing if parsing would lose data.
// Supply the new provider as JSON in argv, never as executable Python.
const install = String.raw`import os,sys,json,tempfile,fcntl
from pathlib import Path
d=Path(os.getenv("XDG_CONFIG_HOME",""))
d=(d if d.is_absolute() else Path.home()/".config")/"opencode"
os.umask(0o077)
d.mkdir(parents=True,exist_ok=True)
fcntl.flock(os.open(d,os.O_RDONLY),fcntl.LOCK_EX)
def stop():
    sys.exit("OpenCode conflict or unsupported JSONC. Merge manually.")
def unique(items):
    if len(dict(items))!=len(items): stop()
    return dict(items)
def merge(a,b):
    if not isinstance(a,dict): stop()
    for k,v in b.items():
        if k not in a: a[k]=v
        elif isinstance(v,dict): merge(a[k],v)
        elif type(a[k])!=type(v) or (k!="name" and a[k]!=v): stop()
provider=json.loads(sys.argv[1])
p=d/"opencode.json"
c=d/"opencode.jsonc"
if p.is_symlink() or c.is_symlink(): stop()
if not p.exists() and c.exists(): p=c
old=p.read_bytes() if p.exists() else None
try:
    if p!=c and c.exists():
        other=json.loads(c.read_bytes(),object_pairs_hook=unique)
        if any("oxinfer" in other.get(k,{}) for k in ("provider","providers")): stop()
    cfg=json.loads(old,object_pairs_hook=unique) if old is not None else {}
    if "oxinfer" in cfg.get("providers",{}): stop()
    existing=cfg.get("provider",{}).get("oxinfer")
    if existing and existing.get("options",{}).get("baseURL")!=provider["options"]["baseURL"]: stop()
    before=json.dumps(cfg)
    merge(cfg,{"provider":{"oxinfer":provider}})
    if before==json.dumps(cfg): sys.exit()
    data=(json.dumps(cfg,indent=2,allow_nan=False)+"\n").encode()
except (ValueError,AttributeError,TypeError): stop()
def save(data,suffix):
    with tempfile.NamedTemporaryFile(dir=d,prefix=p.name+".",suffix=suffix,delete=False) as f:
        f.write(data)
        return f.name
if (p.read_bytes() if p.exists() else None)!=old: stop()
if old is not None: save(old,".bak")
os.replace(save(data,".tmp"),p)`;

export function setupCommand({ client, mode, origin, model, entry, needsKey, session = false }) {
  const u = new URL(origin);
  if (!['http:', 'https:'].includes(u.protocol) || u.username || u.password || u.search || u.hash || u.pathname !== '/') {
    throw new TypeError('Expected an HTTP or HTTPS origin');
  }
  if (mode === 'mcp') return mcp(client, `${u.origin}/mcp`, needsKey);
  if (mode !== 'model' || !model || model.includes('\0')) return '';
  const base = `${u.origin}/v1`;
  if (client === 'claude') {
    const token = needsKey ? '"${OXINFER_API_KEY:?Set OXINFER_API_KEY first}"' : 'oxinfer';
    return `(
m=${quote(model)}
export ANTHROPIC_BASE_URL=${quote(u.origin)} ANTHROPIC_AUTH_TOKEN=${token} ANTHROPIC_API_KEY=
export ANTHROPIC_MODEL="$m" ANTHROPIC_SMALL_FAST_MODEL="$m"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$m" ANTHROPIC_DEFAULT_SONNET_MODEL="$m" ANTHROPIC_DEFAULT_OPUS_MODEL="$m"
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude
)`;
  }
  if (client === 'codex') {
    const auth = needsKey ? ', env_key="OXINFER_API_KEY"' : '';
    const provider = `model_providers.oxinfer={name="oxinfer", base_url=${JSON.stringify(base)}, wire_api="responses"${auth}}`;
    return `codex -c 'model_provider="oxinfer"' -c ${quote(provider)} --model=${quote(model)}`;
  }
  if (client === 'opencode') {
    const options = { baseURL: base };
    if (needsKey) options.apiKey = '{env:OXINFER_API_KEY}';
    const provider = { npm: '@ai-sdk/openai-compatible', name: 'oxinfer (local)', options, models: { [model]: metadata(model, entry) } };
    if (session) {
      const config = JSON.stringify({ provider: { oxinfer: provider } });
      return `OPENCODE_CONFIG_CONTENT=${quote(config)} opencode --model=${quote('oxinfer/' + model)}`;
    }
    return `python3 -I -c ${quote(install)} ${quote(JSON.stringify(provider))}`;
  }
  return '';
}
