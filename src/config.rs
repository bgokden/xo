//! User configuration from ~/.config/xo/config.toml. See docs/DESIGN.md.
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Deserializer};
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::OnceLock;

/// User-level only on purpose: a cloned repository must not be able to
/// change the backend or approve its own commands.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub backend: String,
    pub model: Option<String>,
    /// Context size requested from local models.
    pub num_ctx: usize,
    /// Upper limit for hosted models, which rarely need to save memory.
    pub hosted_ctx: usize,
    pub think: bool,
    pub max_steps: usize,
    /// Permission keys to approve without asking, e.g. "edit", "write", "bash:cargo".
    pub auto_approve: Vec<String>,
    pub disabled_tools: Vec<String>,
    /// Keep notes between sessions and show them to the agents.
    pub notes: bool,
    pub memory: MemoryConfig,
    /// Steps to work on at once. When unset: 1 with a local server, which
    /// normally handles one request at a time, and 4 with hosted ones.
    pub max_workers: Option<usize>,
    /// Commands that check a file after a change, by extension. `{file}` is the path.
    pub check: HashMap<String, String>,
    pub models: ModelsConfig,
    /// Named servers. `ollama` always exists and can be overridden here.
    pub backends: BTreeMap<String, Backend>,
}

/// Sizes of the rolling memory. All of them are upper bounds that shrink to fit
/// a small context, so no combination of settings can overflow the model.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    /// Tokens of recent conversation kept verbatim.
    pub window: usize,
    /// Messages always kept verbatim, even when they exceed `window`.
    pub keep_last: usize,
    /// Tokens the running summary may use.
    pub summary: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self { window: 12_000, keep_last: 4, summary: 2_000 }
    }
}

impl MemoryConfig {
    /// Large values shrink to fit, but with too little an agent forgets what it is doing.
    pub fn check(&self) -> Result<()> {
        for (name, value, min) in
            [("window", self.window, 1000), ("keep_last", self.keep_last, 1), ("summary", self.summary, 100)]
        {
            if value < min {
                bail!("memory: {name} must be at least {min}");
            }
        }
        Ok(())
    }
}

/// Models for each role, as `backend/model`: one, or a list to try in order.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelsConfig {
    /// For every role without its own list.
    #[serde(deserialize_with = "one_or_many")]
    pub main: Vec<String>,
    /// Talks to the user.
    #[serde(deserialize_with = "one_or_many")]
    pub interface: Vec<String>,
    /// Plans and handles problems.
    #[serde(deserialize_with = "one_or_many")]
    pub manager: Vec<String>,
    /// Carries out steps.
    #[serde(deserialize_with = "one_or_many")]
    pub worker: Vec<String>,
    /// Gets small steps first; `worker` takes over if it struggles.
    #[serde(deserialize_with = "one_or_many")]
    pub light: Vec<String>,
    /// Compares finished work with the user's words. `worker` stands in for it.
    #[serde(deserialize_with = "one_or_many")]
    pub reviewer: Vec<String>,
    /// Folds old messages into the summary.
    #[serde(deserialize_with = "one_or_many")]
    pub summary: Vec<String>,
}

fn one_or_many<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Either {
        One(String),
        Many(Vec<String>),
    }
    Ok(match Either::deserialize(d)? {
        Either::One(s) => vec![s],
        Either::Many(v) => v,
    })
}

/// The protocol a backend speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Ollama,
    /// OpenAI-compatible chat completions.
    OpenAi,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Backend {
    pub kind: Kind,
    pub url: String,
    /// Name of the environment variable holding the API key. Keys themselves
    /// never go in the config file.
    pub api_key_env: Option<String>,
    /// More fields for every request to an OpenAI-compatible server.
    #[serde(default)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            backend: "ollama".into(),
            model: None,
            num_ctx: 32768,
            think: true,
            max_steps: 60,
            auto_approve: vec![],
            disabled_tools: vec![],
            notes: true,
            memory: MemoryConfig::default(),
            max_workers: None,
            check: HashMap::new(),
            models: ModelsConfig::default(),
            hosted_ctx: 128_000,
            backends: BTreeMap::new(),
        }
    }
}

impl Config {
    pub fn backend(&self, name: &str) -> Result<Backend> {
        if let Some(b) = self.backends.get(name) {
            return Ok(b.clone());
        }
        if name == "ollama" {
            let host = std::env::var("OLLAMA_HOST").ok();
            return Ok(Backend {
                kind: Kind::Ollama,
                url: ollama_url(host.as_deref()),
                api_key_env: None,
                extra: Default::default(),
            });
        }
        bail!("unknown backend `{name}`; define it under [backends.{name}] in the config")
    }
}

impl Backend {
    /// Whether requests stay on this machine or the local network.
    pub fn is_local(&self) -> bool {
        let Ok(url) = reqwest::Url::parse(&self.url) else { return false };
        let Some(host) = url.host_str() else { return false };
        match host.trim_matches(['[', ']']).parse::<IpAddr>() {
            Ok(IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified(),
            Ok(IpAddr::V6(ip)) => ip.is_loopback() || ip.is_unique_local() || ip.is_unspecified(),
            Err(_) => !host.contains('.') || host.ends_with(".local"),
        }
    }

    pub fn api_key(&self) -> Result<Option<String>> {
        let Some(var) = &self.api_key_env else { return Ok(None) };
        let key = std::env::var(var).ok().filter(|k| !k.is_empty());
        Ok(Some(key.with_context(|| format!("the environment variable {var} is not set"))?))
    }
}

/// OLLAMA_HOST is also the server's bind address, so it may lack a scheme or
/// port, or be the 0.0.0.0 wildcard.
fn ollama_url(host: Option<&str>) -> String {
    let host = host.map(str::trim).filter(|h| !h.is_empty()).unwrap_or("127.0.0.1:11434");
    if host.contains("://") {
        return host.to_string();
    }
    let host = host.replace("0.0.0.0", "127.0.0.1");
    // An IPv6 address needs brackets next to a port.
    if let Ok(address) = host.trim_matches(['[', ']']).parse::<std::net::Ipv6Addr>() {
        let address = if address.is_unspecified() { std::net::Ipv6Addr::LOCALHOST } else { address };
        return format!("http://[{address}]:11434");
    }
    let host = host.replace("[::]:", "[::1]:");
    if host.contains(':') { format!("http://{host}") } else { format!("http://{host}:11434") }
}

pub fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into()))
}

fn xdg(var: &str, fallback: &str) -> PathBuf {
    let base = std::env::var_os(var).filter(|v| !v.is_empty()).map(PathBuf::from);
    base.unwrap_or_else(|| home().join(fallback)).join("xo")
}

pub fn config_dir() -> PathBuf {
    xdg("XDG_CONFIG_HOME", ".config")
}

pub fn data_dir() -> PathBuf {
    xdg("XDG_DATA_HOME", ".local/share")
}

pub fn load() -> Result<Config> {
    let path = config_dir().join("config.toml");
    let cfg: Config = match std::fs::read_to_string(&path) {
        Ok(s) => toml::from_str(&s).with_context(|| format!("in {}", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Config::default(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    cfg.memory.check().with_context(|| format!("in {}", path.display()))?;
    let _ = KEY_VARIABLES.set(cfg.backends.values().filter_map(|b| b.api_key_env.clone()).collect());
    Ok(cfg)
}

/// The environment variables that hold API keys, for the whole process.
static KEY_VARIABLES: OnceLock<Vec<String>> = OnceLock::new();

/// Start a program for a model without the API keys in its environment.
pub fn hide_keys(command: &mut tokio::process::Command) {
    KEY_VARIABLES.get().into_iter().flatten().for_each(|name| {
        command.env_remove(name);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_ollama_host() {
        assert_eq!(ollama_url(None), "http://127.0.0.1:11434");
        assert_eq!(ollama_url(Some("0.0.0.0")), "http://127.0.0.1:11434");
        assert_eq!(ollama_url(Some("box:9000")), "http://box:9000");
        assert_eq!(ollama_url(Some("https://o.example")), "https://o.example");
        assert_eq!(ollama_url(Some("::1")), "http://[::1]:11434");
        assert_eq!(ollama_url(Some("[::]")), "http://[::1]:11434");
        assert_eq!(ollama_url(Some("[::]:9000")), "http://[::1]:9000");
        assert_eq!(ollama_url(Some("[fe80::2]:9000")), "http://[fe80::2]:9000");
    }

    #[test]
    fn rejects_typos_and_fills_defaults() {
        assert!(toml::from_str::<Config>("modle = 'x'").is_err());
        let c: Config = toml::from_str(
            "model = 'x'\n[backends.router]\nkind = 'openai'\nurl = 'http://y'\napi_key_env = 'XO_TEST_UNSET'",
        )
        .unwrap();
        assert_eq!(c.backend, "ollama");
        assert_eq!(c.backend("ollama").unwrap().kind, Kind::Ollama);
        let b = c.backend("router").unwrap();
        assert_eq!(b.kind, Kind::OpenAi);
        assert!(b.api_key().unwrap_err().to_string().contains("XO_TEST_UNSET"));
        assert!(c.backend("nope").is_err());
    }

    #[test]
    fn knows_which_servers_are_local() {
        let local = |url: &str| {
            Backend { kind: Kind::OpenAi, url: url.into(), api_key_env: None, extra: Default::default() }.is_local()
        };
        for u in [
            "http://localhost:1/v1",
            "http://127.0.0.1",
            "http://192.168.1.5:11434",
            "http://box:9",
            "http://[::1]:1",
            "http://mac.local",
        ] {
            assert!(local(u), "{u}");
        }
        for u in ["https://openrouter.ai/api/v1", "http://8.8.8.8", "https://127.0.0.1.evil.com", "junk"] {
            assert!(!local(u), "{u}");
        }
    }
}
