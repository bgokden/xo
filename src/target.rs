//! A `Target` is a place a request can be sent: a backend plus a model and its limits.
use crate::config::Config;
use crate::provider::{self, ModelInfo, Provider};
use anyhow::{Context, Result, bail};
use std::sync::Arc;

pub const MIN_CTX: usize = 4096;

/// A model as named in the config, before its backend has been contacted.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Candidate {
    pub backend: String,
    /// None picks an installed model; only possible on local Ollama.
    pub model: Option<String>,
}

impl std::fmt::Display for Candidate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.backend, self.model.as_deref().unwrap_or("(automatic)"))
    }
}

impl Candidate {
    /// Parse `backend/model`. The model itself may contain slashes.
    pub fn parse(cfg: &Config, s: &str) -> Result<Self> {
        let (backend, model) = s
            .split_once('/')
            .filter(|(b, m)| !b.is_empty() && !m.is_empty())
            .with_context(|| format!("`{s}` should look like backend/model"))?;
        cfg.backend(backend)?;
        Ok(Self { backend: backend.into(), model: Some(model.into()) })
    }

    /// Whether using it sends the conversation to someone else.
    pub fn is_hosted(&self, cfg: &Config) -> bool {
        !cfg.backend(&self.backend).is_ok_and(|b| b.is_local()) || self.model.as_deref().is_some_and(is_cloud_model)
    }
}

/// A local Ollama forwards these models to Ollama's servers.
fn is_cloud_model(name: &str) -> bool {
    name.ends_with("-cloud") || name.ends_with(":cloud")
}

#[derive(Clone)]
pub struct Target {
    pub provider: Arc<dyn Provider>,
    pub backend: String,
    pub model: String,
    pub num_ctx: usize,
    /// None when the model has no thinking support.
    pub think: Option<bool>,
}

impl Target {
    pub fn label(&self) -> String {
        format!("{}/{}", self.backend, self.model)
    }

    /// Contact the backend and look up the model's abilities.
    pub async fn resolve(cfg: &Config, c: &Candidate) -> Result<Self> {
        let hosted = c.is_hosted(cfg);
        let provider = provider::build(cfg, &c.backend)?;
        let info = choose(&*provider, c.model.as_deref()).await?;
        let want = if hosted { cfg.hosted_ctx } else { cfg.num_ctx };
        Ok(Self {
            provider,
            backend: c.backend.clone(),
            model: info.name,
            num_ctx: want.min(info.context.unwrap_or(usize::MAX)).max(MIN_CTX),
            think: info.thinking.then_some(cfg.think),
        })
    }
}

pub fn usable(m: &ModelInfo) -> bool {
    m.tools != Some(false)
}

/// The largest tool-capable model whose weights fit in half of RAM.
fn largest_fitting(models: &[ModelInfo], ram: u64) -> Option<&ModelInfo> {
    let local = models.iter().filter(|m| usable(m) && !is_cloud_model(&m.name));
    local.filter(|m| m.size <= ram / 2).max_by_key(|m| m.size)
}

async fn choose(p: &dyn Provider, wanted: Option<&str>) -> Result<ModelInfo> {
    let Some(w) = wanted else {
        if !p.is_local_install() {
            bail!("this backend needs an explicit model; pass --model or set it in the config");
        }
        return largest_fitting(&p.models().await?, ram_bytes().unwrap_or(16 << 30)).cloned().context(
            "no installed model supports tools and fits in memory; try `ollama pull qwen3:8b`, or pass --model",
        );
    };
    let models = match p.models().await {
        Ok(m) => m,
        // Not every OpenAI-compatible server lists its models, so trust the name.
        Err(_) if !p.is_local_install() => vec![],
        Err(e) => return Err(e),
    };
    match models.iter().find(|m| m.name == w || m.name.strip_suffix(":latest") == Some(w)) {
        Some(m) if !usable(m) => bail!("{w} does not support tool calling"),
        Some(m) => Ok(m.clone()),
        None if p.is_local_install() => bail!("{w} is not installed; try `ollama pull {w}`"),
        None => Ok(ModelInfo { name: w.into(), ..Default::default() }),
    }
}

fn ram_bytes() -> Option<u64> {
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()?;
        return String::from_utf8(out.stdout).ok()?.trim().parse().ok();
    }
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = info.lines().find(|l| l.starts_with("MemTotal"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_largest_that_fits() {
        let m =
            |name: &str, size, tools| ModelInfo { name: name.into(), size, tools: Some(tools), ..Default::default() };
        let all =
            [m("big:cloud", 50, true), m("a", 5, true), m("huge", 90, true), m("notools", 40, false), m("b", 9, true)];
        assert_eq!(largest_fitting(&all, 100).unwrap().name, "b");
        assert!(largest_fitting(&all[2..4], 100).is_none());
    }

    #[test]
    fn candidates_know_where_they_run() {
        let cfg: Config = toml::from_str("[backends.far]\nkind = 'openai'\nurl = 'https://far.example/v1'").unwrap();
        let hosted = |s: &str| Candidate::parse(&cfg, s).unwrap().is_hosted(&cfg);
        assert!(hosted("far/org/model") && hosted("ollama/big:120b-cloud") && !hosted("ollama/qwen3:8b"));
        assert_eq!(Candidate::parse(&cfg, "far/org/model").unwrap().model.unwrap(), "org/model");
        assert!(Candidate::parse(&cfg, "model").is_err() && Candidate::parse(&cfg, "nope/x").is_err());
    }
}
