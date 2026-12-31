//! Built-in tools. To add one, implement `Tool` and list it in `all`.
mod check;
mod clone;
mod fs;
mod git;
mod sandbox;
mod search;
mod shell;
mod web;

pub use check::Checks;
pub use fs::read_text;
pub use sandbox::available as has_sandbox;
pub use search::{project_files, project_files_and_links};
pub use shell::{covers, end_all, exec, with_ending};
pub use web::Links;

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

#[derive(Clone)]
pub struct Ctx {
    /// Canonical project root.
    pub cwd: PathBuf,
    /// Byte budget for a single tool result.
    pub max_output: usize,
    /// Holds the full text of oversized prompts. The model may read it freely.
    pub spill: PathBuf,
    /// Holds downloaded repositories. The model may read them freely.
    pub repos: PathBuf,
    /// Asked before a file is changed, when others may be changing files too.
    pub claim: Option<Claim>,
    /// Files as this agent last saw them.
    pub seen: Seen,
    /// Web addresses from the user or a search, shared by all agents.
    pub links: Arc<Links>,
    /// Checks files after changes, for all agents.
    pub checks: Arc<Checks>,
    /// Called with a file that was read or changed. Returns what is known about it.
    pub about: Option<About>,
}

pub type About = Arc<dyn Fn(&str) -> String + Send + Sync>;

/// Reserves a file for an agent, or says why that is not possible.
pub type Claim = Arc<dyn Fn(&Path) -> Result<()> + Send + Sync>;

/// A file as an agent last saw it.
struct Known {
    hash: u64,
    /// The lines it has read of this version, counted from 0.
    lines: Vec<Range<usize>>,
}

#[derive(Clone, Default)]
pub struct Seen(Arc<std::sync::Mutex<std::collections::HashMap<PathBuf, Known>>>);

impl Seen {
    fn hash(text: &str) -> u64 {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut h = DefaultHasher::new();
        text.hash(&mut h);
        h.finish()
    }

    /// The agent has read `lines` of the file, which now contains `text`.
    fn note(&self, path: &Path, text: &str, lines: Range<usize>) {
        let hash = Self::hash(text);
        let mut known = self.0.lock().unwrap();
        match known.get_mut(path).filter(|k| k.hash == hash) {
            Some(k) => k.lines.push(lines),
            None => {
                known.insert(path.into(), Known { hash, lines: vec![lines] });
            }
        }
    }

    fn note_all(&self, path: &Path, text: &str) {
        self.note(path, text, 0..text.lines().count());
    }

    /// The agent changed the file from `old` to `new`. If it had not read all of
    /// it, line numbers have moved, so it starts over.
    fn note_edit(&self, path: &Path, old: &str, new: &str) {
        if !self.is_current(path, old) {
            return; // It still has to hear about the change that someone else made.
        }
        match self.unread(path, old) {
            None => self.note_all(path, new),
            Some(_) => self.note(path, new, 0..0),
        }
    }

    /// The agent did not get to see what it read last.
    pub fn forget_lines(&self, path: &Path) {
        if let Some(k) = self.0.lock().unwrap().get_mut(path) {
            k.lines.clear();
        }
    }

    fn knows(&self, path: &Path) -> bool {
        self.0.lock().unwrap().contains_key(path)
    }

    /// The first line of `text`, counted from 0, that the agent has not read.
    fn unread(&self, path: &Path, text: &str) -> Option<usize> {
        let mut lines = self.0.lock().unwrap().get(path).map_or(vec![], |k| k.lines.clone());
        lines.sort_by_key(|r| r.start);
        let next = lines.iter().fold(0, |next, r| if r.start <= next { next.max(r.end) } else { next });
        (next < text.lines().count()).then_some(next)
    }

    /// Files that are not as the agent last saw them. Each change is reported once.
    pub fn outdated(&self) -> Vec<PathBuf> {
        let mut known = self.0.lock().unwrap();
        let mut found = Vec::new();
        known.retain(|path, k| {
            let now = std::fs::read(path).ok().map(|b| Self::hash(&String::from_utf8_lossy(&b)));
            if now == Some(k.hash) {
                return true;
            }
            found.push(path.clone());
            // A deleted file is not known any more.
            now.is_some_and(|hash| {
                *k = Known { hash, lines: vec![] };
                true
            })
        });
        found.sort();
        found
    }

    /// Whether `text` is what the agent knows, if it knows the file at all.
    fn is_current(&self, path: &Path, text: &str) -> bool {
        self.0.lock().unwrap().get(path).is_none_or(|k| k.hash == Self::hash(text))
    }
}

pub enum Access {
    Free,
    /// Needs approval. `key` is what an "always" answer remembers.
    Ask {
        key: String,
        preview: String,
    },
}

/// How a command ended.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Status {
    #[default]
    Fine,
    Failed,
    /// It does not exist or is not a program.
    Unusable,
}

/// What a tool says, and how the command ended if it ran one.
#[derive(Debug)]
pub struct Output {
    pub text: String,
    pub status: Status,
}

/// The outcome of a confined run.
pub enum Confined {
    Done(Output),
    /// It failed, probably because of what it was not allowed to do.
    Blocked(String),
}

/// A question whose answer is JSON of a fixed shape. Unlike a tool call, the
/// backend can enforce that shape while the model writes.
pub struct Form {
    pub ask: String,
    pub schema: Value,
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    /// JSON schema `properties`, and the names of the required ones.
    fn params(&self) -> (Value, &'static [&'static str]);
    /// Whether it can never change anything, so that every agent may use it.
    fn read_only(&self) -> bool {
        false
    }
    /// For arguments too intricate for an ordinary call: how to ask for them
    /// separately. They replace whatever the call contained.
    fn form(&self) -> Option<Form> {
        None
    }
    /// A question about valid arguments that can reveal what code cannot check.
    fn review(&self, _args: &Value) -> Option<Form> {
        None
    }
    /// The problem that the answer to `review` reveals, if any.
    fn verdict(&self, _args: &Value, _answer: &Value) -> Option<String> {
        None
    }
    /// Whether the agent has nothing left to do after a successful call.
    fn ends_turn(&self) -> bool {
        false
    }
    /// Validate the call and decide whether it needs approval. An error is
    /// returned to the model and the tool does not run.
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access>;
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String>;
    /// Like `run`, for a tool that runs commands and knows how they ended.
    async fn run_with_status(&self, args: &Value, ctx: &Ctx) -> Result<Output> {
        Ok(Output { text: self.run(args, ctx).await?, status: Status::Fine })
    }
    /// Run where it cannot do harm, so that nobody has to be asked. None if
    /// that is not possible.
    async fn run_confined(&self, _args: &Value, _ctx: &Ctx) -> Option<Result<Confined>> {
        None
    }

    fn definition(&self) -> Value {
        let (properties, required) = self.params();
        json!({"type": "function", "function": {
            "name": self.name(), "description": self.description(),
            "parameters": {"type": "object", "properties": properties, "required": required},
        }})
    }
}

pub fn all() -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(fs::Read),
        Arc::new(fs::Write),
        Arc::new(fs::Edit),
        Arc::new(fs::Ls),
        Arc::new(search::Find),
        Arc::new(search::Grep),
        Arc::new(shell::Bash),
        Arc::new(git::Git),
        Arc::new(web::WebSearch),
        Arc::new(web::WebFetch),
        Arc::new(clone::GitClone),
    ]
}

/// All tools except the ones the user disabled.
pub fn enabled(disabled: &[String]) -> Result<Vec<Arc<dyn Tool>>> {
    let mut tools = all();
    if let Some(bad) = disabled.iter().find(|d| !tools.iter().any(|t| t.name() == d.as_str())) {
        bail!("disabled_tools: unknown tool `{bad}`");
    }
    tools.retain(|t| !disabled.iter().any(|d| d == t.name()));
    Ok(tools)
}

// Argument helpers. Small local models often send numbers and booleans as strings.

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args[key].as_str().filter(|s| !s.is_empty())
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args[key].as_str().ok_or_else(|| anyhow!("missing required string argument `{key}`"))
}

fn opt_usize(args: &Value, key: &str) -> Option<usize> {
    let v = &args[key];
    v.as_u64()
        .map(|n| n as usize)
        .or_else(|| v.as_f64().map(|n| n as usize))
        .or_else(|| v.as_str()?.trim().parse().ok())
}

fn flag(args: &Value, key: &str) -> bool {
    args[key].as_bool().unwrap_or(args[key].as_str() == Some("true"))
}

impl Ctx {
    /// Absolute path with symlinks and `..` resolved, for paths that may not exist yet.
    pub fn resolve(&self, path: &str) -> Result<PathBuf> {
        let path = match path.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => {
                crate::config::home().join(rest.trim_start_matches('/'))
            }
            _ => self.cwd.join(path),
        };
        let mut out = PathBuf::new();
        for c in path.components() {
            match c {
                Component::ParentDir => {
                    out.pop();
                }
                Component::CurDir => {}
                c => {
                    out.push(c);
                    match out.canonicalize() {
                        Ok(real) => out = real,
                        // Writing through a dangling link would land somewhere unchecked.
                        Err(_) if out.is_symlink() => bail!("{} is a broken symlink", out.display()),
                        Err(_) => {}
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn show(&self, path: &Path) -> String {
        match path.strip_prefix(&self.cwd) {
            Ok(p) if p.as_os_str().is_empty() => ".".into(),
            Ok(p) => p.display().to_string(),
            Err(_) => path.display().to_string(),
        }
    }

    /// Save text to a private file and return its path.
    pub fn spill(&self, text: &str) -> Result<PathBuf> {
        use std::io::Write;
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&self.spill)?;
        prune(&self.spill);
        let ns = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
        let path = self.spill.join(format!("{ns}.txt"));
        std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path)?.write_all(text.as_bytes())?;
        Ok(path)
    }

    fn read_access(&self, tool: &str, path: &str) -> Result<Access> {
        let p = self.resolve(path)?;
        // `p` has its symlinks resolved, so the directories need the same.
        let within = |dir: &PathBuf| p.starts_with(dir.canonicalize().as_ref().unwrap_or(dir));
        Ok(if [&self.cwd, &self.spill, &self.repos].into_iter().any(within) {
            Access::Free
        } else {
            Access::Ask { key: format!("outside:{tool}"), preview: format!("{} is outside the project", p.display()) }
        })
    }

    /// Steps that run in parallel must not change the same file.
    fn claim(&self, path: &Path) -> Result<()> {
        self.claim.as_ref().map_or(Ok(()), |claim| claim(path))
    }

    /// Writes outside the project or into .git (hooks run code) never share
    /// the ordinary write/edit approval.
    fn write_key(&self, tool: &str, path: &Path) -> String {
        let in_git = path.components().any(|c| c.as_os_str().eq_ignore_ascii_case(".git"));
        if path.starts_with(&self.cwd) && !in_git { tool.into() } else { format!("outside:{tool}") }
    }
}

/// Texts that were too long to show are deleted after this time. They can contain private things.
const SPILL_EXPIRES: std::time::Duration = std::time::Duration::from_secs(30 * 24 * 3600);

fn prune(spill: &Path) {
    let old = |e: &std::fs::DirEntry| {
        let changed = e.metadata().and_then(|m| m.modified()).ok();
        changed.and_then(|t| t.elapsed().ok()).is_some_and(|age| age > SPILL_EXPIRES)
    };
    for e in std::fs::read_dir(spill).into_iter().flatten().flatten().filter(old) {
        let _ = std::fs::remove_file(e.path());
    }
}

fn floor(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Keep the start of `s`.
pub fn clip_head(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.into();
    }
    format!("{}\n[truncated: showing the first {max} of {} bytes]", &s[..floor(s, max)], s.len())
}

/// Keep the end of `s`, where command errors usually are.
pub fn clip_tail(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.into();
    }
    format!("[truncated: showing the last {max} of {} bytes]\n{}", s.len(), &s[floor(s, s.len() - max)..])
}

/// Keep the start and the end of `s`, in at most about `max` bytes.
pub fn clip_middle(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.into();
    }
    let half = max.saturating_sub(60) / 2;
    let (a, b) = (floor(s, half), floor(s, s.len() - half));
    format!("{}\n[… {} bytes omitted …]\n{}", &s[..a], b - a, &s[b..])
}

/// Deletes a directory when dropped, also when the call is cancelled.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
pub fn test_ctx() -> (tempfile::TempDir, Ctx) {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().canonicalize().unwrap();
    (
        dir,
        Ctx {
            cwd,
            max_output: 10_000,
            spill: PathBuf::from("/nonexistent/spill"),
            repos: PathBuf::from("/nonexistent/repos"),
            claim: None,
            seen: Default::default(),
            links: Default::default(),
            checks: Default::default(),
            about: None,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_texts_are_not_kept_forever() {
        let (_d, mut ctx) = test_ctx();
        ctx.spill = ctx.cwd.join("spill");
        let (old, recent) = (ctx.spill("old").unwrap(), ctx.spill("recent").unwrap());
        let then = std::time::SystemTime::now() - SPILL_EXPIRES - std::time::Duration::from_secs(60);
        std::fs::File::options().write(true).open(&old).unwrap().set_modified(then).unwrap();
        let new = ctx.spill("new").unwrap();
        assert!(!old.exists() && recent.exists() && new.exists());
    }

    #[test]
    fn paths_cannot_escape_unnoticed() {
        let (_d, ctx) = test_ctx();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), ctx.cwd.join("link")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("nope"), ctx.cwd.join("dangling")).unwrap();
        let key = |p: &str| ctx.write_key("write", &ctx.resolve(p).unwrap());
        assert_eq!(key("a/new/file.rs"), "write");
        assert_eq!(key("a/../b"), "write");
        for p in ["../x", "/etc/hosts", "link/x", "~/x", ".git/hooks/pre-commit", ".GIT/config"] {
            assert_eq!(key(p), "outside:write", "{p}");
        }
        assert!(ctx.resolve("dangling").is_err());
        assert!(matches!(ctx.read_access("read", "link/x").unwrap(), Access::Ask { .. }));
    }

    #[test]
    fn clips_on_char_boundaries() {
        assert!(clip_head("ééé", 3).starts_with("é\n"));
        assert!(clip_tail("ééé", 3).ends_with("éé") || clip_tail("ééé", 3).ends_with('é'));
    }
}
