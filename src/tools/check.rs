//! Tells whether a file is still well-formed after a change. JSON and TOML are
//! built in; the user can configure a command for any other kind of file.
use super::*;
use serde::de::IgnoredAny;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Duration;
use tokio::process::Command;

const TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Default)]
pub struct Checks {
    /// Command by file extension. `{file}` stands for the path.
    commands: HashMap<String, String>,
    /// Files that a change broke and that are not repaired yet.
    broken: Mutex<HashSet<PathBuf>>,
}

/// What is wrong with a file, or None if it is fine or cannot be checked.
type Problem = Option<String>;

fn extension(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

impl Checks {
    pub fn new(commands: &HashMap<String, String>) -> Self {
        let key = |ext: &String| ext.trim_start_matches('.').to_lowercase();
        Self { commands: commands.iter().map(|(e, c)| (key(e), c.clone())).collect(), broken: Default::default() }
    }

    pub fn is_broken(&self, path: &Path) -> bool {
        self.broken.lock().unwrap().contains(path)
    }

    /// Write `new` to `path` and return a problem the change caused. A file that
    /// was not well-formed before is left alone: some JSON files have comments.
    pub async fn write(&self, path: &Path, old: Option<&str>, new: &str) -> Result<Problem> {
        let fine_before = match old {
            Some(text) if !text.trim().is_empty() && !self.is_broken(path) => self.problem(path, text).await.is_none(),
            _ => true,
        };
        std::fs::write(path, new).with_context(|| format!("cannot write {}", path.display()))?;
        let problem = if fine_before { self.problem(path, new).await } else { None };
        let mut broken = self.broken.lock().unwrap();
        if problem.is_some() {
            broken.insert(path.into())
        } else {
            broken.remove(path)
        };
        Ok(problem)
    }

    /// `text` is what the file at `path` contains.
    async fn problem(&self, path: &Path, text: &str) -> Problem {
        let ext = extension(path);
        if let Some(command) = self.commands.get(&ext) {
            return run(command, path).await;
        }
        match ext.as_str() {
            "json" => serde_json::from_str::<IgnoredAny>(text).err().map(|e| format!("not valid JSON: {e}")),
            "toml" => toml::from_str::<toml::Table>(text).err().map(|e| format!("not valid TOML: {e}")),
            _ => None,
        }
    }
}

async fn run(command: &str, path: &Path) -> Problem {
    let mut cmd = Command::new("bash");
    // The path is an argument, so its characters have no meaning to the shell.
    cmd.arg("-c").arg(command.replace("{file}", "\"$1\"")).arg("xo").arg(path);
    let (status, text) = exec(&mut cmd, TIMEOUT).await.ok()?;
    match status?.code() {
        // 126 and 127: the command itself cannot run, which says nothing about the file.
        Some(0 | 126 | 127) | None => None,
        Some(_) => Some(format!("rejected by its check:\n{}", clip_tail(text.trim(), 1000))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn write(c: &Checks, path: &Path, text: &str) -> Problem {
        let old = std::fs::read_to_string(path).ok();
        c.write(path, old.as_deref(), text).await.unwrap()
    }

    #[tokio::test]
    async fn notices_when_a_change_breaks_a_file() {
        let (_d, ctx) = test_ctx();
        let (c, p) = (Checks::default(), ctx.cwd.join("a.json"));
        assert_eq!(write(&c, &p, "{\"a\": 1}").await, None);
        assert!(write(&c, &p, "{\"a\": 1}\n\"b\": 2").await.unwrap().contains("line 2"));
        assert!(write(&c, &p, "{\"a\": 1").await.is_some() && c.is_broken(&p), "still broken");
        assert_eq!(write(&c, &p, "{}").await, None);
        assert!(!c.is_broken(&p));
        assert!(write(&c, &ctx.cwd.join("b.toml"), "a = ").await.is_some());
        assert_eq!(write(&c, &ctx.cwd.join("c.txt"), "{").await, None);
        // Never valid, so not our doing.
        let commented = ctx.cwd.join("tsconfig.json");
        std::fs::write(&commented, "{ /* x */ }").unwrap();
        assert_eq!(write(&c, &commented, "{ /* y */ }").await, None);
    }

    #[tokio::test]
    async fn runs_the_users_commands() {
        let (_d, ctx) = test_ctx();
        let commands = [(".SH", "bash -n {file}"), ("x", "no-such-program {file}"), ("json", "true")];
        let c = Checks::new(&commands.map(|(k, v)| (k.to_string(), v.to_string())).into());
        let p = ctx.cwd.join("a $(touch hacked) 'b.sh");
        assert_eq!(write(&c, &p, "echo hi").await, None);
        assert!(write(&c, &p, "if true; then").await.unwrap().contains("syntax error"));
        assert!(!Path::new("hacked").exists());
        assert_eq!(write(&c, &ctx.cwd.join("a.x"), "?").await, None, "a missing program is no problem");
        assert_eq!(write(&c, &ctx.cwd.join("a.json"), "?").await, None, "replaces the built-in check");
    }
}
