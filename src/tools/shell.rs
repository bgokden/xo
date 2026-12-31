use super::*;
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

/// Kills the whole process group unless disarmed, so cancelling a turn
/// (dropping the future) or a timeout also stops grandchildren.
struct Group(Option<i32>);

impl Drop for Group {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            // SAFETY: plain syscall. The child leads its own group and has not been reaped.
            unsafe { libc::kill(-pid, libc::SIGKILL) };
        }
    }
}

const KEEP: usize = 1 << 20;

async fn drain(mut r: impl AsyncRead + Unpin, buf: Arc<Mutex<Vec<u8>>>) {
    let mut chunk = [0; 8192];
    while let Ok(n @ 1..) = r.read(&mut chunk).await {
        let mut b = buf.lock().unwrap();
        b.extend_from_slice(&chunk[..n]);
        if b.len() > 2 * KEEP {
            let cut = b.len() - KEEP;
            b.drain(..cut);
        }
    }
}

/// Run to completion with stdout and stderr interleaved. None means it timed out.
pub async fn exec(cmd: &mut Command, timeout: Duration) -> Result<(Option<ExitStatus>, String)> {
    crate::config::hide_keys(cmd);
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).process_group(0).spawn()?;
    let mut group = Group(child.id().map(|p| p as i32));
    let buf = Arc::new(Mutex::new(Vec::new()));
    let out = tokio::spawn(drain(child.stdout.take().unwrap(), buf.clone()));
    let err = tokio::spawn(drain(child.stderr.take().unwrap(), buf.clone()));
    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(s) => {
            group.0 = None;
            Some(s?)
        }
        Err(_) => {
            drop(group);
            None
        }
    };
    // A background process can keep the pipes open; do not wait for it.
    let _ = tokio::time::timeout(Duration::from_millis(500), async { tokio::join!(out, err) }).await;
    let text = String::from_utf8_lossy(&buf.lock().unwrap()).into_owned();
    Ok((status, text))
}

/// Programs whose subcommands range from harmless to destructive.
const BY_SUBCOMMAND: [&str; 21] = [
    "brew",
    "bun",
    "bunx",
    "cargo",
    "docker",
    "gh",
    "git",
    "go",
    "just",
    "kubectl",
    "make",
    "npm",
    "npx",
    "pip",
    "pip3",
    "pnpm",
    "podman",
    "uv",
    "uvx",
    "yarn",
    "terraform",
];

/// Subcommands that only say what kind of thing the next word is, such as `npm run test` and `gh pr merge`.
const GROUPS: [&str; 11] = ["compose", "exec", "image", "issue", "mod", "pip", "pr", "release", "repo", "run", "tool"];

/// Programs that run whatever comes after them.
const RUNS_OTHERS: [&str; 9] = ["bash", "doas", "env", "nohup", "sh", "sudo", "time", "xargs", "zsh"];

/// Programs that run a script. Allowing one script does not allow all of them.
/// Their names can end in a version, such as `python3.12`.
const INTERPRETERS: [&str; 8] = ["bun", "deno", "lua", "node", "perl", "php", "python", "ruby"];

/// What `find` can do beside finding.
const FIND_ACTS: [&str; 9] =
    ["-delete", "-exec", "-execdir", "-fls", "-fprint", "-fprint0", "-fprintf", "-ok", "-okdir"];

fn is_simple(command: &str) -> bool {
    command.chars().all(|ch| ch.is_alphanumeric() || " _-./:=,@+%".contains(ch))
}

/// What "always allow" covers: the program name for a simple command, program and subcommand for those in
/// `BY_SUBCOMMAND`, or the exact text for anything that uses shell syntax or runs another program.
fn approval_key(command: &str) -> String {
    let c = command.trim();
    let exact = format!("bash:{c}");
    let mut words = c.split_whitespace();
    let Some(prog) = words.next().filter(|p| is_simple(c) && !p.contains('=')) else { return exact };
    let name = prog.rsplit('/').next().unwrap_or(prog);
    if RUNS_OTHERS.contains(&name) || (name == "find" && c.split_whitespace().any(|w| FIND_ACTS.contains(&w))) {
        return exact;
    }
    let unversioned = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    if INTERPRETERS.contains(&unversioned) && !BY_SUBCOMMAND.contains(&name) {
        return match (words.next(), words.next()) {
            (Some("-m"), Some(module)) if !module.starts_with('-') => format!("bash:{prog} -m {module}"),
            (Some(script), _) if !script.starts_with('-') => format!("bash:{prog} {script}"),
            _ => exact,
        };
    }
    if !BY_SUBCOMMAND.contains(&name) {
        return format!("bash:{prog}");
    }
    // Flags before the subcommand can change what it does.
    let mut plain = || words.next().filter(|w| !w.starts_with(['-', '+']));
    match plain() {
        Some(sub) if GROUPS.contains(&sub) => plain().map_or(exact, |next| format!("bash:{prog} {sub} {next}")),
        Some(sub) => format!("bash:{prog} {sub}"),
        None => exact,
    }
}

/// Whether the setting `allowed`, such as `bash:cargo`, covers `key`, such as `bash:cargo test`.
pub fn covers(allowed: &str, key: &str) -> bool {
    let rest = key.strip_prefix(allowed).and_then(|rest| rest.strip_prefix(' '));
    allowed.starts_with("bash:") && rest.is_some_and(is_simple)
}

pub struct Bash;

#[async_trait]
impl Tool for Bash {
    fn name(&self) -> &'static str {
        "bash"
    }
    fn description(&self) -> &'static str {
        "Run a shell command in the project root, for builds, tests and anything the other tools do not cover. No interactive input."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "command": {"type": "string", "description": "The command to run"},
                "timeout": {"type": "integer", "description": "Seconds before it is killed, default 120"},
            }),
            &["command"],
        )
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        let command = req_str(args, "command")?;
        Ok(Access::Ask { key: approval_key(command), preview: format!("$ {command}") })
    }
    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        Ok(self.run_with_status(args, ctx).await?.text)
    }
    async fn run_with_status(&self, args: &Value, ctx: &Ctx) -> Result<Output> {
        let mut cmd = Command::new("bash");
        cmd.arg("-c").arg(req_str(args, "command")?).current_dir(&ctx.cwd);
        finish(&mut cmd, args, ctx).await
    }
    async fn run_confined(&self, args: &Value, ctx: &Ctx) -> Option<Result<Confined>> {
        let mut cmd = sandbox::bash(args["command"].as_str()?, &ctx.cwd)?;
        let out = finish(&mut cmd, args, ctx).await;
        Some(out.map(|mut out| match (sandbox::blocked(&out.text), out.status) {
            (false, _) => Confined::Done(out),
            // A pipe or `|| true` can hide the failure, and then nobody is asked.
            (true, Status::Fine) => {
                out.text += "\n[The sandbox may have blocked something. If that matters, run \
                    the command again so that it fails; the user is then asked to allow it.]";
                Confined::Done(out)
            }
            (true, _) => Confined::Blocked(out.text),
        }))
    }
}

/// `text`, and how the command that printed it ended if that was not well.
pub fn with_ending(mut text: String, ended: Option<ExitStatus>, secs: usize) -> String {
    match ended {
        None => text.push_str(&format!("\n[killed after {secs}s timeout]")),
        Some(s) if !s.success() => text.push_str(&format!("\n[{s}]")),
        Some(_) if text.is_empty() => text.push_str("[no output]"),
        Some(_) => {}
    }
    text
}

/// Run a command and describe how it ended.
async fn finish(cmd: &mut Command, args: &Value, ctx: &Ctx) -> Result<Output> {
    let secs = opt_usize(args, "timeout").unwrap_or(120).clamp(1, 3600);
    let (ended, text) = exec(cmd, Duration::from_secs(secs as u64)).await?;
    let text = with_ending(clip_tail(text.trim_end(), ctx.max_output), ended, secs);
    let status = match ended.map(|s| (s.success(), s.code())) {
        Some((true, _)) => Status::Fine,
        Some((_, Some(126 | 127))) => Status::Unusable,
        _ => Status::Failed,
    };
    Ok(Output { text, status })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn always_is_narrow() {
        assert_eq!(approval_key("cargo test --all"), "bash:cargo test");
        assert_eq!(approval_key("npm run test --silent"), "bash:npm run test");
        assert_eq!(approval_key("gh pr view 3"), "bash:gh pr view");
        assert_eq!(approval_key("rustc --version"), "bash:rustc");
        for c in ["sudo ls", "/usr/bin/env cargo test", "sh x.sh", "cargo", "cargo +nightly test", "npm run"] {
            assert_eq!(approval_key(c), format!("bash:{c}"));
        }
        assert!(covers("bash:cargo", "bash:cargo test") && covers("bash:cargo", "bash:cargo +nightly test"));
        for key in ["bash:cargo test && rm -rf x", "bash:cargo-x", "write", "bash:rm cargo"] {
            assert!(!covers("bash:cargo", key), "{key}");
        }
        assert_eq!(approval_key("brew info jq"), "bash:brew info");
        assert_eq!(approval_key("python3 tests/run.py --all"), "bash:python3 tests/run.py");
        assert_eq!(approval_key("python3 -m pytest -q"), "bash:python3 -m pytest");
        assert_eq!(approval_key("node -e x"), "bash:node -e x");
        assert!(covers("bash:python3", "bash:python3 -m pytest"), "as the user wrote it");
        assert_eq!(approval_key("find . -name x"), "bash:find");
        assert_eq!(approval_key("find . -name x -delete"), "bash:find . -name x -delete");
        assert_eq!(approval_key("/usr/bin/git push origin"), "bash:/usr/bin/git push");
        assert_eq!(approval_key("git -c a.b=c log"), "bash:git -c a.b=c log");
        for c in ["cargo test && rm -rf x", "cargo $(x)", "cargo a\nrm b", "X=1 cargo", "ls > f", "ls ~"] {
            assert_eq!(approval_key(c), format!("bash:{c}"));
        }
    }

    #[test]
    fn always_does_not_reach_further_than_what_was_shown() {
        // What was approved with "always", and what comes later.
        for (approved, later, fine) in [
            ("find . -name x", "find src -name y", true),
            ("find . -name x", "find . -name x -delete", false),
            ("find . -name x", "find . -exec rm {} +", false),
            ("find . -name x", "find . -okdir rm x", false),
            ("find . -name x -delete", "find . -name x -delete", true),
            ("/usr/bin/find . -name x", "/usr/bin/find . -delete", false),
            ("python3.12 a.py", "python3.12 a.py --all", true),
            ("python3.12 a.py", "python3.12 b.py", false),
            ("python3 -m pytest", "python3 -m pip install x", false),
            ("node a.js", "node b.js", false),
        ] {
            assert_eq!(approval_key(approved) == approval_key(later), fine, "{approved} -> {later}");
        }
    }

    #[tokio::test]
    async fn the_status_does_not_depend_on_what_is_printed() {
        let (_d, ctx) = test_ctx();
        for (command, status) in [
            ("echo '[exit status: 1]'", Status::Fine),
            ("echo '[killed after 1s timeout]'", Status::Fine),
            ("echo all good; exit 1", Status::Failed),
            ("kill -9 $$", Status::Failed),
            ("no-such-program", Status::Unusable),
        ] {
            let out = Bash.run_with_status(&json!({"command": command}), &ctx).await.unwrap();
            assert_eq!(out.status, status, "{command}: {}", out.text);
        }
        let slow = json!({"command": "sleep 5", "timeout": 1});
        assert_eq!(Bash.run_with_status(&slow, &ctx).await.unwrap().status, Status::Failed);
    }

    #[tokio::test]
    async fn status_timeout_and_background() {
        let (_d, ctx) = test_ctx();
        let ctx = &ctx;
        let run = |v: Value| async move { Bash.run(&v, ctx).await.unwrap() };
        assert_eq!(run(json!({"command": "echo hi"})).await, "hi");
        assert!(run(json!({"command": "echo no >&2; exit 3"})).await.contains("exit status: 3"));
        let t = std::time::Instant::now();
        assert!(run(json!({"command": "sleep 30 | cat", "timeout": 1})).await.contains("timeout"));
        assert_eq!(run(json!({"command": "sleep 5 & echo ok"})).await, "ok");
        assert!(t.elapsed().as_secs() < 5);
    }
}
