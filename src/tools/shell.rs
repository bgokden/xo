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

/// Groups whose command has ended while something it started still runs, such as a server.
static LEFT: Mutex<Vec<i32>> = Mutex::new(Vec::new());

fn runs(group: i32) -> bool {
    // SAFETY: plain syscall. Signal 0 only asks.
    let known = unsafe { libc::kill(-group, 0) } == 0;
    known || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Remember `group` until nothing in it runs, because its number can be used again after that.
fn leave(group: i32) {
    LEFT.lock().unwrap().push(group);
    tokio::spawn(async move {
        while runs(group) {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        LEFT.lock().unwrap().retain(|g| *g != group);
    });
}

/// End what commands have left running. They get a moment to do it themselves.
pub async fn end_all() {
    let end = |signal| {
        for group in LEFT.lock().unwrap().iter().filter(|g| runs(**g)) {
            // SAFETY: plain syscall for a group that a command of ours started.
            unsafe { libc::kill(-group, signal) };
        }
    };
    end(libc::SIGTERM);
    for _ in 0..20 {
        if !LEFT.lock().unwrap().iter().any(|g| runs(*g)) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    end(libc::SIGKILL);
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
    let pid = child.id().map(|p| p as i32);
    let mut group = Group(pid);
    let buf = Arc::new(Mutex::new(Vec::new()));
    let out = tokio::spawn(drain(child.stdout.take().unwrap(), buf.clone()));
    let err = tokio::spawn(drain(child.stderr.take().unwrap(), buf.clone()));
    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(s) => {
            if let Some(pid) = group.0.take() {
                leave(pid);
            }
            Some(s?)
        }
        Err(_) => {
            drop(group);
            None
        }
    };
    // A background process can keep the pipes open; do not wait for it.
    let _ = tokio::time::timeout(Duration::from_millis(500), async { tokio::join!(out, err) }).await;
    let mut text = String::from_utf8_lossy(&buf.lock().unwrap()).into_owned();
    if status.is_some() && pid.is_some_and(runs) {
        text.truncate(text.trim_end().len());
        text.push_str("\n[Something it started still runs in the background. It ends when xo ends.]");
    }
    Ok((status, text))
}

/// Programs whose subcommands range from harmless to destructive.
const BY_SUBCOMMAND: [&str; 25] = [
    "brew",
    "bun",
    "bunx",
    "cargo",
    "deno",
    "docker",
    "dotnet",
    "gh",
    "git",
    "go",
    "helm",
    "kubectl",
    "npm",
    "npx",
    "pip",
    "pip3",
    "pipenv",
    "pnpm",
    "podman",
    "poetry",
    "uv",
    "uvx",
    "yarn",
    "systemctl",
    "terraform",
];

/// Subcommands that only say what kind of thing the next word is, such as `npm run test` and `gh pr merge`.
const GROUPS: [&str; 11] = ["exec", "image", "issue", "mod", "pip", "pr", "release", "repo", "run", "task", "tool"];

/// Programs that run whatever comes after them, here or on another machine, or whose next words change everything.
const WORD_FOR_WORD: [&str; 35] = [
    ".",
    "aws",
    "az",
    "bash",
    "builtin",
    "caffeinate",
    "chroot",
    "csh",
    "dash",
    "doas",
    "env",
    "eval",
    "exec",
    "fish",
    "flock",
    "gcloud",
    "gtimeout",
    "ksh",
    "nohup",
    "osascript",
    "parallel",
    "script",
    "setsid",
    "sh",
    "source",
    "ssh",
    "stdbuf",
    "strace",
    "su",
    "sudo",
    "tcsh",
    "time",
    "watch",
    "xargs",
    "zsh",
];

/// Build tools that take any number of targets, one of which could be `publish`.
const TARGETS: [&str; 9] = ["gmake", "gradle", "gradlew", "just", "make", "mvn", "mvnw", "ninja", "rake"];

/// What runs another program, which then decides what "always" covers.
const WRAPPERS: [&[&str]; 16] = [
    &["bunx"],
    &["command"],
    &["nice"],
    &["npx"],
    &["uvx"],
    &["timeout"],
    &["bun", "x"],
    &["npm", "exec"],
    &["npm", "x"],
    &["pipenv", "run"],
    &["pnpm", "dlx"],
    &["pnpm", "exec"],
    &["poetry", "run"],
    &["uv", "run"],
    &["yarn", "dlx"],
    &["yarn", "exec"],
];

/// Subcommands that run something in a container, or whatever is configured.
const RUNS_INSIDE: [(&str, &[&str]); 4] = [
    ("docker", &["compose", "exec", "run"]),
    ("git", &["bisect", "config", "submodule"]),
    ("kubectl", &["exec", "run"]),
    ("podman", &["compose", "exec", "run"]),
];

/// Programs that run a script. Allowing one script does not allow all of them.
/// Their names can end in a version, such as `python3.12`.
const INTERPRETERS: [&str; 10] = ["bun", "deno", "lua", "node", "perl", "php", "python", "ruby", "ts-node", "tsx"];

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
    let all: Vec<&str> = c.split_whitespace().collect();
    if let Some(wrapper) = WRAPPERS.iter().find(|w| w[0] == name && all[1..].starts_with(&w[1..])) {
        let own = wrapper.len() + usize::from(name == "timeout");
        let Some(first) = all.get(own).filter(|_| !all[1..own].iter().any(|w| w.starts_with('-'))) else {
            return exact;
        };
        let inner = approval_key(&all[own..].join(" "));
        return match first.starts_with('-') {
            true => exact,
            false => format!("bash:{} {}", all[..own].join(" "), inner.trim_start_matches("bash:")),
        };
    }
    if TARGETS.contains(&name) && all.len() > 2 {
        return exact;
    }
    if WORD_FOR_WORD.contains(&name) || (name == "find" && c.split_whitespace().any(|w| FIND_ACTS.contains(&w))) {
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
    if !BY_SUBCOMMAND.contains(&name) && !TARGETS.contains(&name) {
        return format!("bash:{prog}");
    }
    // Flags before the subcommand can change what it does.
    let mut plain = || words.next().filter(|w| !w.starts_with(['-', '+']));
    match plain() {
        Some(sub) if RUNS_INSIDE.iter().any(|(p, subs)| *p == name && subs.contains(&sub)) => exact,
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
        let watch = sandbox::Watch::new(&ctx.cwd);
        let out = finish(&mut cmd, args, ctx).await;
        let made = watch.map_or(vec![], |w| w.disarm());
        if let (Ok(out), false) = (&out, made.is_empty()) {
            let names: Vec<_> = made.iter().map(|p| ctx.show(p)).collect();
            return Some(Ok(Confined::Blocked(format!(
                "{}\n[The command made a git repository, whose hooks could run later, outside the sandbox. It was \
                 disarmed by renaming a part of it to {}]",
                out.text,
                names.join(", ")
            ))));
        }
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
            ("timeout 60 cargo test", "timeout 60 cargo test --all", true),
            ("timeout 60 cargo test", "timeout 60 rm -rf src", false),
            ("timeout -k 5 60 ls", "timeout -k 5 60 rm x", false),
            ("nice cargo test", "nice rm x", false),
            ("command ls", "command rm x", false),
            ("exec ls", "exec rm x", false),
            ("source a.sh", "source b.sh", false),
            (". a.sh", ". b.sh", false),
            ("dash a.sh", "dash b.sh", false),
            ("ssh host ls", "ssh host rm x", false),
            ("deno run a.ts", "deno run b.ts", false),
            ("deno run a.ts", "deno run -A a.ts", false),
            ("uv run pytest", "uv run pytest -q", true),
            ("uv run python a.py", "uv run python b.py", false),
            ("uv run --with x a", "uv run --with x b", false),
            ("poetry run pytest", "poetry run rm x", false),
            ("poetry run pytest", "poetry publish", false),
            ("npx tsx a.ts", "npx tsx b.ts", false),
            ("npx eslint src", "npx eslint tests", true),
            ("npm exec eslint", "npm exec rimraf", false),
            ("docker exec c ls", "docker exec c rm -rf /data", false),
            ("docker compose up", "docker compose exec c rm x", false),
            ("docker ps", "docker ps -a", true),
            ("make test", "make test publish", false),
            ("make test", "make test", true),
            ("./gradlew test", "./gradlew publish", false),
            ("mvn test", "mvn deploy", false),
            ("git status", "git submodule foreach ls", false),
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
    async fn a_new_repository_is_not_left_behind() {
        let (_d, ctx) = test_ctx();
        std::fs::create_dir(ctx.cwd.join(".git")).unwrap();
        let make = json!({"command": "mkdir -p sub && git init -q sub"});
        let answer = Bash.run_confined(&make, &ctx).await.unwrap().unwrap();
        assert!(matches!(answer, Confined::Blocked(_)));
        assert!(!ctx.cwd.join("sub/.git").exists());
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
        let text = run(json!({"command": "sleep 5 & echo ok"})).await;
        assert!(text.starts_with("ok\n[Something it started still runs"), "{text}");
        assert!(t.elapsed().as_secs() < 5);
    }
}
