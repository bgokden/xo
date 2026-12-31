//! The interactive session: what the lines typed into the window mean.
use crate::agent::send_key;
use crate::config;
use crate::models::Role;
use crate::provider::{self, ModelInfo};
use crate::recall;
use crate::session::Session;
use crate::target::{self, Candidate};
use crate::team::{Saved, Setup, Team, ago};
use crate::tools;
use crate::ui::Opened;
use crate::window::{self, Command};
use anyhow::{Context, Result, bail};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio::sync::mpsc;

const HELP: &str = "\
Just type; you can keep talking while work is going on.
/plan [task]    show the plan, or plan a task and wait for /go before starting
/go             start or resume the steps in the plan
/auto           stop or start asking about changes in the project and commands in the sandbox
/stop           stop the manager and the workers; /go resumes
/undo           take back what the last request changed in the project; again for the one before
/redo           bring back what /undo took away
/find WORDS     sessions about this project in which something like that was said
/resume         earlier sessions; /resume 2 continues one of the last list
/notes          what xo remembers about this project; /notes forget 3 deletes one
/drop           stop and discard the plan
/new            start a new session
/model [backend/][name]                show the models in use, or use one for everything
/models         list the main backend's models
/memory [window|keep_last|summary N]   show or change memory limits
/think          toggle thinking
/open <file>    show a file beside the chat; part of its name is enough
/session        show where the transcripts are
/quit           exit (or Ctrl-D)
!command        run a shell command and share its output
Ctrl-C          interrupt the reply; work continues
Tab, Esc        look inside the steps, and go back to the plan
Ctrl-O          watch the file that was changed last
Ctrl-P          show or hide the plan
PageUp/Down     scroll; the mouse wheel works on both sides
Alt-Enter       start a new line
Ctrl-Y          copy the last reply; to select text, hold Option (macOS) or Shift";

pub fn print_models(models: &[ModelInfo], current: &str) {
    println!("{}", describe_models(models, current));
}

fn describe_models(models: &[ModelInfo], current: &str) -> String {
    let line = |m: &ModelInfo| {
        let mark = if m.name == current { "*" } else { " " };
        let size = if m.size > 0 { format!("{:.1} GB", m.size as f64 / 1e9) } else { String::new() };
        let note = if target::usable(m) { "" } else { "  (no tool support)" };
        format!("{mark} {:<32} {size:>9}{note}", m.name)
    };
    models.iter().map(line).collect::<Vec<_>>().join("\n")
}

/// Split "/name arg". Something like "/usr/bin/x fails" is a prompt, not a command.
fn slash_command(line: &str) -> Option<(&str, &str)> {
    let cmd = line.strip_prefix('/')?;
    let (name, arg) = cmd.split_once(char::is_whitespace).unwrap_or((cmd, ""));
    (!name.contains('/')).then_some((name, arg.trim()))
}

struct Repl {
    setup: Setup,
    team: Arc<Team>,
    session: std::path::PathBuf,
    /// Output of `!command`, sent along with the next message.
    shared: String,
    /// The sessions listed last, for `/resume`.
    listed: Vec<std::path::PathBuf>,
}

/// What is no longer asked about.
fn auto_means(setup: &Setup) -> &'static str {
    if tools::has_sandbox(&setup.ctx.cwd) {
        "auto: files in the project change without asking, and commands run in a sandbox; /auto turns it off"
    } else {
        "auto: files in the project change without asking; there is no sandbox here, so commands still ask"
    }
}

/// Loop until the user quits. `loaded` lists the instruction files in use.
pub async fn run(setup: Setup, session: Session, saved: Saved, loaded: Vec<String>, first: String) -> Result<()> {
    let screen = setup.screen.clone();
    screen.info(&format!("xo {} · {} · /help", env!("CARGO_PKG_VERSION"), setup.target.label()));
    for f in loaded {
        screen.info(&format!("loaded {f}"));
    }
    if setup.shared.permissions.yolo {
        screen.notice("yolo: everything runs without asking");
    } else if setup.shared.permissions.is_auto() {
        screen.notice(auto_means(&setup));
    }
    let resumed = saved.interface != Default::default();
    let path = session.path.clone();
    let team = Team::start(setup.clone(), session, saved);
    if resumed {
        screen.info("resumed the last session");
        if team.is_paused() {
            screen.notice("type /go to continue the plan");
        }
    }
    let mut r = Repl { setup, team, session: path, shared: String::new(), listed: vec![] };
    screen.update(|v| v.model = r.setup.target.model.clone());
    if !first.is_empty() {
        screen.you(&first);
        r.team.user_says(&first);
    }
    let (tx, mut commands) = mpsc::unbounded_channel();
    let _ = std::fs::create_dir_all(config::data_dir());
    let history = config::data_dir().join("history");
    let window = tokio::spawn(window::run_window(screen.clone(), r.setup.ctx.cwd.clone(), history, tx));
    let mut later = VecDeque::new();
    let killed = crate::killed();
    tokio::pin!(killed);
    loop {
        let next = match later.pop_front() {
            Some(c) => Some(c),
            None => tokio::select! { c = commands.recv() => c, _ = &mut killed => None },
        };
        match next {
            None | Some(Command::End) => break,
            Some(Command::Interrupt) => r.interrupt(),
            Some(Command::Line(line)) => {
                let line = line.trim();
                let work = r.line(line);
                let done = tokio::select! {
                    done = attend(work, &mut commands, &mut later, line.starts_with('!')) => done,
                    _ = &mut killed => Attended::End,
                };
                match done {
                    Attended::Done(Ok(())) => {}
                    Attended::Done(Err(e)) => screen.error(&format!("{e:#}")),
                    Attended::Stopped => screen.notice("stopped the command"),
                    Attended::End => break,
                }
            }
        }
    }
    drop(commands);
    let shown = window.await;
    println!("{}", screen.transcript().trim());
    r.team.dismiss();
    // Let the cancelled tasks end their child processes.
    tokio::time::sleep(Duration::from_millis(100)).await;
    shown.context("the window crashed")?
}

enum Attended<T> {
    Done(T),
    /// The user did not want to wait any longer.
    Stopped,
    /// The user is leaving.
    End,
}

/// Do `work` while the user can still leave and, if it is `stoppable`, stop it. Everything else has to wait.
async fn attend<T>(
    work: impl Future<Output = T>,
    commands: &mut mpsc::UnboundedReceiver<Command>,
    later: &mut VecDeque<Command>,
    stoppable: bool,
) -> Attended<T> {
    tokio::pin!(work);
    loop {
        tokio::select! {
            done = &mut work => return Attended::Done(done),
            c = commands.recv() => match c {
                None | Some(Command::End) => return Attended::End,
                Some(Command::Interrupt) if stoppable => return Attended::Stopped,
                Some(c) => later.push_back(c),
            },
        }
    }
}

impl Repl {
    fn interrupt(&self) {
        self.team.interrupt_interface();
        match self.team.running() {
            0 => {}
            n => self.setup.screen.notice(&format!("{n} steps are still running; /stop stops them")),
        }
    }

    async fn line(&mut self, line: &str) -> Result<()> {
        if line.is_empty() || self.setup.screen.answer(line) {
            return Ok(());
        }
        self.setup.screen.you(line);
        if let Some(cmd) = line.strip_prefix('!') {
            return self.shell(cmd).await;
        }
        if let Some((name, arg)) = slash_command(line) {
            return self.command(name, arg).await;
        }
        if self.team.is_paused() && line.eq_ignore_ascii_case("go") {
            self.team.go().await;
            return Ok(());
        }
        let text = std::mem::take(&mut self.shared) + line;
        self.team.user_says(&text);
        Ok(())
    }

    /// The user typed this command, so it needs no approval.
    async fn shell(&mut self, cmd: &str) -> Result<()> {
        let mut c = tokio::process::Command::new("bash");
        c.arg("-c").arg(cmd).current_dir(&self.setup.ctx.cwd);
        // The user can stop it, so it may take long.
        const LIMIT: usize = 3600;
        let run = tools::exec(&mut c, Duration::from_secs(LIMIT as u64));
        tokio::pin!(run);
        let (ended, text) = tokio::select! {
            done = &mut run => done?,
            _ = tokio::time::sleep(Duration::from_secs(2)) => {
                self.setup.screen.info("running; Ctrl-C stops it");
                run.await?
            }
        };
        let show = |max| tools::with_ending(tools::clip_tail(text.trim_end(), max), ended, LIMIT);
        self.setup.screen.info(&show(usize::MAX));
        self.shared += &format!("I ran `{cmd}`:\n{}\n\n", show(10_000));
        Ok(())
    }

    async fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        let screen = self.setup.screen.clone();
        match name {
            "help" => screen.info(HELP),
            "plan" if arg.is_empty() => screen.info(&self.team.describe_plan()),
            "plan" => {
                self.team.pause();
                self.team.user_says(arg);
                screen.notice("nothing will start until you type /go");
            }
            "go" => self.team.go().await,
            "auto" => {
                let auto = &self.setup.shared.permissions.auto;
                let on = !auto.fetch_xor(true, Ordering::Relaxed);
                screen.notice(if on {
                    auto_means(&self.setup)
                } else {
                    "auto is off: changes and commands need your OK"
                });
            }
            "stop" => {
                self.team.stop();
                screen.notice("stopped; /go resumes unfinished steps, /undo takes back the changes");
            }
            "undo" | "redo" => {
                let text = self.team.undo(name == "redo", arg == "anyway").await?;
                self.shared += &format!("I used /{name}, which {text}\n\n");
                screen.notice(&text);
            }
            "notes" => {
                let notes = self.team.notes()?;
                match arg.strip_prefix("forget").map(str::trim) {
                    Some(id) => {
                        notes.forget(id.parse().context("usage: /notes forget 3")?)?;
                        screen.notice(&format!("forgot note {id}"));
                    }
                    None => {
                        let all = notes.list(&notes.all());
                        screen.info(if all.is_empty() { "there are no notes about this project yet" } else { &all });
                    }
                }
            }
            "drop" => {
                self.team.clear_plan();
                screen.notice("the plan is gone");
            }
            "new" => self.new_session().await,
            "find" => self.find(arg).await?,
            "resume" => self.resume(arg).await?,
            "model" => self.model(arg).await?,
            "models" => {
                let backend = self.setup.shared.models.lock().await.candidates(Role::Main)[0].backend.clone();
                let models = provider::build(&self.setup.cfg, &backend)?.models().await?;
                screen.info(&describe_models(&models, &self.setup.target.model));
            }
            "memory" => self.memory(arg)?,
            "think" => {
                self.setup.cfg.think = !self.setup.cfg.think;
                self.setup.shared.models.lock().await.set_think(self.setup.cfg.think);
                let state = if self.setup.cfg.think { "on" } else { "off" };
                screen.info(&format!("thinking {state}, for models that support it"));
            }
            "open" => self.open(arg)?,
            "session" => screen.info(&self.session.display().to_string()),
            _ => bail!("unknown command /{name}; see /help"),
        }
        Ok(())
    }

    fn open(&self, arg: &str) -> Result<()> {
        if arg.is_empty() {
            bail!("usage: /open README.md");
        }
        let cwd = &self.setup.ctx.cwd;
        let exact = cwd.join(match arg.strip_prefix("~/") {
            Some(rest) => std::env::home_dir().context("no home directory")?.join(rest),
            None => arg.into(),
        });
        let (path, name) = if exact.is_file() {
            (exact, arg.to_string())
        } else {
            let files = tools::project_files(cwd, 100_000);
            let Some(best) = window::matching(&files, arg).first().map(|f| f.to_string()) else {
                bail!("no file has a name like {arg}");
            };
            (cwd.join(&best), best)
        };
        let file = Opened::load(path, name)?;
        self.setup.screen.update(|v| v.open = Some(file));
        Ok(())
    }

    fn sessions(&self) -> Vec<std::path::PathBuf> {
        self.session.parent().map(Session::all).unwrap_or_default()
    }

    /// Sessions that fit, each with what fits best.
    async fn find(&mut self, words: &str) -> Result<()> {
        if words.is_empty() {
            bail!("usage: /find why did we choose rustls");
        }
        const SHOWN: usize = 5;
        let (words, sessions) = (words.to_string(), self.sessions());
        let find = move || recall::search(&words, &recall::everything(&sessions), 100);
        let mut found = tokio::task::spawn_blocking(find).await?;
        let mut seen = std::collections::HashSet::new();
        found.retain(|s| seen.insert(s.session.clone()));
        found.truncate(SHOWN);
        if found.is_empty() {
            bail!("nothing like that was said in this project");
        }
        self.list(found.into_iter().map(|s| (s.session.clone(), tools::clip_head(&s.line()[2..], 150))).collect());
        Ok(())
    }

    fn list(&mut self, sessions: Vec<(std::path::PathBuf, String)>) {
        for (i, (path, text)) in sessions.iter().enumerate() {
            let age = Session::age(path).map_or("?".into(), ago);
            let here = if *path == self.session { ", this session" } else { "" };
            self.setup.screen.info(&format!("{}. {text}  ({age} ago{here})", i + 1));
        }
        self.setup.screen.info("/resume 1 continues the first one");
        self.listed = sessions.into_iter().map(|(path, _)| path).collect();
    }

    async fn resume(&mut self, arg: &str) -> Result<()> {
        if arg.is_empty() {
            const SHOWN: usize = 10;
            let latest = self.sessions().into_iter().filter(|p| *p != self.session).take(SHOWN);
            let latest: Vec<_> = latest.map(|p| (p.clone(), tools::clip_head(&recall::title(&p), 150))).collect();
            if latest.is_empty() {
                bail!("there are no earlier sessions about this project");
            }
            self.list(latest);
            return Ok(());
        }
        let n: usize = arg.parse().context("usage: /resume 2")?;
        let path =
            n.checked_sub(1).and_then(|i| self.listed.get(i)).context("there is no such number in the last list")?;
        if *path == self.session {
            bail!("this is the current session");
        }
        let (session, saved) = Saved::open(path.clone())?;
        self.switch(session, saved).await;
        self.setup.screen.info(&format!("resumed: {}", tools::clip_head(&recall::title(&self.session), 150)));
        if self.team.is_paused() {
            self.setup.screen.notice("type /go to continue the plan");
        }
        Ok(())
    }

    async fn new_session(&mut self) {
        self.switch(Session::create(&config::data_dir(), &self.setup.ctx.cwd), Saved::default()).await;
        self.setup.screen.info("new session");
    }

    /// Leave this session for another one.
    async fn switch(&mut self, session: Session, saved: Saved) {
        self.team.dismiss();
        let first: Vec<_> = self.setup.shared.models.lock().await.first_choices().iter().map(send_key).collect();
        let keep: Vec<_> = first.into_iter().chain(self.setup.cfg.auto_approve.iter().cloned()).collect();
        self.setup.shared.permissions.forget_consents(&keep);
        self.session = session.path.clone();
        self.shared.clear();
        self.team = Team::start(self.setup.clone(), session, saved);
    }

    async fn model(&mut self, arg: &str) -> Result<()> {
        let screen = &self.setup.screen;
        let mut models = self.setup.shared.models.lock().await;
        if arg.is_empty() {
            for role in Role::ALL {
                let list: Vec<_> = models.candidates(role).iter().map(|c| c.to_string()).collect();
                let list = if list.is_empty() { "(each agent's own)".into() } else { list.join(", then ") };
                screen.info(&format!("{:<9}  {list}", format!("{role:?}").to_lowercase()));
            }
            return Ok(());
        }
        // A name that does not start with a known backend belongs to the main one.
        let c = Candidate::parse(&self.setup.cfg, arg).unwrap_or_else(|_| Candidate {
            backend: models.candidates(Role::Main)[0].backend.clone(),
            model: Some(arg.into()),
        });
        let t = models.resolve(&c).await?;
        self.setup.shared.permissions.allow(send_key(&c));
        models.use_only(c);
        screen.info(&format!("using {} for everything", t.label()));
        screen.update(|v| v.model = t.model.clone());
        self.setup.target = t;
        Ok(())
    }

    fn memory(&self, arg: &str) -> Result<()> {
        let mut limits = self.setup.shared.limits.write().unwrap();
        let mut new = limits.clone();
        if let Some((name, value)) = arg.split_once(' ') {
            let n: usize = value.trim().parse().context("expected a number")?;
            match name {
                "window" => new.window = n,
                "keep_last" => new.keep_last = n,
                "summary" => new.summary = n,
                _ => bail!("expected window, keep_last or summary"),
            }
            new.check()?;
            *limits = new;
        } else if !arg.is_empty() {
            bail!("usage: /memory window 12000");
        }
        let usage = self.setup.screen.view().map(|v| v.usage.clone()).unwrap_or_default();
        self.setup.screen.info(&format!(
            "window     {} tokens\nkeep_last  {} messages\nsummary    {} tokens\nin use     {}",
            limits.window,
            limits.keep_last,
            limits.summary,
            if usage.is_empty() { "nothing yet" } else { &usage }
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_command_can_be_stopped_and_nothing_gets_lost() {
        let (tx, mut commands) = mpsc::unbounded_channel();
        let mut later = VecDeque::new();
        let forever = std::future::pending::<()>;
        tx.send(Command::Line("next".into())).ok();
        tx.send(Command::Interrupt).ok();
        assert!(matches!(attend(forever(), &mut commands, &mut later, true).await, Attended::Stopped));
        assert!(matches!(later.pop_front(), Some(Command::Line(l)) if l == "next") && later.is_empty());
        // What cannot be stopped leaves the interruption for afterwards.
        tx.send(Command::Interrupt).ok();
        let quick = tokio::time::sleep(Duration::from_millis(50));
        assert!(matches!(attend(quick, &mut commands, &mut later, false).await, Attended::Done(())));
        assert!(matches!(later.pop_front(), Some(Command::Interrupt)));
        tx.send(Command::End).ok();
        assert!(matches!(attend(forever(), &mut commands, &mut later, false).await, Attended::End));
    }

    fn repl() -> (tempfile::TempDir, Repl) {
        use crate::agent::testing;
        let (dir, ctx) = tools::test_ctx();
        let roles = vec![(Role::Main, testing::target("near", "m", testing::Script::new(vec![])))];
        let session = Session::create(&dir.path().join("data"), &ctx.cwd);
        let setup = Setup {
            cfg: testing::config(),
            target: roles[0].1.clone(),
            shared: testing::shared(false, roles),
            ctx,
            context: String::new(),
            tools: tools::all(),
            screen: Arc::new(crate::ui::Screen::window()),
            attended: true,
            plan_first: false,
        };
        let path = session.path.clone();
        let team = Team::start(setup.clone(), session, Saved::default());
        (dir, Repl { setup, team, session: path, shared: String::new(), listed: vec![] })
    }

    #[tokio::test]
    async fn every_command_answers() {
        let (_dir, mut r) = repl();
        std::fs::write(r.setup.ctx.cwd.join("notes.md"), "# Hi").unwrap();
        let screen = r.setup.screen.clone();
        let latest = || screen.view().unwrap().chat.last().map(|e| e.text.clone()).unwrap_or_default();
        for (line, expected) in [
            ("/help", "/undo"),
            ("/plan", ""),
            ("/auto", "auto: "),
            ("/auto", "auto is off"),
            ("/memory window 9000", "9000 tokens"),
            ("/memory", "9000 tokens"),
            ("/think", "thinking"),
            ("/notes", "no notes"),
            ("/model", "each agent's own"),
            ("/session", "sessions"),
            ("/stop", "stopped"),
            ("/drop", "the plan is gone"),
            ("/new", "new session"),
            ("!echo out; exit 3", "out\n[exit status: 3]"),
        ] {
            r.line(line).await.unwrap_or_else(|e| panic!("{line}: {e:#}"));
            assert!(latest().contains(expected), "{line}: {}", latest());
        }
        assert!(r.shared.contains("I ran `echo out; exit 3`"), "the next message tells the model");
        r.line("/open notes").await.unwrap();
        assert_eq!(screen.view().unwrap().open.as_ref().unwrap().name, "notes.md");
        for (line, expected) in [
            ("/nonsense", "unknown command"),
            ("/undo", "nothing to undo"),
            ("/redo", "nothing to redo"),
            ("/open", "usage"),
            ("/open no-such-file-anywhere", "no file"),
            ("/find", "usage"),
            ("/find something", "nothing like that"),
            ("/resume", "no earlier sessions"),
            ("/resume 0", "no such number"),
            ("/resume 7", "no such number"),
            ("/resume x", "usage"),
            ("/notes forget x", "usage"),
            ("/notes forget 4", ""),
            ("/memory window", "usage"),
            ("/memory window much", "expected a number"),
            ("/memory window 0", "at least"),
            ("/memory keep_last 0", "at least"),
            ("/memory size 1", "expected window"),
        ] {
            let told = r.line(line).await.expect_err(line).to_string();
            assert!(told.contains(expected), "{line}: {told}");
        }
    }

    #[test]
    fn tells_commands_from_paths() {
        assert_eq!(slash_command("/model  a b"), Some(("model", "a b")));
        assert_eq!(slash_command("/usr/bin/x fails"), None);
        assert_eq!(slash_command("hello"), None);
    }
}
