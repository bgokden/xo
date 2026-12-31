//! What the agents show the user. `Screen` is shared by all of them: with a
//! window it collects what `window` draws, and without one it prints lines.
use crate::agent::{Answer, Stats, Ui};
use crate::plan::{Plan, Status};
use crate::tools;
use crate::types::ToolCall;
use anyhow::Result;
use async_trait::async_trait;
use std::collections::{HashMap, VecDeque};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::{Notify, oneshot};

/// Drop control characters so model or tool output cannot move the cursor,
/// recolor text or otherwise disguise what a permission prompt shows.
pub fn sanitize(s: &str) -> String {
    // These change the direction of what follows or cannot be seen, so a command could look like another one.
    let hides =
        |c| matches!(c, '\u{200b}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2069}');
    let shown = s.chars().filter(|c| !c.is_control() || matches!(c, '\n' | '\t'));
    shown.map(|c| if hides(c) { '\u{fffd}' } else { c }).collect()
}

fn one_line(s: &str, max: usize) -> String {
    let s = sanitize(s).replace(['\n', '\t'], " ");
    if s.chars().count() <= max { s } else { s.chars().take(max).collect::<String>() + "…" }
}

struct Approval {
    who: String,
    key: String,
    what: String,
    reply: oneshot::Sender<Answer>,
    /// When it appeared on screen; None while others are ahead of it.
    shown: Option<Instant>,
}

struct ShowNext<'a>(&'a Screen);

impl Drop for ShowNext<'_> {
    fn drop(&mut self) {
        self.0.show_next();
        self.0.changed.notify_one();
    }
}

/// An answer typed sooner than this was meant for something else.
const REACTION_TIME: Duration = Duration::from_millis(700);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    You,
    Reply,
    Info,
    Notice,
    Error,
    /// Changed lines of a file, starting with + or -.
    Diff,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub kind: Kind,
    pub text: String,
}

fn entry(kind: Kind, text: &str) -> Entry {
    Entry { kind, text: sanitize(text) }
}

/// A step of the plan, as shown to the user.
#[derive(Clone, Debug)]
pub struct StepView {
    pub key: String,
    pub title: String,
    pub status: Status,
    /// The first line of its result.
    pub result: String,
    /// The command that decides whether it is done.
    pub check: String,
    pub round: usize,
    pub unverified: bool,
    /// Unfinished steps that have to come first.
    pub after: Vec<String>,
    pub started: Option<Instant>,
    pub took: Option<Duration>,
}

/// A file to show beside the chat.
#[derive(Clone, Debug)]
pub struct Opened {
    pub path: PathBuf,
    pub name: String,
    pub text: String,
    pub modified: Option<SystemTime>,
}

impl Opened {
    pub fn load(path: PathBuf, name: String) -> Result<Self> {
        let modified = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        let text = sanitize(&tools::clip_head(&tools::read_text(&path)?, 1_000_000));
        Ok(Self { path, name, text, modified })
    }

    pub fn is_markdown(&self) -> bool {
        let ext = Path::new(&self.name).extension().unwrap_or_default().to_ascii_lowercase();
        ext == "md" || ext == "markdown" || ext == "mdx"
    }
}

/// Everything the window shows.
#[derive(Default)]
pub struct View {
    pub chat: Vec<Entry>,
    /// The last reply is still being written.
    streaming: bool,
    pub steps: Vec<StepView>,
    /// What each step did, by key.
    pub logs: HashMap<String, Vec<Entry>>,
    /// What each working agent is doing now, by name.
    pub doing: HashMap<String, String>,
    /// The model in use, and how full the interface agent's context is.
    pub model: String,
    pub usage: String,
    /// The file that an agent changed last.
    pub changed: Option<String>,
    /// A file the user asked for; the window takes it.
    pub open: Option<Opened>,
}

pub struct Screen {
    color: bool,
    /// None without a window.
    view: Option<Mutex<View>>,
    /// Something to draw.
    pub changed: Notify,
    approvals: Mutex<VecDeque<Approval>>,
}

impl Screen {
    /// Prints lines, and cannot ask anything.
    pub fn plain() -> Self {
        Self {
            color: std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
            view: None,
            changed: Notify::new(),
            approvals: Default::default(),
        }
    }

    pub fn window() -> Self {
        Self { view: Some(Default::default()), ..Self::plain() }
    }

    /// The contents of the window. None if there is no window.
    pub fn view(&self) -> Option<MutexGuard<'_, View>> {
        self.view.as_ref().map(|v| v.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Change what the window shows. Returns false if there is none.
    pub fn update(&self, change: impl FnOnce(&mut View)) -> bool {
        let Some(mut view) = self.view() else { return false };
        change(&mut view);
        drop(view);
        self.changed.notify_one();
        true
    }

    fn paint(&self, code: &str, s: &str) -> String {
        if self.color { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_string() }
    }

    /// Add to the chat, or print.
    fn add(&self, kind: Kind, text: &str) {
        let e = entry(kind, text);
        let line = match kind {
            Kind::Notice => self.paint("33", &format!("· {}", e.text)),
            Kind::Error => self.paint("31", &format!("error: {}", e.text)),
            _ => self.paint("2", &e.text),
        };
        let shown = self.update(|v| {
            v.streaming = false;
            v.chat.push(e);
        });
        if !shown {
            let _ = writeln!(std::io::stderr(), "{line}");
        }
    }

    /// What the user typed.
    pub fn you(&self, text: &str) {
        self.add(Kind::You, text);
    }

    pub fn info(&self, s: &str) {
        self.add(Kind::Info, s);
    }

    pub fn notice(&self, s: &str) {
        self.add(Kind::Notice, s);
    }

    pub fn error(&self, s: &str) {
        self.add(Kind::Error, s);
    }

    /// The plan changed. Without a window, only new plans are printed.
    pub fn plan(&self, plan: &Plan, new: bool) {
        let shown = self.update(|v| {
            let old = std::mem::take(&mut v.steps);
            let waits = |d: &&String| plan.get(d).is_none_or(|d| d.status != Status::Done);
            for s in plan.steps() {
                let before = old.iter().find(|o| o.key == s.key);
                let running = s.status == Status::Active;
                let started = match before {
                    Some(b) if b.status == Status::Active || !running => b.started,
                    _ => running.then(Instant::now),
                };
                let ended = matches!(s.status, Status::Done | Status::Failed);
                let took = before.and_then(|b| b.took).filter(|_| ended);
                v.steps.push(StepView {
                    key: sanitize(&s.key),
                    title: one_line(&s.title, 200),
                    status: s.status,
                    result: one_line(s.result.trim().lines().next().unwrap_or(""), 300),
                    check: one_line(&s.check, 200),
                    round: s.round,
                    unverified: s.unverified,
                    after: s.depends_on.iter().filter(waits).cloned().collect(),
                    started,
                    took: took.or_else(|| started.filter(|_| ended).map(|t| t.elapsed())),
                });
            }
        });
        if !shown && new {
            let text = self.paint("36", &format!("plan\n{}", sanitize(&plan.render())));
            let _ = writeln!(std::io::stderr(), "{text}");
        }
    }

    /// The chat as plain text, for the terminal's own history.
    pub fn transcript(&self) -> String {
        let Some(view) = self.view() else { return String::new() };
        let mut out = String::new();
        for e in &view.chat {
            out += match e.kind {
                Kind::You => "\n› ",
                Kind::Reply => "\n",
                Kind::Error => "error: ",
                _ => "",
            };
            out += e.text.trim_end();
            out.push('\n');
        }
        out
    }

    // Approvals. Only one is on screen at a time; the others wait their turn.

    fn queue(&self) -> MutexGuard<'_, VecDeque<Approval>> {
        self.approvals.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub async fn ask(&self, who: &str, key: &str, what: &str) -> Answer {
        if self.view.is_none() {
            return Answer::No("nobody is there to approve this; it needs --yolo or auto_approve in the config".into());
        }
        // If the step is stopped meanwhile, its request goes away and the next one appears.
        let _next = ShowNext(self);
        let (reply, answer) = oneshot::channel();
        let approval = Approval { who: who.into(), key: key.into(), what: what.into(), reply, shown: None };
        self.queue().push_back(approval);
        self.show_next();
        answer.await.unwrap_or(Answer::No(String::new()))
    }

    /// Show the first request that someone is still waiting for.
    fn show_next(&self) {
        let mut queue = self.queue();
        queue.retain(|a| !a.reply.is_closed());
        let Some(a) = queue.front_mut().filter(|a| a.shown.is_none()) else { return };
        a.shown = Some(Instant::now());
    }

    /// The request on screen: who asks, for what, and what "always" would allow.
    pub fn asking(&self) -> Option<(String, String, String)> {
        let queue = self.queue();
        let a = queue.front().filter(|a| a.shown.is_some() && !a.reply.is_closed())?;
        Some((sanitize(&a.who), sanitize(&a.what), one_line(&a.key, 80)))
    }

    /// Everyone who waits for an answer.
    pub fn waiting(&self) -> Vec<String> {
        self.queue().iter().filter(|a| !a.reply.is_closed()).map(|a| a.who.clone()).collect()
    }

    /// Treat `line` as the answer to the request on screen. Returns false if it
    /// is not one, so that the user can keep chatting while something waits.
    pub fn answer(&self, line: &str) -> bool {
        let (word, rest) = line.trim().split_once(' ').unwrap_or((line.trim(), ""));
        let answer = match (word.to_lowercase().as_str(), rest) {
            ("y" | "yes", "") => Answer::Yes,
            ("a" | "always", "") => Answer::Always,
            ("n" | "no", why) => Answer::No(why.trim().into()),
            _ => return false,
        };
        let mut queue = self.queue();
        queue.retain(|a| !a.reply.is_closed());
        let Some(shown) = queue.front().and_then(|a| a.shown) else { return false };
        let mut decisions = Vec::new();
        if shown.elapsed() < REACTION_TIME {
            drop(queue);
            self.notice("that request had only just appeared; please answer again");
            return true;
        }
        if let Some(a) = queue.pop_front() {
            // The tool and its path or command, without the changes.
            let head = a.what.trim().lines().take_while(|l| !l.starts_with(['@', '+', '-'])).take(2);
            let what = one_line(&head.collect::<Vec<_>>().join(" "), 100);
            let decision = match &answer {
                Answer::Yes => format!("allowed {}: {what}", a.who),
                Answer::Always => format!("always allowed `{}`; {}: {what}", one_line(&a.key, 80), a.who),
                Answer::No(why) if why.is_empty() => format!("declined {}: {what}", a.who),
                Answer::No(why) => format!("declined {}, {why}: {what}", a.who),
            };
            let always = matches!(answer, Answer::Always);
            let _ = a.reply.send(answer);
            decisions.push(decision);
            // Others may be waiting for the very same permission.
            let same = |b: &Approval| always && b.key == a.key;
            while let Some(b) = queue.iter().position(same).and_then(|i| queue.remove(i)) {
                let _ = b.reply.send(Answer::Yes);
            }
        }
        drop(queue);
        decisions.iter().for_each(|d| self.info(d));
        self.show_next();
        true
    }
}

/// Whose activity is being shown.
pub enum Voice {
    Interface,
    Manager,
    Worker(String),
}

impl Voice {
    fn name(&self) -> &str {
        match self {
            Voice::Interface => "xo",
            Voice::Manager => "manager",
            Voice::Worker(key) => key,
        }
    }
}

/// One agent's view of the screen.
pub struct AgentUi {
    screen: Arc<Screen>,
    voice: Voice,
    /// Streamed text up to the next line break.
    line: String,
}

impl AgentUi {
    pub fn new(screen: Arc<Screen>, voice: Voice) -> Self {
        Self { screen, voice, line: String::new() }
    }

    pub fn flush(&mut self) {
        if let Voice::Interface = self.voice {
            self.screen.update(|v| v.streaming = false);
        }
        let line = std::mem::take(&mut self.line);
        if !line.trim().is_empty() {
            let _ = writeln!(std::io::stdout(), "{}", sanitize(&line));
        }
    }

    /// The interface agent speaks in the chat. The others report in their log,
    /// so that they do not bury the conversation.
    fn note(&self, kind: Kind, text: &str) {
        let name = self.voice.name();
        if let Voice::Interface = self.voice {
            return self.screen.add(kind, text);
        }
        if self.screen.update(|v| v.logs.entry(name.into()).or_default().push(entry(kind, text))) {
            return;
        }
        let indent = if kind == Kind::Info { "  " } else { "" };
        self.screen.add(kind, &format!("{indent}[{name}] {text}"));
    }

    pub fn error(&mut self, text: &str) {
        self.flush();
        self.note(Kind::Error, text);
        if let Voice::Manager = self.voice {
            // Nobody else would tell the user.
            self.screen.update(|v| v.chat.push(entry(Kind::Error, &format!("the manager stopped: {text}"))));
        }
    }

    /// Show what the agent is doing, or that it is idle.
    pub fn doing(&self, what: Option<String>) {
        self.screen.update(|v| {
            match what {
                Some(w) => v.doing.insert(self.voice.name().into(), w),
                None => v.doing.remove(self.voice.name()),
            };
        });
    }
}

impl Drop for AgentUi {
    fn drop(&mut self) {
        self.doing(None);
    }
}

/// A call in words, such as "reading src/main.rs".
fn activity(call: &ToolCall) -> String {
    let verb = match call.name.as_str() {
        "read" => "reading",
        "edit" => "editing",
        "write" => "writing",
        "bash" => "running",
        "ls" => "listing",
        "find" | "grep" | "web_search" => "searching for",
        "web_fetch" => "opening",
        "plan" => "planning",
        name => name,
    };
    let verb = one_line(verb, 40);
    format!("{verb} {}", summary(call))
}

/// The short form of a call: its most telling arguments.
fn summary(call: &ToolCall) -> String {
    let get = |k: &str| call.arguments[k].as_str().map(|s| one_line(s, 120));
    let keys =
        ["action", "command", "pattern", "path", "glob", "rev", "key", "answer", "message", "question", "query", "url"];
    keys.iter().filter_map(|k| get(k)).collect::<Vec<_>>().join(" ")
}

#[async_trait]
impl Ui for AgentUi {
    fn delta(&mut self, text: &str) {
        // Only the interface agent talks to the user. The others' words reach
        // them as messages and reports.
        let Voice::Interface = self.voice else { return };
        let shown = self.screen.update(|v| {
            let text = sanitize(text);
            match v.chat.last_mut() {
                Some(e) if v.streaming => e.text += &text,
                // Models often start with an empty line.
                _ if text.trim().is_empty() => {}
                _ => {
                    v.chat.push(Entry { kind: Kind::Reply, text: text.trim_start().into() });
                    v.streaming = true;
                }
            }
        });
        if shown {
            return;
        }
        self.line.push_str(text);
        if let Some(i) = self.line.rfind('\n') {
            let rest = self.line.split_off(i + 1);
            let lines = std::mem::replace(&mut self.line, rest);
            // The only thing on stdout, so that `xo -p` can be piped.
            let _ = writeln!(std::io::stdout(), "{}", sanitize(lines.trim_end_matches('\n')));
        }
    }

    fn tool_start(&mut self, call: &ToolCall, preview: &str) {
        self.flush();
        self.doing(Some(activity(call)));
        // Plan changes are shown as the plan itself, and messages when they arrive.
        if matches!(call.name.as_str(), "plan" | "tell_user") {
            return;
        }
        if call.name == "tell_manager" && self.screen.view.is_some() {
            return self.note(Kind::Info, "passed on to the manager");
        }
        self.note(Kind::Info, &format!("{} {}", one_line(&call.name, 40), summary(call)));
        if matches!(call.name.as_str(), "write" | "edit") && self.screen.view.is_some() && !preview.is_empty() {
            self.note(Kind::Diff, preview);
        }
    }

    fn tool_end(&mut self, call: &ToolCall, result: &Result<String, String>) {
        self.doing(Some("thinking".into()));
        match result {
            Err(e) => self.note(Kind::Info, &format!("! {}", one_line(e, 200))),
            Ok(text)
                if call.name == "bash" && self.screen.view.is_some() && !matches!(self.voice, Voice::Interface) =>
            {
                self.note(Kind::Info, &tools::clip_tail(text.trim(), 600));
            }
            Ok(_) if matches!(call.name.as_str(), "write" | "edit") => {
                let path = sanitize(call.arguments["path"].as_str().unwrap_or(""));
                self.screen.update(|v| v.changed = Some(path));
            }
            Ok(_) => {}
        }
    }

    async fn confirm(&mut self, key: &str, what: &str) -> Answer {
        self.flush();
        self.screen.ask(self.voice.name(), key, what).await
    }

    fn notice(&mut self, text: &str) {
        self.flush();
        self.note(Kind::Notice, text);
    }

    fn reply_end(&mut self, s: &Stats) {
        self.flush();
        if let Voice::Interface = self.voice {
            let speed = s.tokens_per_sec.map(|t| format!(", {t:.0} tokens/s")).unwrap_or_default();
            self.screen.update(|v| v.usage = format!("{} of {} tokens{speed}", s.used, s.num_ctx));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_escapes() {
        assert_eq!(sanitize("a\x1b[2Kb\rc\n\u{9b}d"), "a[2Kbc\nd");
        assert_eq!(sanitize("rm \u{202e}txt.a\u{2066} é 👩‍💻"), "rm \u{fffd}txt.a\u{fffd} é 👩‍💻");
    }

    #[tokio::test]
    async fn approvals_take_turns_and_leave_chat_alone() {
        let screen = Arc::new(Screen::window());
        let shown = || screen.asking().map(|(_, _, key)| key).unwrap_or_default();
        assert!(!screen.answer("y"), "nothing is waiting");
        let ask = |key: &'static str| {
            let s = screen.clone();
            tokio::spawn(async move { s.ask("step", key, "$ run").await })
        };
        let first = ask("k1");
        tokio::time::sleep(Duration::from_millis(20)).await;
        let gone = ask("k2");
        let third = ask("k3");
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!((shown().as_str(), screen.waiting().len()), ("k1", 3), "only one at a time");
        assert!(screen.answer("y") && !first.is_finished(), "too fast to be meant");
        gone.abort();
        tokio::time::sleep(REACTION_TIME).await;
        assert!(!screen.answer("yes, and also add tests"), "chat");
        assert!(screen.answer("n use make"));
        assert_eq!(first.await.unwrap(), Answer::No("use make".into()));
        assert_eq!(shown(), "k3", "a cancelled request is skipped");
        assert!(screen.transcript().contains("declined step, use make: $ run"));
        tokio::time::sleep(REACTION_TIME).await;
        let same = ask("k3");
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(screen.answer("a"));
        assert_eq!(third.await.unwrap(), Answer::Always);
        assert_eq!(same.await.unwrap(), Answer::Yes, "the same permission is not asked for twice");
        // The step of the request on screen is removed.
        let (shown_one, next) = (ask("k4"), ask("k5"));
        tokio::time::sleep(Duration::from_millis(20)).await;
        shown_one.abort();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!((shown().as_str(), screen.waiting().len()), ("k5", 1));
        next.abort();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(screen.asking().is_none() && screen.waiting().is_empty());
    }

    #[test]
    fn workers_do_not_interrupt_the_chat() {
        let screen = Arc::new(Screen::window());
        let mut xo = AgentUi::new(screen.clone(), Voice::Interface);
        let mut worker = AgentUi::new(screen.clone(), Voice::Worker("a".into()));
        let call =
            |name: &str| ToolCall { id: "1".into(), name: name.into(), arguments: serde_json::json!({"path": "x"}) };
        xo.delta("\n");
        xo.delta("hel");
        worker.tool_start(&call("edit"), "+new");
        xo.delta("lo");
        assert_eq!(screen.view().unwrap().doing["a"], "editing x");
        xo.flush();
        xo.delta("again");
        let view = screen.view().unwrap();
        assert_eq!(view.chat.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(), ["hello", "again"]);
        assert_eq!(view.logs["a"].iter().map(|e| e.kind).collect::<Vec<_>>(), [Kind::Info, Kind::Diff]);
        drop(view);
        drop(worker);
        assert!(!screen.view().unwrap().doing.contains_key("a"));
    }
}
