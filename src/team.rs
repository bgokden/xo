//! The team: an interface agent that talks to the user, a
//! manager that owns the plan, and workers that carry out its steps.
//!
//! Each runs as its own task and they only communicate through messages, so the
//! user can always talk to the interface agent. Starting steps, limits and file
//! ownership are plain code here; models only make the decisions.
mod review;
mod talk;
#[cfg(test)]
mod tests;
mod work;

pub use talk::ago;
use talk::*;

use crate::agent::{Agent, Check, OUT_OF_STEPS, Outcome, Shared, Ui};
use crate::config::Config;
use crate::history::{History, State, listed};
use crate::mail::{Activity, Busy, Inbox, Outbox, channel};
use crate::memory::Memory;
use crate::models::Role;
use crate::notes::{MAX_NOTE, Note, Notes, Source};
use crate::plan::{Plan, Reach, Size, Status, Step};
use crate::prompt;
use crate::recall;
use crate::session::{Session, Words};
use crate::snapshot::Snapshot;
use crate::target::Target;
use crate::tools::{About, Access, Claim, Ctx, Form, Tool, clip_head, clip_tail};
use crate::types::Message;
use crate::ui::{AgentUi, Screen, Voice};
use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use tokio::sync::{Notify, oneshot};
use tokio::task::AbortHandle;

/// What every agent is made from.
#[derive(Clone)]
pub struct Setup {
    pub cfg: Config,
    pub shared: Arc<Shared>,
    /// A model that is known to work, until an agent picks its own.
    pub target: Target,
    pub ctx: Ctx,
    /// Project instructions and environment, added to every system prompt.
    pub context: String,
    pub tools: Vec<Arc<dyn Tool>>,
    pub screen: Arc<Screen>,
    /// Whether someone is there to answer questions.
    pub attended: bool,
    /// Have the manager plan every request, instead of trying one worker first.
    pub plan_first: bool,
}

#[derive(Default)]
struct Board {
    plan: Plan,
    /// Notes that the interface agent has seen.
    recalled: HashSet<u32>,
    /// The user wants to look at the plan before work starts.
    paused: bool,
    workers: HashMap<String, AbortHandle>,
    /// What waiting workers want to know, by step.
    questions: HashMap<String, Question>,
    /// Steps that need a file another step is changing, and that file.
    blocked: HashMap<String, String>,
    /// Finished steps the manager has not been told about.
    news: Vec<String>,
    /// The manager has written to the user in its current turn.
    told_user: bool,
    /// The user's latest messages, word for word, not yet passed on.
    said: Vec<String>,
    /// The user's words behind the current work.
    request: String,
    /// Everything the user asked for since the current work began.
    asked: String,
    /// The project as it was before the current work.
    before: Option<State>,
    /// The current work has had its second look.
    looked: bool,
    /// The user interrupted the interface agent, which does not know it yet.
    interrupted: bool,
    /// The user's latest message has not been passed on or settled otherwise.
    unsettled: bool,
    /// The manager has not dealt with the request yet.
    unplanned: bool,
    /// An agent gave up since the user's latest message.
    trouble: bool,
    /// Failed attempts of any kind at the current request.
    retries: usize,
    /// Steps in a row that ran out of model calls. That is more serious than other failures, because it is slow and
    /// expensive, and because each one builds on what the one before left unfinished.
    exhausted: usize,
    /// The project as the last successful step left it, or as it was before the request. None if other steps were
    /// changing files at that moment.
    sound: Option<State>,
    /// A step that has ended and whose state is being saved or put back. Nothing starts until it is gone.
    settling: Option<String>,
    /// The project as it was when a check last passed, by command.
    passed: HashMap<String, Snapshot>,
    /// Checks that were run again since the last real work. Files can also
    /// change for other reasons, and that must not go on forever.
    rechecked: HashSet<String>,
    /// A request that a worker got directly. The manager has not heard of it.
    direct: Option<String>,
    /// The project as it was when a step was put off.
    put_off: HashMap<String, Snapshot>,
}

impl Board {
    /// Nothing starts until the user says so.
    fn on_hold(&self) -> bool {
        self.paused || self.gave_up()
    }

    fn gave_up(&self) -> bool {
        self.retries >= MAX_RETRIES || self.exhausted >= MAX_EXHAUSTED
    }

    /// No step is running or waiting.
    fn is_over(&self) -> bool {
        self.workers.is_empty() && (self.plan.is_empty() || self.plan.is_complete())
    }

    fn is_settling(&self) -> bool {
        self.settling.as_ref().is_some_and(|key| self.workers.contains_key(key))
    }
}

struct Question {
    text: String,
    reply: oneshot::Sender<(String, Busy)>,
    /// The user has been asked, so there is nothing to do until they reply.
    with_user: bool,
}

pub struct Team {
    history: History,
    notes: Option<Arc<Notes>>,
    setup: Setup,
    activity: Activity,
    board: Mutex<Board>,
    /// Where the manager's, workers' and plan's transcripts go.
    records: PathBuf,
    plan_log: Mutex<Session>,
    to_interface: Outbox,
    to_manager: Outbox,
    cancel_interface: Notify,
    cancel_manager: Notify,
    agents: Mutex<Vec<AbortHandle>>,
}

/// Saved conversations to continue.
#[derive(Default)]
pub struct Saved {
    pub interface: Memory,
    pub manager: Memory,
    pub plan: Plan,
    pub words: Words,
}

impl Saved {
    /// Load the conversation at `path` together with its manager and plan.
    pub fn open(path: PathBuf) -> Result<(Session, Self)> {
        let (session, interface) = Session::open(path)?;
        let records = session.records();
        // A session without any work has no manager or plan yet.
        let manager = Session::open(records.join("manager.jsonl")).map(|(_, m)| m).unwrap_or_default();
        let log = records.join("plan.jsonl");
        let plan = Session::last_plan(&log).unwrap_or_default();
        let words = Session::last_words(&log).unwrap_or_default();
        Ok((session, Self { interface, manager, plan, words }))
    }
}

impl Team {
    pub fn start(setup: Setup, session: Session, saved: Saved) -> Arc<Self> {
        let activity = Activity::default();
        let (to_interface, interface_inbox) = channel(&activity);
        let (to_manager, manager_inbox) = channel(&activity);
        let mut plan = saved.plan;
        plan.reset_active();
        setup.screen.plan(&plan, false);
        let paused = plan.has_ready();
        let records = session.records();
        let history = History::new(setup.ctx.cwd.clone(), session.path.parent().unwrap_or(&records));
        let folder = session.path.parent().unwrap_or(&records).to_path_buf();
        let notes = setup.cfg.notes.then(|| Arc::new(Notes::new(setup.ctx.cwd.clone(), &folder)));
        let Words { request, asked } = saved.words;
        let manager_session = Session::at(records.join("manager.jsonl"));
        let team = Arc::new(Self {
            activity,
            board: Mutex::new(Board { plan, paused, request, asked, ..Default::default() }),
            plan_log: Mutex::new(Session::at(records.join("plan.jsonl"))),
            records,
            to_interface,
            to_manager,
            cancel_interface: Notify::new(),
            cancel_manager: Notify::new(),
            agents: Default::default(),
            history,
            notes,
            setup,
        });

        let mut interface = team.agent(Role::Interface, prompt::INTERFACE, session);
        interface.memory = saved.interface;
        // An agent's own tools come first, because that is what it is there for.
        interface.tools.insert(0, Arc::new(TellManager(team.clone())));
        interface.tools.push(Arc::new(SearchHistory(folder.to_path_buf())));
        if let Some(notes) = &team.notes {
            interface.tools.push(Arc::new(Remember(notes.clone())));
            interface.system += prompt::REMEMBERING;
        }
        if !team.setup.attended {
            interface.system += prompt::UNATTENDED;
        }
        let mut manager = team.agent(Role::Manager, prompt::MANAGER, manager_session);
        manager.memory = saved.manager;
        let own: [Arc<dyn Tool>; 3] =
            [Arc::new(EditPlan(team.clone())), Arc::new(TellUser(team.clone())), Arc::new(AnswerWorker(team.clone()))];
        manager.tools.splice(0..0, own);

        let i = tokio::spawn(team.clone().serve(interface, interface_inbox, Voice::Interface));
        let m = tokio::spawn(team.clone().serve(manager, manager_inbox, Voice::Manager));
        *team.agents.lock().unwrap() = vec![i.abort_handle(), m.abort_handle()];
        team
    }

    fn board(&self) -> MutexGuard<'_, Board> {
        // Nothing panics halfway through a change, so the data is sound.
        self.board.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// An agent that can look but not touch, and always sees the plan.
    fn agent(self: &Arc<Self>, role: Role, instructions: &str, session: Session) -> Agent {
        let s = &self.setup;
        let team = Arc::downgrade(self);
        Agent {
            shared: s.shared.clone(),
            role,
            target: s.target.clone(),
            system: format!("{instructions}{}", s.context),
            tools: s.tools.iter().filter(|t| t.read_only()).cloned().collect(),
            ctx: Ctx { seen: Default::default(), about: self.about(), ..s.ctx.clone() },
            session,
            memory: Memory::default(),
            density: 1.0,
            max_steps: s.cfg.max_steps,
            work: Default::default(),
            turn_over: false,
            inbox: None,
            pinned: Some(Arc::new(move || team.upgrade().map_or(String::new(), |t| t.pinned()))),
        }
    }

    /// Tells an agent what is known about a file, each note once.
    fn about(&self) -> Option<About> {
        let (notes, told) = (self.notes.clone()?, Mutex::new(HashSet::new()));
        Some(Arc::new(move |file| {
            let mut found = notes.about(&[file.into()]);
            let mut told = told.lock().unwrap_or_else(|e| e.into_inner());
            found.retain(|n| told.insert(n.id));
            notes.section(&found)
        }))
    }

    /// Notes that may matter for `request` or are about `files`.
    async fn recall(&self, request: &str, files: &[String]) -> Vec<Note> {
        let Some(notes) = self.notes.clone().filter(|n| !n.all().is_empty()) else { return vec![] };
        let (request, files) = (request.to_string(), files.to_vec());
        // This calculates, so it must not hold up the other agents.
        tokio::task::spawn_blocking(move || notes.relevant(&request, &files)).await.unwrap_or_default()
    }

    /// Messages that were folded into the summary and fit what the user says now.
    async fn earlier(&self, text: &str, agent: &Agent) -> String {
        const SHOWN: usize = 3;
        let (text, path, window) = (text.to_string(), agent.session.path.clone(), agent.memory.window.len());
        let find = move || recall::search(&text, &recall::folded(&path, window), SHOWN);
        let found = tokio::task::spawn_blocking(find).await.unwrap_or_default();
        if found.is_empty() {
            return String::new();
        }
        let lines: Vec<_> = found.iter().map(recall::Said::line).collect();
        format!("{}{}\n{}", recall::EARLIER, prompt::EARLIER, lines.join("\n"))
    }

    fn section(&self, found: &[Note]) -> String {
        self.notes.as_ref().map_or(String::new(), |n| n.section(found))
    }

    fn pinned(&self) -> String {
        let b = self.board();
        if b.plan.is_empty() {
            return String::new();
        }
        let paused = if b.on_hold() { "\nPaused: nothing starts until the user types /go." } else { "" };
        format!("[Current state of the plan]\n{}{paused}", b.plan.render())
    }

    /// The life of the interface agent or the manager: handle messages forever.
    async fn serve(self: Arc<Self>, mut agent: Agent, inbox: Inbox, voice: Voice) {
        let mut ui = AgentUi::new(self.setup.screen.clone(), voice);
        let is_manager = agent.role == Role::Manager;
        let cancel = if is_manager { &self.cancel_manager } else { &self.cancel_interface };
        agent.inbox = Some(inbox);
        loop {
            let Some(text) = agent.inbox.as_mut().unwrap().next().await else { return };
            if is_manager {
                self.board().told_user = false;
            }
            ui.doing(Some("thinking".into()));
            let finished = tokio::select! {
                _ = self.turn(&mut agent, &text, &mut ui) => true,
                _ = cancel.notified() => false,
            };
            ui.flush();
            ui.doing(None);
            if !finished {
                ui.notice("stopped");
                if !is_manager {
                    self.forget_interrupted(agent.inbox.as_mut().unwrap());
                }
            }
            agent.inbox.as_mut().unwrap().done();
        }
    }

    /// The user took back what they said, except for messages that were not read yet.
    fn forget_interrupted(&self, inbox: &mut Inbox) {
        let mut b = self.board();
        b.said.retain(|said| inbox.is_waiting(said));
        b.unsettled = !b.said.is_empty();
        b.interrupted = true;
    }

    /// One turn of the interface agent or the manager, and a check that it did
    /// not forget to act. A small model may say it passes something on, or
    /// starts working, without calling the tool that does it.
    async fn turn(self: &Arc<Self>, agent: &mut Agent, text: &str, ui: &mut AgentUi) {
        let is_manager = agent.role == Role::Manager;
        let from_user = !is_manager && self.board().unsettled;
        let words = text;
        let mut text = text.to_string();
        if from_user {
            let mut found = self.recall(&text, &[]).await;
            found.retain(|n| self.board().recalled.insert(n.id));
            // Before the notes, because those may be long.
            text += &self.earlier(&text, agent).await;
            text += &self.section(&found);
        }
        if !is_manager && std::mem::take(&mut self.board().interrupted) {
            text.insert_str(0, prompt::INTERRUPTED);
        }
        let last_note = self.last_note();
        let outcome = agent.run(&text, ui).await;
        ui.flush();
        let (answer, stopped) = match outcome {
            Ok(Outcome::Answer(text)) => (text, None),
            Ok(Outcome::Stopped(why)) => (String::new(), Some(why)),
            Err(e) => return self.trouble(is_manager, &format!("{e:#}"), ui),
        };
        let mut acted =
            if is_manager { self.settle_plan(agent, ui).await } else { self.settle_message(agent, ui).await };
        if from_user && self.last_note() == last_note {
            self.note_rule(words, ui).await;
        }
        // With another message waiting, the manager's next turn takes care of these.
        if is_manager && !agent.inbox.as_mut().is_some_and(Inbox::has_next) {
            self.settle_questions(agent).await;
            acted |= self.settle_stuck(agent, ui).await;
        }
        match stopped {
            Some(why) if !acted => self.trouble(is_manager, &why, ui),
            _ if is_manager => self.manager_rested(&answer),
            _ => {}
        }
        if is_manager {
            // The user may have lifted the limit on retries with a new message.
            self.dispatch().await;
        }
    }

    fn last_note(&self) -> Option<u32> {
        self.notes.as_ref()?.all().iter().map(|n| n.id).max()
    }

    /// Pass the user's message on if it needs work and the interface agent did
    /// not do so. Returns whether it was passed on here.
    async fn settle_message(self: &Arc<Self>, agent: &Agent, ui: &mut AgentUi) -> bool {
        if !self.board().unsettled {
            return false;
        }
        let choice = agent.choose(prompt::MESSAGE_CHECK, &["pass_on", "wait_for_user", "answered"]).await;
        self.board().unsettled = false;
        // When in doubt, pass it on: the manager can still decide to do nothing.
        if choice.is_some_and(|c| c != "pass_on") {
            return false;
        }
        ui.notice("passed on to the manager");
        self.pass_on("The user wants this done:").await;
        true
    }

    /// Have the manager deal with a request that it left without a plan.
    /// Returns whether a plan was made here.
    async fn settle_plan(&self, agent: &mut Agent, ui: &mut AgentUi) -> bool {
        if !self.board().unplanned {
            return false;
        }
        let choice = agent.choose(prompt::PLAN_CHECK, &["make_plan", "wait_for_user", "nothing_to_do"]).await;
        match choice.as_deref() {
            // The request stays open, since nothing was done about it.
            Some("wait_for_user") => false,
            Some("nothing_to_do") => {
                self.board().unplanned = false;
                false
            }
            _ => {
                agent.act("plan", ui).await;
                !self.board().unplanned
            }
        }
    }

    /// See that no worker waits for an answer that nobody is working on.
    async fn settle_questions(&self, agent: &Agent) {
        let open: Vec<_> = {
            let b = self.board();
            b.questions.iter().filter(|(_, q)| !q.with_user).map(|(k, q)| (k.clone(), q.text.clone())).collect()
        };
        for (key, question) in open {
            let ask = format!("{}\n\nThe question from `{key}`:\n{question}", prompt::QUESTION_CHECK);
            let next = json!({"type": "string", "enum": ["wait_for_user", "answer"]});
            let schema = object(json!({"next": next, "answer": {"type": "string"}}));
            let choice = agent.ask_json(&[Message::new("user", ask)], &schema).await.unwrap_or_default();
            if choice["next"] == "wait_for_user" && self.setup.attended {
                let mut b = self.board();
                let told = b.told_user;
                if let Some(q) = b.questions.get_mut(&key) {
                    q.with_user = true;
                    if !told {
                        let text =
                            format!("[Message from the manager]\nThe worker on `{key}` asks the user: {question}");
                        self.to_interface.send(text);
                    }
                }
                continue;
            }
            let answer = choice["answer"].as_str().map(str::trim).filter(|a| !a.is_empty());
            self.reply(&key, answer.unwrap_or(prompt::NO_ANSWER));
        }
    }

    /// Answer a waiting worker. Returns false if it does not wait.
    fn reply(&self, key: &str, answer: &str) -> bool {
        let question = self.board().questions.remove(key);
        question.map(|q| q.reply.send((answer.into(), self.activity.start()))).is_some()
    }

    fn is_stuck(&self) -> bool {
        let b = self.board();
        b.workers.is_empty() && b.plan.is_stuck()
    }

    /// Have the manager deal with failed steps it left behind. Returns whether
    /// the plan was changed here.
    async fn settle_stuck(&self, agent: &mut Agent, ui: &mut AgentUi) -> bool {
        if !self.is_stuck() || self.board().told_user {
            return false;
        }
        if agent.choose(prompt::STUCK_CHECK, &["change_plan", "tell_user"]).await.as_deref() == Some("change_plan") {
            agent.act("plan", ui).await;
        }
        !self.is_stuck()
    }

    /// Tell the manager something, and what it has missed so far.
    fn tell_manager(&self, text: &str) {
        self.to_manager.send(self.missed() + text);
    }

    /// The request that the manager has not heard of.
    fn missed(&self) -> String {
        let missed = self.board().direct.take();
        missed.map(|m| format!("[A worker got this request directly]\n{m}\n\n")).unwrap_or_default()
    }

    /// Hand over a request together with the user's own words. One worker gets
    /// new work. The manager gets the rest: anything that concerns work in
    /// progress, and plans that the user wants to see first.
    ///
    /// Returns what became of it, for the interface agent.
    async fn pass_on(self: &Arc<Self>, message: &str) -> &'static str {
        {
            let b = self.board();
            let mut steps = b.plan.steps().iter();
            let handled = !b.plan.is_empty() && steps.all(|s| s.whole && s.status != Status::Failed);
            if b.said.is_empty() && handled && !b.unplanned {
                // The same request again, although a worker has it or is done.
                return if b.plan.is_complete() { prompt::ALREADY_DONE } else { prompt::ALREADY_RUNNING };
            }
        }
        let Some(text) = self.start_directly(message) else {
            self.dispatch().await;
            return prompt::PASSED_ON;
        };
        let request = self.board().request.clone();
        let found = self.recall(&request, &[]).await;
        self.tell_manager(&(text + &self.section(&found)));
        prompt::PASSED_ON
    }

    /// Returns the message for the manager if it is one for the manager.
    fn start_directly(&self, message: &str) -> Option<String> {
        let mut b = self.board();
        let idle = b.plan.is_complete() || b.plan.is_empty();
        let direct = idle && b.workers.is_empty() && !b.unplanned && !b.paused && !self.setup.plan_first;
        let said = std::mem::take(&mut b.said).join("\n");
        b.unsettled = false;
        if idle && !b.unplanned && !said.is_empty() {
            // New work, not a change to work in progress.
            (b.before, b.looked) = (None, false);
            b.asked.clear();
        }
        if !said.is_empty() {
            b.request = clip_tail(&said, 4000);
            b.unplanned = true;
            (b.retries, b.exhausted) = (0, 0);
            // This may be the reply to a worker's question.
            b.questions.values_mut().for_each(|q| q.with_user = false);
        }
        let words = if said.is_empty() { String::new() } else { format!("\n\nThe user's exact words:\n{said}") };
        if !said.is_empty() {
            b.asked += &format!("{message}{words}\n\n");
            let words = Words { request: b.request.clone(), asked: b.asked.clone() };
            if let Err(e) = self.plan_log.lock().unwrap().words(words) {
                self.setup.screen.notice(&format!("could not save the request: {e}"));
            }
        }
        if direct && !said.is_empty() {
            let request = format!("{message}{words}");
            let step = Step {
                key: "work".into(),
                title: clip_line(&said, 80),
                description: request.clone(),
                size: Size::Large,
                whole: true,
                ..Default::default()
            };
            if b.plan.add(vec![step]).is_ok() {
                b.unplanned = false;
                b.direct = Some(request);
                return None;
            }
        }
        Some(format!("[Message from the interface agent]\n{message}{words}"))
    }

    fn trouble(&self, is_manager: bool, why: &str, ui: &mut AgentUi) {
        self.board().trouble = true;
        ui.error(why);
        if is_manager {
            let waiting: Vec<_> = self.board().questions.keys().cloned().collect();
            waiting.iter().for_each(|key| {
                self.reply(key, prompt::NO_ANSWER);
            });
            self.to_interface.send(format!("[System] The manager stopped working: {why}. Tell the user."));
        }
    }

    /// The manager ended its turn. Its words only matter when nothing else is
    /// going to happen; while steps run, there is nothing to report yet.
    fn manager_rested(&self, text: &str) {
        let b = self.board();
        let working = !b.workers.is_empty() || (b.on_hold() && b.plan.has_ready());
        let told = b.told_user;
        let silent = b.is_over() && text.is_empty();
        drop(b);
        let stuck = self.is_stuck();
        if !working && !told && (stuck || silent || !text.is_empty()) {
            let state = if stuck || silent { format!("\n\n{}", self.describe_plan()) } else { String::new() };
            self.to_interface.send(format!("[Message from the manager]\n{text}{state}"));
        }
    }

    // What the user can do directly.

    pub fn user_says(&self, text: &str) {
        self.setup.ctx.links.add_from(text);
        {
            let mut b = self.board();
            b.said.push(text.into());
            b.unsettled = true;
            b.trouble = false;
        }
        self.to_interface.send(text);
    }

    /// Hold back new steps until `go`.
    pub fn pause(&self) {
        self.board().paused = true;
    }

    pub fn is_paused(&self) -> bool {
        self.board().on_hold()
    }

    pub async fn go(self: &Arc<Self>) {
        {
            let mut b = self.board();
            (b.paused, b.retries, b.exhausted) = (false, 0, 0);
        }
        self.dispatch().await;
    }

    pub fn interrupt_interface(&self) {
        self.cancel_interface.notify_waiters();
    }

    /// Stop the manager and all workers. Unfinished steps can be resumed.
    pub fn stop(self: &Arc<Self>) {
        self.cancel_manager.notify_waiters();
        let mut b = self.board();
        let workers = b.workers.drain().map(|(_, w)| w).collect();
        self.abort(workers);
        b.questions.clear();
        b.blocked.clear();
        b.plan.reset_active();
        b.paused = b.plan.has_ready();
        self.save(&b.plan);
    }

    /// End these workers. If they were the last ones, later changes are the user's.
    fn abort(self: &Arc<Self>, workers: Vec<AbortHandle>) {
        if workers.is_empty() {
            return;
        }
        workers.iter().for_each(|w| w.abort());
        let team = self.clone();
        tokio::spawn(async move {
            while !workers.iter().all(|w| w.is_finished()) {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            if team.running() == 0 {
                team.history.close().await;
            }
        });
    }

    pub fn clear_plan(self: &Arc<Self>) {
        self.stop();
        let mut b = self.board();
        b.plan = Plan::default();
        b.unplanned = false;
        b.paused = false;
        self.save(&b.plan);
    }

    /// End everything, before starting over.
    pub fn dismiss(self: &Arc<Self>) {
        self.stop();
        self.agents.lock().unwrap().drain(..).for_each(|a| a.abort());
    }

    /// Finished steps whose check was not run.
    pub fn unverified(&self) -> Option<String> {
        let steps = self.board().plan.unverified().join(", ");
        (!steps.is_empty()).then_some(steps)
    }

    pub fn describe_plan(&self) -> String {
        self.board().plan.render()
    }

    /// Take back the changes of the latest request, or with `redo` bring them
    /// back. `force` also overwrites what the user changed since.
    pub async fn undo(self: &Arc<Self>, redo: bool, force: bool) -> Result<String> {
        if self.running() > 0 {
            bail!("steps are still running; /stop stops them");
        }
        if redo {
            return self.history.redo(force).await;
        }
        let text = self.history.undo(force).await?;
        if !self.board().plan.is_complete() {
            // Its steps would build on work that is gone.
            self.clear_plan();
        }
        Ok(text)
    }

    /// Running steps, for a status line.
    pub fn running(&self) -> usize {
        self.board().workers.len()
    }

    /// Wait until all agents are idle. Returns whether everything the user
    /// asked for was dealt with.
    pub async fn settled(&self) -> bool {
        self.activity.settled().await;
        let b = self.board();
        b.plan.is_complete() && !b.unplanned && !b.trouble
    }

    /// Record a changed plan and show it.
    fn save(&self, plan: &Plan) {
        self.setup.screen.plan(plan, false);
        if let Err(e) = self.plan_log.lock().unwrap().plan(plan) {
            self.setup.screen.notice(&format!("could not save the plan: {e}"));
        }
    }

    // Scheduling.

    /// Start every step that can start now.
    async fn dispatch(self: &Arc<Self>) {
        let limit = match self.setup.cfg.max_workers {
            Some(n) => n.max(1),
            None => {
                let models = self.setup.shared.models.lock().await;
                // A local server handles one request at a time by default.
                if models.candidates(Role::Worker).iter().any(|c| !models.is_hosted(c)) { 1 } else { 4 }
            }
        };
        let starts = |b: &Board| !b.on_hold() && !b.is_settling() && b.plan.has_ready();
        let first = {
            let b = self.board();
            starts(&b) && b.before.is_none() && !b.looked
        };
        let before = if first { self.first_save().await.map(Some) } else { Ok(None) };
        let before = before.unwrap_or_else(|e| {
            self.setup.screen.notice(&format!("no /undo and no second look at this work: {e:#}"));
            None
        });
        let mut b = self.board();
        if !starts(&b) {
            return;
        }
        if b.before.is_none()
            && let Some(before) = before
        {
            self.history.begin(&clip_line(&b.request, 60), before.clone());
            b.sound = Some(before.clone());
            b.before = Some(before);
        }
        // A worker that waits for an answer leaves its place to others.
        let limit = limit + b.questions.len();
        let steps = b.plan.start_next(limit);
        if steps.is_empty() {
            return;
        }
        self.history.reopen();
        self.save(&b.plan);
        for step in steps {
            let key = step.key.clone();
            let prompt = b.plan.worker_prompt(&step, &b.request);
            let work = self.clone().work(step, prompt, self.activity.start());
            b.workers.insert(key, tokio::spawn(work).abort_handle());
        }
    }

    /// The state before a request. In a new, large project this takes a while, and work waits for it.
    async fn first_save(&self) -> Result<State> {
        let save = self.history.save();
        tokio::pin!(save);
        tokio::select! {
            done = &mut save => done,
            _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {
                self.setup.screen.info("saving the files for /undo; the first time takes longer in a large project");
                save.await
            }
        }
    }

    /// Carry out one step. Boxed because it leads to more steps being started.
    fn work(self: Arc<Self>, step: Step, mut prompt: String, busy: Busy) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        Box::pin(async move {
            let mut ui = AgentUi::new(self.setup.screen.clone(), Voice::Worker(step.key.clone()));
            ui.doing(Some("starting".into()));
            ui.notice(&format!("started: {}", step.title));
            let before = self.board().put_off.remove(&step.key);
            if let Some(before) = before
                && let Some(files) = before.changes(&self.snapshot().await)
            {
                prompt += &format!("\n# Files that others changed since that attempt\n{files}\nRead them again.\n");
            }
            let request = self.board().request.clone();
            let found =
                self.recall(&format!("{request}\n{}", if step.whole { "" } else { &step.title }), &step.files).await;
            // Commands can change files too. Without a shell, the report has everything.
            let start = if step.reach() == Reach::Everything { Some(self.snapshot().await) } else { None };
            let (ok, report) = self.carry_out(&step, prompt, &self.section(&found), &mut ui).await;
            if self.postpone(&step.key, &report, &mut ui).await {
                self.dispatch().await;
                return drop(busy);
            }
            if step.whole && report.starts_with(SPLIT) {
                ui.notice("this has parts that can be done at the same time, so the manager plans it");
                self.split(&step.key, &report);
                return drop(busy);
            }
            ui.notice(if ok { "done" } else { "failed" });
            if let Some((_, files)) = report.rsplit_once(CHANGED) {
                ui.notice(&format!("changed {files}"));
            }
            let changed = match start {
                Some(start) => start.changes(&self.snapshot().await).is_some(),
                None => report.contains(CHANGED),
            };
            if ok && changed {
                self.succeeded(&step.key).await;
            }
            self.finish(&step.key, ok, &report, &mut ui).await;
            drop(busy);
        })
    }

    /// Have the manager make a plan out of what one worker was to do.
    fn split(&self, key: &str, report: &str) {
        {
            let mut b = self.board();
            b.workers.remove(key);
            b.questions.remove(key);
            if b.plan.remove(&[key.into()]).is_err() {
                return;
            }
            b.unplanned = true;
            self.save(&b.plan);
        }
        self.tell_manager(&format!("[The worker suggests to split it and changed nothing on purpose]\n{report}"));
    }

    /// If the step needs a file that another one is changing, let it continue
    /// later. Returns whether that is so.
    async fn postpone(&self, key: &str, report: &str, ui: &mut AgentUi) -> bool {
        if !self.board().blocked.contains_key(key) {
            return false;
        }
        let now = self.snapshot().await;
        let mut b = self.board();
        let Some(path) = b.blocked.remove(key) else { return false };
        b.workers.remove(key);
        b.questions.remove(key);
        b.plan.postpone(key, &path, report);
        b.put_off.insert(key.into(), now);
        self.save(&b.plan);
        drop(b);
        ui.notice(&format!("continues when {path} is free"));
        true
    }

    async fn snapshot(&self) -> Snapshot {
        let own = self.records.parent().and_then(|p| p.canonicalize().ok());
        Snapshot::take(self.setup.ctx.cwd.clone(), own).await
    }

    /// Note a failed attempt. Returns whether there may be another one. The
    /// limit is for the whole request, however the manager changes the plan.
    fn retry(&self) -> bool {
        let mut b = self.board();
        let gave_up = b.gave_up();
        b.retries += 1;
        self.tell_if_given_up(&b, gave_up);
        !b.gave_up()
    }

    fn tell_if_given_up(&self, b: &Board, before: bool) {
        if b.gave_up() && !before {
            self.to_interface.send(format!(
                "[System] {} attempts at this request have failed, so nothing new starts. Tell the user what \
                 keeps failing, and that they can type /go to continue, /undo to take back the \
                 changes, or say what to do instead.",
                b.retries
            ));
        }
    }

    /// A step ran out of model calls. After the second one in a row, the next starts from files without their
    /// unfinished changes. Returns what to add to the report.
    async fn exhausted(&self, key: &str, ui: &mut AgentUi) -> Option<String> {
        let sound = {
            let mut b = self.board();
            let gave_up = b.gave_up();
            b.exhausted += 1;
            b.retries += 1;
            self.tell_if_given_up(&b, gave_up);
            // The changes of others must stay.
            if b.exhausted != START_OVER || b.workers.keys().any(|k| k != key) {
                return None;
            }
            b.settling = Some(key.into());
            b.sound.clone()?
        };
        match self.history.restore(&sound).await {
            Ok(files) if files.is_empty() => None,
            Ok(files) => {
                let files = listed(&files);
                ui.notice(&format!(
                    "{START_OVER} attempts ran out of steps, so the next one starts over: put back {files}"
                ));
                Some(format!("{}\nPut back: {files}", prompt::START_OVER))
            }
            Err(e) => {
                ui.notice(&format!("could not put the files back: {e:#}"));
                None
            }
        }
    }

    /// Remember what a successful step that changed something left behind, so that later failures cannot cost it.
    async fn succeeded(&self, key: &str) {
        {
            let mut b = self.board();
            b.exhausted = 0;
            b.sound = None;
            if b.workers.keys().any(|k| k != key) {
                return;
            }
            b.settling = Some(key.into());
        }
        let now = self.history.save().await.ok();
        self.board().sound = now;
    }

    pub fn notes(&self) -> Result<&Arc<Notes>> {
        self.notes.as_ref().context("notes are turned off in the settings")
    }
}

/// How a report starts when the work should be divided.
const SPLIT: &str = "SPLIT";

/// Failed attempts at one request before the user has to decide.
const MAX_RETRIES: usize = 10;

/// Steps in a row that ran out of model calls, before the next one starts over.
const START_OVER: usize = 2;

/// The same, before the user has to decide.
const MAX_EXHAUSTED: usize = START_OVER + 1;

/// Comes before the files that a step changed, in its report.
const CHANGED: &str = "\n\nFiles changed: ";

/// The same for the commands it ran.
const COMMANDS: &str = "\n\nCommands run: ";

fn report_of(s: &Step) -> String {
    let status = if s.status == Status::Done { "done" } else { "FAILED" };
    format!("## {} ({status})\n{}", s.key, s.result)
}
