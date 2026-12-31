//! The team: an interface agent that talks to the user, a
//! manager that owns the plan, and workers that carry out its steps.
//!
//! Each runs as its own task and they only communicate through messages, so the
//! user can always talk to the interface agent. Starting steps, limits and file
//! ownership are plain code here; models only make the decisions.
use crate::agent::{Agent, Check, OUT_OF_STEPS, Outcome, Shared, Ui};
use crate::config::Config;
use crate::history::{History, State, listed};
use crate::mail::{Activity, Busy, Inbox, Outbox, channel};
use crate::memory::Memory;
use crate::models::Role;
use crate::notes::{Note, Notes, Source};
use crate::plan::{Plan, Reach, Size, Status, Step};
use crate::prompt;
use crate::recall;
use crate::session::Session;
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
}

impl Saved {
    /// Load the conversation at `path` together with its manager and plan.
    pub fn open(path: PathBuf) -> Result<(Session, Self)> {
        let (session, interface) = Session::open(path)?;
        let records = session.records();
        // A session without any work has no manager or plan yet.
        let manager = Session::open(records.join("manager.jsonl")).map(|(_, m)| m).unwrap_or_default();
        let plan = Session::last_plan(&records.join("plan.jsonl")).unwrap_or_default();
        Ok((session, Self { interface, manager, plan }))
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
        let manager_session = Session::at(records.join("manager.jsonl"));
        let team = Arc::new(Self {
            activity,
            board: Mutex::new(Board { plan, paused, ..Default::default() }),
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
            }
            agent.inbox.as_mut().unwrap().done();
        }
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

    /// Save a lasting rule in the user's message. This is a question of its own, because small models answer it well
    /// but hardly ever think of `remember`. The note has the user's own words, because models invent reasons.
    async fn note_rule(self: &Arc<Self>, message: &str, ui: &mut AgentUi) {
        let Some(notes) = self.notes.clone() else { return };
        if message.split_whitespace().count() < MIN_RULE {
            return;
        }
        let message = clip_head(message, MAX_RULE_CHECK);
        let mut rules = notes.all();
        rules.retain(|n| n.from == Source::User);
        let mut ask = prompt::RULE_CHECK.to_string();
        let mut answer =
            json!({"kind": {"type": "string", "enum": ["task", "talk", "lasting"]}, "words": {"type": "string"}});
        if !rules.is_empty() {
            let list: Vec<_> = rules.iter().map(|n| format!("{}. {}", n.id, n.text)).collect();
            ask += &format!("\n\n{}\n\n# Earlier rules\n{}", prompt::RULES_TAKEN_BACK, list.join("\n"));
            answer["replaces"] = json!({"type": "array", "items": {"type": "integer"}});
        }
        let mut asker = self.agent(Role::Interface, "", Session::at(PathBuf::new()));
        asker.pinned = None;
        if !asker.ready(ui).await {
            return;
        }
        ask += &format!("\n\n# The message\n{message}");
        // Without an answer, there is no note. That is no reason to bother the user.
        let Ok(found) = asker.ask_json(&[Message::new("user", ask)], &object(answer)).await else { return };
        let plain = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let words = plain(found["words"].as_str().unwrap_or(""));
        if found["kind"] != "lasting" || words.is_empty() || !plain(&message).contains(&words) {
            return;
        }
        self.note_down(&json!({"note": words, "from": "user", "replaces": found["replaces"]}), &rules, ui).await;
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
        let missed = self.board().direct.take();
        let missed = missed.map(|m| format!("[A worker got this request directly]\n{m}\n\n")).unwrap_or_default();
        self.to_manager.send(missed + text);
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
    pub fn stop(&self) {
        self.cancel_manager.notify_waiters();
        let mut b = self.board();
        b.workers.drain().for_each(|(_, w)| w.abort());
        b.questions.clear();
        b.blocked.clear();
        b.plan.reset_active();
        b.paused = b.plan.has_ready();
        self.save(&b.plan);
    }

    pub fn clear_plan(&self) {
        self.stop();
        let mut b = self.board();
        b.plan = Plan::default();
        b.unplanned = false;
        b.paused = false;
        self.save(&b.plan);
    }

    /// End everything, before starting over.
    pub fn dismiss(&self) {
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
    pub async fn undo(&self, redo: bool, force: bool) -> Result<String> {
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
        let before = if first { self.history.save().await.map(Some) } else { Ok(None) };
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

    /// Run the check of `step` and remember what the project looked like.
    async fn check(&self, worker: &Agent, step: &Step, ui: &mut AgentUi) -> Check {
        let result = worker.check(&step.check, ui).await;
        let now = self.snapshot().await;
        let mut b = self.board();
        b.plan.set_unverified(&step.key, matches!(result, Check::Declined));
        if matches!(result, Check::Passed) {
            b.passed.insert(step.check.clone(), now);
        }
        result
    }

    /// When all steps are done, see that no check passed on files that have
    /// changed since.
    async fn reopen_outdated(&self) {
        if !self.board().plan.is_complete() {
            return;
        }
        let now = self.snapshot().await;
        let mut b = self.board();
        let Board { plan, passed, rechecked, .. } = &mut *b;
        plan.reopen(|check| passed.get(check) != Some(&now) && !rechecked.contains(check));
    }

    /// Reserves files for the step `key` as its worker needs them. A worker does
    /// not wait for a file, because two of them could wait for each other.
    fn claims(self: &Arc<Self>, key: &str) -> Claim {
        let (team, key) = (Arc::downgrade(self), key.to_string());
        Arc::new(move |path| {
            let Some(team) = team.upgrade() else { return Ok(()) };
            let path = team.setup.ctx.show(path);
            let mut b = team.board();
            let before = b.plan.get(&key).map_or(0, |s| s.files.len());
            if let Err(holder) = b.plan.claim(&key, &path) {
                b.blocked.insert(key.clone(), path.clone());
                bail!(
                    "the step `{holder}` is changing {path} right now. Do what you can without that file, then end with \
                     a report of what is done and what is left. This step continues when the file is free"
                );
            }
            if b.blocked.get(&key) == Some(&path) {
                b.blocked.remove(&key);
            }
            if b.plan.get(&key).is_some_and(|s| s.files.len() > before) {
                team.save(&b.plan);
            }
            Ok(())
        })
    }

    /// Returns whether the step succeeded, and the report. What the worker's
    /// tools show is added to it, because its own word is not enough.
    ///
    /// A step with a check goes round until the check passes. Every round has a
    /// new worker, which gets the report and the output of the one before.
    async fn carry_out(
        self: &Arc<Self>,
        step: &Step,
        mut prompt: String,
        notes: &str,
        ui: &mut AgentUi,
    ) -> (bool, String) {
        // A step that was interrupted starts over.
        let mut step = Step { round: 1, ..step.clone() };
        self.board().plan.set_round(&step.key, 1);
        if step.recheck {
            ui.notice("files have changed since the check passed, so it runs again");
            let before = self.board().passed.remove(&step.check).unwrap_or_default();
            match self.check(&self.worker(&step), &step, ui).await {
                Check::Failed(output) if self.retry() => {
                    let files = before.changes(&self.snapshot().await).unwrap_or_default();
                    step.previous = format!(
                        "This step was done and its check passed. After later changes, it fails:\n{}\n\nFiles changed since \
                         it passed: {files}\n\nThe earlier report:\n{}",
                        clip_tail(&output, 1200),
                        clip_head(&step.result, 800)
                    );
                    let b = self.board();
                    prompt = b.plan.worker_prompt(&step, &b.request);
                }
                Check::Failed(output) | Check::Unusable(output) => {
                    let output = clip_tail(&output, 1200);
                    return (false, format!("The check `{}` passed before, but not any more:\n{output}", step.check));
                }
                Check::Passed | Check::Declined => {
                    self.board().rechecked.insert(step.check);
                    return (true, step.result);
                }
            }
        }
        self.board().rechecked.clear();
        let mut changed: Vec<String> = Vec::new();
        let mut last_failure = None;
        let before = self.board().before.clone().filter(|_| step.whole);
        let mut worker = self.worker(&step);
        // The prompt has everything that was asked up to here.
        let mut heard = self.board().asked.len();
        let (ok, mut report) = loop {
            let (mut ok, mut report) =
                self.supervise(&step.key, &mut worker, prompt + notes, !step.check.is_empty(), ui).await;
            if ok {
                (ok, report) = self.catch_up(&step, &mut worker, report, &mut heard, ui).await;
            }
            if let Some(before) = &before {
                if ok && let Some(problems) = self.second_look(before, &report, ui).await {
                    let ask = format!("{}\n\n{problems}", prompt::SECOND_LOOK);
                    (ok, report) = self.supervise(&step.key, &mut worker, ask, false, ui).await;
                }
                if ok {
                    (ok, report) = self.catch_up(&step, &mut worker, report, &mut heard, ui).await;
                }
                // This includes changes made by commands.
                changed = self.changed_since(before).await.map_or(vec![], |(files, _)| files);
            }
            for file in std::mem::take(&mut worker.work.changed) {
                if !changed.contains(&file) {
                    changed.push(file);
                }
            }
            if !ok || step.check.is_empty() {
                if let Some(output) = &worker.work.failure {
                    report += &format!("\n\nThe last command failed:\n{}", clip_tail(output, 1500));
                }
                break (ok, report);
            }
            // Leave room for what the check shows.
            let (check, report) = (&step.check, clip_head(&report, 1200));
            let output = match self.check(&worker, &step, ui).await {
                Check::Passed => break (true, format!("{report}\n\nThe check `{check}` passed.")),
                Check::Declined => break (true, format!("{report}\n\nNOT CHECKED: `{check}` was not approved.")),
                Check::Unusable(why) => {
                    let why = clip_tail(&why, 1200);
                    break (false, format!("The check `{check}` cannot run:\n{why}\n\nThe worker reported:\n{report}"));
                }
                Check::Failed(output) => clip_tail(&output, 1200),
            };
            let failure = essence(&output);
            let stuck = last_failure.replace(failure.clone()) == Some(failure);
            step.previous = format!("The check `{check}` failed:\n{output}\n\nThe worker reported:\n{report}");
            if stuck || step.round == MAX_ROUNDS || !self.retry() {
                let why = if stuck { "the same way twice" } else { "too often" };
                ui.notice(&format!("the check failed {why}, so the manager takes over"));
                break (false, format!("Gave up after {} rounds. {}", step.round, step.previous));
            }
            step.round += 1;
            ui.notice(&format!("the check failed, starting round {} of {MAX_ROUNDS}", step.round));
            let mut b = self.board();
            b.plan.set_round(&step.key, step.round);
            self.save(&b.plan);
            prompt = b.plan.worker_prompt(&step, &b.request);
            drop(b);
            // A new one, so that it does not repeat the same wrong idea.
            worker = self.worker(&step);
        };
        // A worker may claim a test that it never ran.
        if !worker.work.ran.is_empty() || (!changed.is_empty() && step.check.is_empty()) {
            report += &format!("\n\nCommands run: {}", commands(&worker.work.ran));
        }
        if !changed.is_empty() {
            report += &format!("{CHANGED}{}", changed.join(", "));
        }
        (ok, report)
    }

    /// Before work counts as done, have the worker look at what happened meanwhile: new words of the user, and changes
    /// to files it has read. `heard` is how much of what was asked it knows.
    async fn catch_up(
        &self,
        step: &Step,
        worker: &mut Agent,
        mut report: String,
        heard: &mut usize,
        ui: &mut AgentUi,
    ) -> (bool, String) {
        for _ in 0..MAX_CATCH_UP {
            let mut news = String::new();
            {
                let b = self.board();
                if let Some(new) = b.asked.get(*heard..).filter(|new| !new.trim().is_empty()) {
                    ui.notice("the user said something new meanwhile, so the work is compared with it");
                    news += &format!("{}\n\n{}\n\n", prompt::NEW_WORDS, clip_tail(new.trim(), 4000));
                }
                *heard = b.asked.len();
            }
            // With a shell, a step runs alone, and what changed was most likely changed by its own commands.
            if step.reach() != Reach::Everything {
                let files: Vec<_> = worker.ctx.seen.outdated().iter().map(|f| worker.ctx.show(f)).collect();
                if !files.is_empty() {
                    ui.notice(&format!("files it had read have changed: {}", listed(&files)));
                    news += &format!("{}\n{}\n\n", prompt::OUTDATED_FILES, listed(&files));
                }
            }
            if news.is_empty() {
                break;
            }
            let (ok, new) =
                self.supervise(&step.key, worker, news + prompt::REPORT_AGAIN, !step.check.is_empty(), ui).await;
            report = new;
            if !ok {
                return (false, report);
            }
        }
        (true, report)
    }

    /// The files that differ from `before` by whatever means, and the state now.
    async fn changed_since(&self, before: &str) -> Option<(Vec<String>, State)> {
        let now = self.history.save().await.ok()?;
        Some((self.history.changed(before, &now).await.ok()?, now))
    }

    /// Have someone who did not do the work compare the changes with the user's
    /// words. A worker's own tests cannot show what it misunderstood. Returns
    /// the problems, if any.
    async fn second_look(self: &Arc<Self>, before: &str, report: &str, ui: &mut AgentUi) -> Option<String> {
        let (changed, now) = self.changed_since(before).await.filter(|(files, _)| !files.is_empty())?;
        let asked = {
            let mut b = self.board();
            b.looked = true;
            b.asked.clone()
        };
        ui.notice("a second look at the changes");
        let known = self.recall(&asked, &changed).await;
        let mut verdict = None;
        // A reviewer that cannot be reached is no reason to go without a second look.
        for role in [Role::Reviewer, Role::Worker] {
            let models = self.setup.shared.models.lock().await;
            let same = role == Role::Worker && models.candidates(role) == models.candidates(Role::Reviewer);
            drop(models);
            if verdict.is_none() && !same {
                verdict = self.review(role, (before, &now), &changed, &asked, report, &known, ui).await;
            }
        }
        let verdict = verdict?;
        for note in verdict["notes"].as_array().into_iter().flatten().take(MAX_NOTES) {
            self.note_down(note, &known, ui).await;
        }
        let field = |p: &Value, k: &str| p[k].as_str().unwrap_or("").trim().to_string();
        let problems = verdict["problems"].as_array().into_iter().flatten().filter(|p| !field(p, "problem").is_empty());
        let list: Vec<_> = problems
            .map(|p| format!("- {}: {} (\"{}\")", field(p, "file"), field(p, "problem"), field(p, "request")))
            .collect();
        let n = list.len();
        ui.notice(&if n == 0 { "it found no problems".into() } else { format!("it found problems: {n}") });
        (n > 0).then(|| list.join("\n"))
    }

    /// The answer of a model in `role` that compares the states with what was asked.
    #[allow(clippy::too_many_arguments)]
    async fn review(
        self: &Arc<Self>,
        role: Role,
        (before, now): (&str, &str),
        changed: &[String],
        asked: &str,
        report: &str,
        known: &[Note],
        ui: &mut AgentUi,
    ) -> Option<Value> {
        let mut reviewer = self.agent(role, prompt::REVIEWER, Session::at(PathBuf::new()));
        reviewer.pinned = None;
        if !reviewer.ready(ui).await {
            return None;
        }
        let max = MAX_REVIEW.min(reviewer.target.num_ctx);
        let text = format!(
            "# The request\n{}{}\n\n# The worker's report\n{report}\n\n# What changed\n{}\n\n{}{}",
            clip_head(asked.trim(), max),
            self.section(known),
            self.history.diff(before, now, changed, max).await,
            prompt::VERDICT,
            if self.notes.is_some() { prompt::NOTE_DOWN } else { "" }
        );
        let problem = object(json!({
            "request": {"type": "string"},
            "file": {"type": "string"},
            "problem": {"type": "string"},
        }));
        let mut answer = json!({"problems": {"type": "array", "items": problem}});
        if self.notes.is_some() {
            let numbers = json!({"type": "array", "items": {"type": "integer"}});
            let note = object(json!({
                "note": {"type": "string"},
                "from": {"type": "string", "enum": ["user", "work"]},
                "files": {"type": "array", "items": {"type": "string"}},
                "because": numbers,
                "replaces": numbers,
            }));
            answer["notes"] = json!({"type": "array", "items": note});
        }
        let schema = object(answer);
        match reviewer.ask_json_with(&[Message::new("user", text)], &schema, true).await {
            Ok(v) => Some(v),
            Err(e) => {
                ui.notice(&format!("the second look failed: {e:#}"));
                None
            }
        }
    }

    /// Save a note from a second look. It can only link to notes that it was shown.
    async fn note_down(&self, given: &Value, known: &[Note], ui: &mut AgentUi) {
        let Some(notes) = self.notes.clone() else { return };
        let list = |k: &str| given[k].as_array().cloned().unwrap_or_default();
        let ids = |k: &str| -> Vec<u32> {
            let ids = list(k).iter().filter_map(|v| v.as_u64()?.try_into().ok()).collect::<Vec<_>>();
            ids.into_iter().filter(|id| known.iter().any(|n| n.id == *id)).collect()
        };
        let note = Note {
            text: given["note"].as_str().unwrap_or("").into(),
            from: if given["from"] == "user" { Source::User } else { Source::Work },
            because: ids("because"),
            replaces: ids("replaces"),
            ..Default::default()
        };
        let files: Vec<_> = list("files").iter().filter_map(|f| Some(f.as_str()?.to_string())).collect();
        // A note that cannot be saved is no reason to stop the work.
        match tokio::task::spawn_blocking(move || notes.add(note, &files)).await {
            Ok(Ok(Some(n))) => {
                let gone =
                    known.iter().filter(|k| n.replaces.contains(&k.id)).map(|k| format!("; replaces: {}", k.text));
                ui.notice(&format!("noted: {}{} (/notes forget {})", n.text, gone.collect::<String>(), n.id));
            }
            Ok(Ok(None)) => {}
            Ok(Err(e)) => ui.notice(&format!("a note was not saved: {e:#}")),
            Err(e) => ui.notice(&format!("a note was not saved: {e}")),
        }
    }

    pub fn notes(&self) -> Result<&Arc<Notes>> {
        self.notes.as_ref().context("notes are turned off in the settings")
    }

    /// Let the worker work, and send it back while its tests are failing or
    /// missing. If the step has a check, that decides about the tests.
    async fn supervise(
        &self,
        key: &str,
        worker: &mut Agent,
        mut message: String,
        has_check: bool,
        ui: &mut AgentUi,
    ) -> (bool, String) {
        let can_test = worker.tools.iter().any(|t| t.name() == "bash");
        let (mut corrections, mut reminded) = (0, false);
        loop {
            let text = match worker.run(&message, ui).await {
                Ok(Outcome::Answer(text)) if text.is_empty() => return (false, "ended without a report".into()),
                Ok(Outcome::Answer(text)) => text,
                Ok(Outcome::Stopped(why)) if why.starts_with(OUT_OF_STEPS) => {
                    return (false, format!("{why}\n\n{}", handover(worker).await));
                }
                Ok(Outcome::Stopped(why)) => return (false, why),
                Err(e) => return (false, format!("{e:#}")),
            };
            let work = &worker.work;
            let changed = !work.changed.is_empty();
            message = if text.starts_with("FAILED") || text.starts_with(SPLIT) || self.board().blocked.contains_key(key)
            {
                return (false, text);
            } else if work.rejected && !changed {
                if corrections == MAX_CORRECTIONS {
                    return (false, format!("Nothing was changed, because every edit failed.\n\n{text}"));
                }
                corrections += 1;
                ui.notice("its edits failed and nothing changed, so it is not done yet");
                prompt::NOTHING_CHANGED.into()
            } else if let Some(file) = work.changed.iter().find(|f| {
                let ctx = &worker.ctx;
                ctx.checks.is_broken(&ctx.cwd.join(f))
            }) {
                if corrections == MAX_CORRECTIONS {
                    return (false, format!("{file} is broken by the last change to it.\n\n{text}"));
                }
                corrections += 1;
                ui.notice(&format!("{file} is broken, so it is not done yet"));
                format!(
                    "The step is not finished: your change broke {file}. Read it, fix it, and write your report again."
                )
            } else if has_check {
                return (true, text);
            } else if work.untested && can_test && !reminded {
                reminded = true;
                ui.notice("its changes are untested, so it is not done yet");
                prompt::UNTESTED.into()
            } else if work.failure.is_some() && changed {
                if corrections == MAX_CORRECTIONS {
                    return (false, text);
                }
                corrections += 1;
                ui.notice("its last command failed, so it is not done yet");
                prompt::NOT_DONE.into()
            } else if work.failure.is_some() && !reminded {
                // A step that only looks may be meant to show a failure.
                reminded = true;
                prompt::EXPECTED_FAILURE.into()
            } else {
                return (true, text);
            };
        }
    }

    fn worker(self: &Arc<Self>, step: &Step) -> Agent {
        // A light model that did not pass the check does not get another round.
        let role = if step.size == Size::Small && step.round <= 1 { Role::Light } else { Role::Worker };
        let round = if step.round > 1 { format!("-round-{}", step.round) } else { String::new() };
        let session = Session::at(self.records.join(format!("step-{}-{}{round}.jsonl", step.key, step.failures)));
        let mut agent = self.agent(role, &format!("{}{}", prompt::WORKER, prompt::CODING), session);
        let reach = step.reach();
        let allowed = |t: &Arc<dyn Tool>| match reach {
            Reach::Nothing => t.read_only(),
            Reach::Files(_) => t.read_only() || matches!(t.name(), "write" | "edit"),
            Reach::Everything => true,
        };
        agent.tools = self.setup.tools.iter().filter(|t| allowed(t)).cloned().collect();
        agent.tools.push(Arc::new(AskManager { team: self.clone(), key: step.key.clone() }));
        if matches!(reach, Reach::Files(_)) {
            agent.ctx.claim = Some(self.claims(&step.key));
        }
        agent.max_steps = step.size.max_steps();
        agent.pinned = None;
        agent
    }

    /// A second look at a plan before its last step counts as done, so that a
    /// message from the user still meets work in progress. Returns the step
    /// that corrects what it found.
    async fn last_look(self: &Arc<Self>, key: &str, report: &str, ui: &mut AgentUi) -> Option<Step> {
        let (before, reports) = {
            let b = self.board();
            let others = || b.plan.steps().iter().filter(|s| s.key != key);
            if b.looked || b.plan.get(key).is_none() || others().any(|s| s.status != Status::Done) {
                return None;
            }
            let reports: Vec<_> = others().map(report_of).chain([format!("## {key} (done)\n{report}")]).collect();
            (b.before.clone()?, reports.join("\n\n"))
        };
        let problems = self.second_look(&before, &clip_head(&reports, MAX_REVIEW / 4), ui).await?;
        let asked = self.board().asked.clone();
        Some(Step {
            key: "corrections".into(),
            title: "Correct what a second look found".into(),
            description: format!("{}\n\n{problems}\n\n# The request\n{}", prompt::SECOND_LOOK, asked.trim()),
            depends_on: vec![key.into()],
            size: Size::Large,
            ..Default::default()
        })
    }

    async fn finish(self: &Arc<Self>, key: &str, ok: bool, report: &str, ui: &mut AgentUi) {
        let corrections = if ok { self.last_look(key, report, ui).await } else { None };
        let mut report = report.to_string();
        if !ok && report.starts_with(OUT_OF_STEPS) {
            if let Some(note) = self.exhausted(key, ui).await {
                report = format!("{note}\n\n{report}");
            }
        } else if !ok {
            self.retry();
        }
        {
            let mut b = self.board();
            b.workers.remove(key);
            b.questions.remove(key);
            b.blocked.remove(key);
            // The step may have been removed while it ran.
            if b.plan.finish(key, ok, &report).is_ok() && !b.news.iter().any(|k| k == key) {
                b.news.push(key.into());
            }
            if let Some(step) = corrections
                && let Err(e) = b.plan.add(vec![step])
            {
                ui.notice(&format!("could not plan the corrections: {e:#}"));
            }
        }
        self.reopen_outdated().await;
        self.save(&self.board().plan);
        self.dispatch().await;
        if self.running() == 0 {
            self.history.close().await;
        }
        let mut b = self.board();
        if ok && b.plan.is_complete() && b.direct.take().is_some() {
            // Nobody but this worker was involved, so its report is the outcome.
            b.news.clear();
            self.to_interface.send(format!("[Message from the manager]\n{report}"));
            return;
        }
        // Successful steps speak for themselves. The manager is needed when
        // something failed or when nothing is left to do.
        if (!ok || b.workers.is_empty()) && !b.news.is_empty() {
            let news = std::mem::take(&mut b.news);
            let reports: Vec<String> = news.iter().filter_map(|k| b.plan.get(k)).map(report_of).collect();
            let text = format!("[Finished steps]\n{}\n\n{}", reports.join("\n\n"), b.plan.outlook());
            drop(b);
            self.tell_manager(&text);
        }
    }
}

/// Notes from one second look.
const MAX_NOTES: usize = 2;

/// How a report starts when the work should be divided.
const SPLIT: &str = "SPLIT";

/// Bytes of changes shown for a second look. With a small context window, about
/// a quarter of it.
const MAX_REVIEW: usize = 60_000;

/// What a worker without steps left tells the next one. Without it, the next one would try the same again.
async fn handover(worker: &Agent) -> String {
    let schema = object(json!({"tried": {"type": "string"}, "learned": {"type": "string"}}));
    match worker.ask_json(&[Message::new("user", prompt::HANDOVER)], &schema).await {
        Ok(v) => {
            let part = |k: &str| clip_head(v[k].as_str().unwrap_or("").trim(), 1500);
            format!("What was tried: {}\n\nWhat was learned: {}", part("tried"), part("learned"))
        }
        Err(_) => String::new(),
    }
}

/// Times a worker looks at what happened meanwhile. More could go on for as long as others work.
const MAX_CATCH_UP: usize = 2;

/// Words in the shortest message that can state a rule.
const MIN_RULE: usize = 3;

/// Bytes of a message in which a rule is looked for. The rest is most likely pasted.
const MAX_RULE_CHECK: usize = 4000;

/// Times a worker is sent back to a failed command.
const MAX_CORRECTIONS: usize = 2;

/// Failed attempts at one request before the user has to decide.
const MAX_RETRIES: usize = 10;

/// Steps in a row that ran out of model calls, before the next one starts over.
const START_OVER: usize = 2;

/// The same, before the user has to decide.
const MAX_EXHAUSTED: usize = START_OVER + 1;

/// Comes before the files that a step changed, in its report.
const CHANGED: &str = "\n\nFiles changed: ";

/// Attempts at passing a check before the manager has to decide.
const MAX_ROUNDS: usize = 3;

/// A failure without its numbers, such as times and process ids, so that the
/// same failure is recognized.
fn essence(output: &str) -> String {
    output.chars().filter(|c| !c.is_ascii_digit()).collect()
}

fn report_of(s: &Step) -> String {
    let status = if s.status == Status::Done { "done" } else { "FAILED" };
    format!("## {} ({status})\n{}", s.key, s.result)
}

// The tools agents use to talk to each other.

struct TellManager(Arc<Team>);
struct TellUser(Arc<Team>);
struct EditPlan(Arc<Team>);
struct AnswerWorker(Arc<Team>);
/// The latest commands, for a report.
fn commands(ran: &[(String, bool)]) -> String {
    const SHOWN: usize = 6;
    let hidden = ran.len().saturating_sub(SHOWN);
    let show = |(command, ok): &(String, bool)| {
        let line = command.split_whitespace().collect::<Vec<_>>().join(" ");
        let short: String = line.chars().take(100).collect();
        let cut = if short.len() < line.len() { "…" } else { "" };
        format!("`{short}{cut}`{}", if *ok { "" } else { " (failed)" })
    };
    let mut list: Vec<String> = ran[hidden..].iter().map(show).collect();
    if hidden > 0 {
        list.insert(0, format!("{hidden} earlier ones"));
    }
    if list.is_empty() { "none".into() } else { list.join(", ") }
}

struct AskManager {
    team: Arc<Team>,
    key: String,
}

fn text<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    let t = args[key].as_str().map(str::trim).filter(|t| !t.is_empty());
    t.ok_or_else(|| anyhow!("missing required string argument `{key}`"))
}

#[async_trait]
impl Tool for TellManager {
    fn name(&self) -> &'static str {
        "tell_manager"
    }
    fn description(&self) -> &'static str {
        "Pass a request, change or answer from the user to the manager, who gets it carried out. \
         The user's exact words are attached automatically. The manager replies later, in a separate message."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({"message": {"type": "string", "description": "What is wanted, with everything you clarified. The team has not seen this conversation"}}),
            &["message"],
        )
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        text(args, "message").map(|_| Access::Free)
    }
    async fn run(&self, args: &Value, _: &Ctx) -> Result<String> {
        Ok(self.0.pass_on(text(args, "message")?).await.into())
    }
}

/// Searches earlier conversations about this project, which are in this folder.
struct SearchHistory(PathBuf);

#[async_trait]
impl Tool for SearchHistory {
    fn name(&self) -> &'static str {
        "search_history"
    }
    fn description(&self) -> &'static str {
        "Search what the user and you said earlier, in this and in past sessions about this project."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (json!({"query": {"type": "string", "description": "What it was about, in a few words"}}), &["query"])
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        text(args, "query").map(|_| Access::Free)
    }
    async fn run(&self, args: &Value, _: &Ctx) -> Result<String> {
        const SHOWN: usize = 8;
        let (query, folder) = (text(args, "query")?.to_string(), self.0.clone());
        let find = move || {
            let mut said = recall::everything(&Session::all(&folder));
            // The question that led to this search is not an answer to it.
            if let Some(i) = said.iter().position(|s| s.user) {
                said.remove(i);
            }
            recall::search(&query, &said, SHOWN)
        };
        let found = tokio::task::spawn_blocking(find).await?;
        let when = |s: &recall::Said| Session::age(&s.session).map_or(String::new(), |h| format!(" ({} ago)", ago(h)));
        let lines: Vec<_> = found.iter().map(|s| s.line() + &when(s)).collect();
        Ok(if lines.is_empty() { "Nothing like that was said.".into() } else { lines.join("\n") })
    }
}

/// Hours in words.
pub fn ago(hours: u64) -> String {
    match hours {
        0 => "less than an hour".into(),
        1..48 => format!("{hours} h"),
        _ => format!("{} days", hours / 24),
    }
}

/// Keeps what the user said beyond this session. It is the user's own word, so it needs no approval.
struct Remember(Arc<Notes>);

#[async_trait]
impl Tool for Remember {
    fn name(&self) -> &'static str {
        "remember"
    }
    fn description(&self) -> &'static str {
        "Save a lasting wish, rule or decision of the user for future sessions."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        let numbers = json!({"type": "array", "items": {"type": "integer"}, "description": "Numbers of earlier notes that this makes wrong"});
        (
            json!({
                "note": {"type": "string", "description": "One or two sentences in English that make sense on their own, with the reason if the user gave one"},
                "replaces": numbers,
            }),
            &["note"],
        )
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        text(args, "note").map(|_| Access::Free)
    }
    async fn run(&self, args: &Value, _: &Ctx) -> Result<String> {
        let ids = args["replaces"].as_array().into_iter().flatten().filter_map(|v| v.as_u64()?.try_into().ok());
        let note = Note {
            text: text(args, "note")?.into(),
            from: Source::User,
            replaces: ids.collect(),
            ..Default::default()
        };
        let notes = self.0.clone();
        let saved = tokio::task::spawn_blocking(move || notes.add(note, &[])).await??;
        Ok(saved.map_or("This is already known.".into(), |n| format!("Saved as note {}.", n.id)))
    }
}

#[async_trait]
impl Tool for TellUser {
    fn name(&self) -> &'static str {
        "tell_user"
    }
    fn description(&self) -> &'static str {
        "Send the user, through the interface agent, a result, a problem, or a question only they can answer."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (json!({"message": {"type": "string"}}), &["message"])
    }
    /// With all work done, the outcome is the last word. Before that, the
    /// manager may only have announced what it is about to do.
    fn ends_turn(&self) -> bool {
        let b = self.0.board();
        !b.unplanned && !b.plan.is_empty() && b.plan.is_complete()
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        text(args, "message").map(|_| Access::Free)
    }
    async fn run(&self, args: &Value, _: &Ctx) -> Result<String> {
        self.0.board().told_user = true;
        self.0.to_interface.send(format!("[Message from the manager]\n{}", text(args, "message")?));
        Ok("Sent.".into())
    }
}

/// Keys end up in file names, so restrict them to a safe alphabet.
fn normalize(key: &str) -> String {
    let safe = |c: char| if c.is_ascii_alphanumeric() || c == '_' { c } else { '-' };
    key.trim().chars().take(40).map(safe).collect()
}

/// A list of strings; models also send a bare string.
fn strings(v: &Value) -> Vec<String> {
    match v {
        Value::String(s) if !s.is_empty() => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(Value::as_str).map(String::from).collect(),
        _ => vec![],
    }
}

fn parse_step(v: &Value, ctx: &Ctx) -> Result<Step> {
    let field = |k: &str| v[k].as_str().unwrap_or("").trim().to_string();
    let (key, task) = (normalize(&field("key")), field("task"));
    if key.is_empty() || task.is_empty() {
        bail!("every step needs a `key` and a `task`");
    }
    let files = strings(&v["files"]).iter().map(|f| Ok(ctx.show(&ctx.resolve(f)?))).collect::<Result<Vec<_>>>()?;
    // Models also write code quotes, or a word for nothing.
    let check = field("check").trim_matches('`').trim().to_string();
    let none = ["none", "n/a", "null", "empty"].contains(&check.to_lowercase().as_str());
    Ok(Step {
        check: if none { String::new() } else { check },
        key,
        title: clip_line(&task, 80),
        description: task,
        depends_on: strings(&v["after"]).iter().map(|k| normalize(k)).collect(),
        size: serde_json::from_value(v["size"].clone()).unwrap_or_default(),
        read_only: v["read_only"].as_bool().unwrap_or(v["read_only"] == "true"),
        files,
        ..Default::default()
    })
}

fn clip_line(s: &str, max: usize) -> String {
    let line = s.lines().next().unwrap_or("");
    if line.chars().count() <= max { line.into() } else { line.chars().take(max).collect::<String>() + "…" }
}

impl EditPlan {
    /// `plan` after the change in `args`, and the keys of removed steps.
    fn change(&self, mut plan: Plan, args: &Value, ctx: &Ctx) -> Result<(Plan, Vec<String>)> {
        let steps = args["steps"].as_array().into_iter().flatten();
        let mut steps = steps.map(|v| parse_step(v, ctx)).collect::<Result<Vec<_>>>()?;
        if !self.0.setup.tools.iter().any(|t| t.name() == "bash") {
            // The user has turned commands off.
            steps.iter_mut().for_each(|s| s.check.clear());
        }
        let remove: Vec<String> = strings(&args["remove"]).iter().map(|k| normalize(k)).collect();
        if steps.is_empty() && remove.is_empty() {
            bail!("there are no steps");
        }
        if let Some((i, s)) = steps.iter().enumerate().find(|(i, s)| steps[..*i].iter().any(|t| t.key == s.key)) {
            bail!("step {} uses the key `{}` again; keys must be unique", i + 1, s.key);
        }
        plan.remove(&remove)?;
        if !steps.is_empty() {
            plan.add(steps)?;
        }
        Ok((plan, remove))
    }
}

/// An object schema in which everything is required, as strict backends demand.
fn object(properties: Value) -> Value {
    let required: Vec<_> = properties.as_object().into_iter().flatten().map(|(k, _)| k.clone()).collect();
    json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
}

#[async_trait]
impl Tool for EditPlan {
    fn name(&self) -> &'static str {
        "plan"
    }
    fn description(&self) -> &'static str {
        "Make a plan of steps for the workers, or change it. Call this when you know enough; \
         you are then asked for the steps. Steps start on their own."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (json!({"goal": {"type": "string", "description": "What the plan or the change should achieve"}}), &[])
    }

    fn form(&self) -> Option<Form> {
        let words = json!({"type": "array", "items": {"type": "string"}});
        let step = object(json!({
            "key": {"type": "string"},
            "task": {"type": "string"},
            "after": words,
            "read_only": {"type": "boolean"},
            "files": words,
            "size": {"type": "string", "enum": ["small", "medium", "large"]},
            "check": {"type": "string"},
        }));
        let revise = !self.0.board().plan.is_empty();
        let mut ask = prompt::PLAN_FORM.to_string();
        if revise {
            ask += prompt::PLAN_REVISION;
        }
        let steps = json!({"type": "array", "items": step});
        let schema = if revise { json!({"steps": steps, "remove": words}) } else { json!({"steps": steps}) };
        Some(Form { ask, schema: object(schema) })
    }

    /// If nothing is left to do, nobody else will tell the user how it ended.
    fn ends_turn(&self) -> bool {
        !self.0.board().is_over()
    }

    /// A valid plan can still forget part of the request, so have the model
    /// match them. Once per request; later changes only repair the plan.
    fn review(&self, args: &Value) -> Option<Form> {
        let b = self.0.board();
        if !b.unplanned || b.request.is_empty() {
            return None;
        }
        let mut keys: Vec<Value> = args["steps"].as_array()?.iter().map(|s| s["key"].clone()).collect();
        keys.push(json!(NOT_COVERED));
        let part = object(json!({
            "part": {"type": "string"},
            "step": {"type": "string", "enum": keys},
        }));
        let ask = format!("{}\n\nThe user's exact words:\n{}", prompt::PLAN_REVIEW, b.request);
        Some(Form { ask, schema: object(json!({"parts": {"type": "array", "items": part}})) })
    }

    fn verdict(&self, args: &Value, answer: &Value) -> Option<String> {
        let parts = answer["parts"].as_array()?;
        let missing: Vec<_> =
            parts.iter().filter(|p| p["step"] == NOT_COVERED).filter_map(|p| p["part"].as_str()).collect();
        if !missing.is_empty() {
            return Some(format!("no step covers this part of the request: {}", missing.join("; ")));
        }
        // An investigation is for a later step, or because the user wants to know.
        let steps = args["steps"].as_array()?.iter().filter_map(|v| parse_step(v, &self.0.setup.ctx).ok());
        let steps: Vec<Step> = steps.collect();
        let useless = |s: &&Step| {
            s.reach() == Reach::Nothing
                && !steps.iter().any(|o| o.depends_on.contains(&s.key))
                && !parts.iter().any(|p| p["step"].as_str().is_some_and(|k| normalize(k) == s.key))
        };
        let changes = steps.iter().any(|s| s.reach() != Reach::Nothing);
        let s = steps.iter().filter(|_| changes).find(useless)?;
        Some(format!(
            "nobody uses the result of `{}`. Add it to the after of the step that needs it, or leave it out",
            s.key
        ))
    }

    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        let b = self.0.board();
        let (plan, _) = self.change(b.plan.clone(), args, ctx)?;
        // It may be empty if the user changed their mind.
        if plan.is_empty() && !b.unplanned && b.plan.steps().iter().any(|s| s.status == Status::Failed) {
            bail!(
                "this removes the failed step and gives no other, so nothing would be done. Give a step that tries it \
                 another way"
            );
        }
        drop(b);
        plan.leftovers().map_or(Ok(Access::Free), |problem| Err(anyhow!(problem)))
    }

    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let team = &self.0;
        {
            // Steps may finish at any moment, and that must not get lost.
            let mut b = team.board();
            let (plan, removed) = self.change(b.plan.clone(), args, ctx)?;
            b.plan = plan;
            let Board { plan, put_off, .. } = &mut *b;
            put_off.retain(|key, _| plan.get(key).is_some());
            b.unplanned = false;
            for key in &removed {
                if let Some(w) = b.workers.remove(key) {
                    w.abort();
                }
                b.questions.remove(key);
                b.blocked.remove(key);
            }
            team.save(&b.plan);
            team.setup.screen.plan(&b.plan, true);
        }
        team.dispatch().await;
        let b = team.board();
        if b.on_hold() {
            let text = "[System] This plan waits for the user's approval. Describe it; /go starts it.";
            team.to_interface.send(format!("{text}\n{}", b.plan.render()));
        }
        Ok(format!("{} You will get a message when something needs you.", b.plan.outlook()))
    }
}

/// Stands for "no step" in the review of a plan.
const NOT_COVERED: &str = "NONE";

#[async_trait]
impl Tool for AskManager {
    fn name(&self) -> &'static str {
        "ask_manager"
    }
    fn description(&self) -> &'static str {
        "Ask a question you cannot answer from the code and that changes what you should do. Waits for the answer."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (json!({"question": {"type": "string"}}), &["question"])
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        text(args, "question").map(|_| Access::Free)
    }
    async fn run(&self, args: &Value, _: &Ctx) -> Result<String> {
        let question = text(args, "question")?;
        let (reply, rx) = oneshot::channel();
        let open = Question { text: question.into(), reply, with_user: false };
        self.team.board().questions.insert(self.key.clone(), open);
        let msg = format!("[Question from the worker on `{}`]\n{question}\n\nReply with answer_worker.", self.key);
        self.team.tell_manager(&msg);
        self.team.dispatch().await;
        let waiting = self.team.activity.wait();
        let answer = rx.await;
        drop(waiting);
        // The answer keeps things busy until this worker counts as busy again.
        let (answer, _busy) = answer.map_err(|_| anyhow!("nobody answered; use your own judgment"))?;
        Ok(answer)
    }
}

#[async_trait]
impl Tool for AnswerWorker {
    fn name(&self) -> &'static str {
        "answer_worker"
    }
    fn description(&self) -> &'static str {
        "Answer the question of a worker that is waiting. If only the user knows, ask with tell_user first."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({"key": {"type": "string", "description": "The step"}, "answer": {"type": "string"}}),
            &["key", "answer"],
        )
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        text(args, "key").and(text(args, "answer")).map(|_| Access::Free)
    }
    async fn run(&self, args: &Value, _: &Ctx) -> Result<String> {
        let key = normalize(text(args, "key")?);
        if !self.0.reply(&key, text(args, "answer")?) {
            bail!("the step `{key}` is not waiting for an answer");
        }
        Ok("Answered.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::testing::*;
    use std::time::Duration;

    struct Office {
        _dir: tempfile::TempDir,
        team: Arc<Team>,
        cwd: PathBuf,
        interface: Arc<Script>,
        manager: Arc<Script>,
        worker: Arc<Script>,
        records: PathBuf,
    }

    fn office(interface: Vec<Message>, manager: Vec<Message>, worker: Vec<Message>, slow: u64) -> Office {
        let manager = Script { replies: Mutex::new(manager.into()), ..Default::default() };
        office_with(interface, manager, worker, slow)
    }

    fn office_with(interface: Vec<Message>, manager: Script, worker: Vec<Message>, slow: u64) -> Office {
        office_of(scripted(interface, vec![]), manager, worker, slow)
    }

    fn office_of(interface: Script, manager: Script, worker: Vec<Message>, slow: u64) -> Office {
        office_that_allows(true, true, interface, manager, worker, slow)
    }

    fn office_that_allows(
        plan_first: bool,
        all: bool,
        interface: Script,
        manager: Script,
        worker: Vec<Message>,
        slow: u64,
    ) -> Office {
        let (dir, ctx) = crate::tools::test_ctx();
        let (interface, manager) = (Arc::new(interface), Arc::new(manager));
        let delay = Duration::from_millis(slow);
        let worker = Arc::new(Script { replies: Mutex::new(worker.into()), delay, ..Default::default() });
        let roles = vec![
            (Role::Interface, target("near", "interface", interface.clone())),
            (Role::Manager, target("near", "manager", manager.clone())),
            (Role::Worker, target("near", "worker", worker.clone())),
        ];
        let session = Session::create(&dir.path().join("data"), &ctx.cwd);
        let setup = Setup {
            cfg: Config { max_workers: Some(4), ..config() },
            target: roles[0].1.clone(),
            shared: shared(all, roles),
            ctx: ctx.clone(),
            context: String::new(),
            tools: crate::tools::all(),
            screen: Arc::new(Screen::plain()),
            attended: false,
            plan_first,
        };
        let records = session.records();
        let team = Team::start(setup, session, Saved::default());
        Office { _dir: dir, team, cwd: ctx.cwd, interface, manager, worker, records }
    }

    impl Office {
        async fn settled(&self) -> bool {
            let wait = tokio::time::timeout(Duration::from_secs(5), self.team.settled());
            wait.await.expect("the team should come to rest")
        }
    }

    fn seen(s: &Script) -> Vec<String> {
        s.seen.lock().unwrap().clone()
    }

    fn forward() -> Message {
        calls("tell_manager", json!({"message": "please do it"}))
    }

    fn add(steps: Value) -> Message {
        calls("plan", json!({"steps": steps}))
    }

    #[tokio::test]
    async fn a_request_goes_through_the_whole_team() {
        let steps = json!([
            {"key": "look", "task": "Look", "read_only": true},
            {"key": "make", "task": "create out.txt", "after": ["look"]},
        ]);
        let o = office(
            vec![forward(), say("On it."), say("It is done: out.txt.")],
            // Repeating itself is cut short.
            vec![
                add(steps),
                calls("tell_user", json!({"message": "created out.txt"})),
                calls("tell_user", json!({"message": "again"})),
            ],
            vec![
                say("name it out.txt"),
                calls("write", json!({"path": "out.txt", "content": "x"})),
                say("done"),
                say("wrote it"),
            ],
            0,
        );
        o.team.user_says("make me a file");
        assert!(o.settled().await);
        assert!(o.cwd.join("out.txt").exists());
        assert!(seen(&o.manager)[0].contains("please do it") && seen(&o.manager)[0].contains("make me a file"));
        assert!(seen(&o.worker)[1].contains("name it out.txt"), "results flow along dependencies");
        assert!(seen(&o.manager)[1].contains("wrote it") && seen(&o.manager)[1].contains("All steps are done"));
        assert!(seen(&o.interface)[2].contains("created out.txt"));
        assert_eq!(seen(&o.interface).len(), 3, "planning small talk is not passed on");
    }

    #[tokio::test]
    async fn the_user_can_chat_while_work_goes_on() {
        let steps = json!([{"key": "slow", "task": "Slow"}]);
        let o = office(
            vec![forward(), say("On it."), say("Still working on it."), say("Finished.")],
            vec![add(steps), say("all good")],
            vec![say("report")],
            600,
        );
        o.team.user_says("go");
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(o.team.running(), 1);
        o.team.user_says("how is it going?");
        tokio::time::sleep(Duration::from_millis(100)).await;
        let last = seen(&o.interface).pop().unwrap();
        assert!(last.contains("how is it going?") && last.contains("[>] slow"), "{last}");
        assert_eq!(o.team.running(), 1);
        assert!(o.settled().await);
    }

    #[tokio::test]
    async fn independent_steps_overlap() {
        let step = |k: &str, f: &str| json!({"key": k, "task": k, "files": [f]});
        let o = office(
            vec![forward(), say("ok"), say("done")],
            vec![add(json!([step("a", "a.rs"), step("b", "b.rs"), step("c", "a.rs")])), say("done")],
            vec![say("r"), say("r"), say("r")],
            200,
        );
        o.team.user_says("go");
        for _ in 0..100 {
            tokio::time::sleep(Duration::from_millis(10)).await;
            if o.team.running() > 0 {
                break;
            }
        }
        assert_eq!(o.team.running(), 2, "c shares a file with a, so it waits");
        assert!(o.settled().await);
    }

    #[tokio::test]
    async fn the_manager_revises_after_a_failure() {
        let step = |d: &str| add(json!([{"key": "x", "task": d}]));
        let o = office(
            vec![forward(), say("ok"), say("done")],
            vec![step("first way"), step("second way"), say("worked in the end")],
            vec![say("FAILED: no such file"), say("fine")],
            0,
        );
        o.team.user_says("go");
        assert!(o.settled().await);
        assert!(seen(&o.manager)[1].contains("x (FAILED)") && seen(&o.manager)[1].contains("no such file"));
        let retry = &seen(&o.worker)[1];
        assert!(retry.contains("second way") && retry.contains("FAILED: no such file"), "{retry}");
    }

    /// Run one step with this script. Returns whether it all succeeded, what the
    /// worker was told, and what the manager was told.
    async fn one_step(worker: Vec<Message>) -> (bool, Vec<String>, String) {
        let plan = vec![add(json!([{"key": "x", "task": "X"}])), say("done")];
        let o = office(vec![forward(), say("ok"), say("done")], plan, worker, 0);
        o.team.user_says("go");
        let ok = o.settled().await;
        (ok, seen(&o.worker), seen(&o.manager)[1].clone())
    }

    fn run(command: &str) -> Message {
        calls("bash", json!({"command": command}))
    }

    fn change() -> Message {
        calls("write", json!({"path": "./a.txt", "content": "x"}))
    }

    #[tokio::test]
    async fn changes_have_to_pass_their_checks() {
        let (ok, told, report) =
            one_step(vec![change(), run("exit 3"), say("all good"), run("true"), say("fixed")]).await;
        assert!(ok && told[3].contains("last command failed"), "{told:?}");
        assert!(report.contains("Files changed: a.txt") && !report.contains("command failed"), "{report}");
        assert!(report.contains("Commands run: `exit 3` (failed), `true`\n"), "{report}");

        let (ok, _, report) = one_step(vec![change(), run("exit 3"), say("good"), say("good"), say("good")]).await;
        assert!(!ok && report.contains("x (FAILED)") && report.contains("exit status: 3"), "{report}");
    }

    #[tokio::test]
    async fn untested_changes_are_sent_back_once() {
        let (ok, told, report) = one_step(vec![change(), say("done"), say("all tests pass")]).await;
        assert!(ok && told[2].contains("not checked"), "{told:?}");
        assert!(report.contains("Commands run: none"), "{report}");
    }

    #[test]
    fn a_report_lists_the_latest_commands() {
        let ran: Vec<_> = (1..=8).map(|n| (format!("echo\n  {n}"), n != 8)).collect();
        let text = commands(&ran);
        assert!(text.starts_with("2 earlier ones, `echo 3`") && text.ends_with("`echo 8` (failed)"), "{text}");
        assert!(commands(&[("é".repeat(200), true)]).ends_with("é…`"));
    }

    #[tokio::test]
    async fn failed_edits_are_not_accepted_as_done() {
        let bad = || calls("edit", json!({"path": "nope.py", "old_text": "a", "new_text": "b"}));
        let (ok, told, _) = one_step(vec![bad(), say("renamed"), change(), run("true"), say("now it is")]).await;
        assert!(ok && told[2].contains("nothing was changed"), "{told:?}");
        let (ok, _, report) = one_step(vec![bad(), say("done"), say("done"), say("done")]).await;
        assert!(!ok && report.contains("every edit failed"), "{report}");
    }

    #[tokio::test]
    async fn a_step_that_breaks_a_file_is_not_done() {
        let write = |text: &str| calls("write", json!({"path": "c.json", "content": text}));
        let (ok, told, _) =
            one_step(vec![write("{"), run("true"), say("done"), write("{}"), run("true"), say("ok")]).await;
        assert!(ok && told[1].contains("broke the file") && told[3].contains("broke c.json"), "{told:?}");
        let (ok, _, report) = one_step(vec![write("{"), say("done"), say("done"), say("done")]).await;
        assert!(!ok && report.contains("c.json is broken"), "{report}");
    }

    #[tokio::test]
    async fn a_step_may_confirm_a_failure() {
        let (ok, told, report) = one_step(vec![run("exit 3"), say("it fails"), say("as expected")]).await;
        assert!(ok && told[2].contains("meant to show"), "{told:?}");
        assert!(report.contains("exit status: 3"), "the manager still sees it");
        let (ok, ..) = one_step(vec![run("exit 3"), say("ran them"), say("FAILED: tests are red")]).await;
        assert!(!ok);
    }

    /// The same for a step with a check. Also returns the plan at the end.
    async fn checked_step(check: &str, worker: Vec<Message>) -> (bool, Vec<String>, String, String) {
        let plan = vec![add(json!([{"key": "x", "task": "X", "check": check}])), say("done")];
        let o = office(vec![forward(), say("ok"), say("done")], plan, worker, 0);
        o.team.user_says("go");
        let ok = o.settled().await;
        (ok, seen(&o.worker), seen(&o.manager)[1].clone(), o.team.describe_plan())
    }

    fn written(text: &str) -> Message {
        calls("write", json!({"path": "a.txt", "content": text}))
    }

    fn put(text: &str) -> Message {
        run(&format!("echo '{text}' > a.txt"))
    }

    #[tokio::test]
    async fn a_step_goes_round_until_its_check_passes() {
        let worker = vec![written("bad"), say("all good"), put("good"), say("now it is")];
        let (ok, told, report, plan) = checked_step("cat a.txt; grep -q good a.txt", worker).await;
        assert!(ok && told.len() == 4, "no reminders beside the check: {told:?}");
        assert!(told[0].contains("grep -q good") && !told[0].contains("earlier attempt"));
        assert!(told[2].contains("bad\n[exit status: 1]") && told[2].contains("all good"), "{}", told[2]);
        assert!(report.contains("now it is") && report.contains("` passed") && report.contains("changed: a.txt"));
        assert!(plan.contains("(round 2)"), "{plan}");
    }

    #[tokio::test]
    async fn rounds_end() {
        // The same failure twice, apart from its numbers.
        let (ok, told, report, _) = checked_step("echo took $RANDOM; exit 1", vec![say("done"); 5]).await;
        assert!(!ok && told.len() == 2 && report.contains("Gave up after 2 rounds"), "{report}");
        // Progress, but never enough.
        let worker = "abcde".chars().flat_map(|c| [put(&c.to_string()), say("done")]).collect();
        let (ok, told, report, _) = checked_step("cat a.txt; exit 1", worker).await;
        assert!(!ok && told.len() == 6 && report.contains("Gave up after 3 rounds"), "{report}");
        // Nothing a worker could do about it.
        let (ok, told, report, _) = checked_step("no-such-program-here", vec![say("done"); 5]).await;
        assert!(!ok && told.len() == 1 && report.contains("cannot run"), "{report}");
        let (ok, told, ..) = checked_step("true", vec![say("FAILED: no idea")]).await;
        assert!(!ok && told.len() == 1);
    }

    fn checked(key: &str, check: &str, after: &[&str]) -> Value {
        json!({"key": key, "task": format!("do {key}"), "check": check, "after": after})
    }

    #[tokio::test]
    async fn later_changes_make_a_check_run_again() {
        // `b` breaks what `a` had working. Its own check does not notice.
        let steps = json!([checked("a", "grep -q good a.txt", &[]), checked("b", "test -f b.txt", &["a"])]);
        let shell = |command: &str| calls("bash", json!({"command": command}));
        let breaks = shell("echo bad > a.txt; touch b.txt");
        let worker = vec![put("good"), say("made it"), breaks, say("made b"), put("good again"), say("repaired")];
        let o = office(vec![forward(), say("ok"), say("done")], vec![add(steps.clone()), say("done")], worker, 0);
        o.team.user_says("go");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let told = seen(&o.worker);
        assert!(told[4].contains("After later changes, it fails") && !told[4].contains("did not finish"));
        assert!(told[4].contains("do not undo it") && told[4].contains("since it passed: a.txt, b.txt"));
        assert_eq!(std::fs::read_to_string(o.cwd.join("a.txt")).unwrap(), "good again\n");
        assert!(seen(&o.manager)[1].contains("repaired"), "told once, at the end");
        // Harmless changes cost no model call.
        let worker = vec![put("good"), say("made it"), shell("touch b.txt"), say("made b")];
        let o = office(vec![forward(), say("ok"), say("done")], vec![add(steps), say("done")], worker, 0);
        o.team.user_says("go");
        assert!(o.settled().await);
        assert_eq!((seen(&o.worker).len(), seen(&o.manager).len()), (4, 2));
    }

    /// Requests start with one worker.
    fn direct(interface: Vec<Message>, manager: Vec<Message>, worker: Vec<Message>) -> Office {
        office_that_allows(false, true, scripted(interface, vec![]), scripted(manager, vec![]), worker, 0)
    }

    #[tokio::test]
    async fn one_worker_is_enough_for_most_requests() {
        let again = [forward(), say("ok"), say("done")];
        let worker = vec![change(), run("true"), say("made a.txt"), say("nothing to do")];
        let o = direct([again.clone(), again].concat(), vec![], worker);
        o.team.user_says("make a.txt, my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        assert!(seen(&o.worker)[0].contains("my words") && seen(&o.worker)[0].contains("SPLIT"));
        assert!(seen(&o.interface)[2].contains("made a.txt") && seen(&o.interface)[2].contains("Files changed: a.txt"));
        // So does the next one.
        o.team.user_says("something else");
        assert!(o.settled().await);
        assert!(seen(&o.worker)[3].contains("something else") && !seen(&o.worker)[3].contains("my words"));
        let asked = o.worker.asked.lock().unwrap().clone();
        assert!(
            asked.len() == 1 && asked[0].contains("made a.txt") && asked[0].contains("## a.txt (new)"),
            "{asked:?}"
        );
        assert!(seen(&o.manager).is_empty());
    }

    #[tokio::test]
    async fn the_work_on_a_request_can_be_undone() {
        // The first change is made by a command, which no tool keeps track of.
        let worker = vec![run("echo bad > a.txt; echo x > b.txt"), say("made it")];
        let o = direct(vec![forward(), say("ok"), say("done")], vec![], worker);
        std::fs::write(o.cwd.join("a.txt"), "old").unwrap();
        assert!(o.team.undo(false, false).await.is_err(), "nothing happened yet");
        o.team.user_says("my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let text = o.team.undo(false, false).await.unwrap();
        assert_eq!(text, "undid \"my words\": a.txt, b.txt");
        assert_eq!(std::fs::read_to_string(o.cwd.join("a.txt")).unwrap(), "old");
        assert!(!o.cwd.join("b.txt").exists());
        o.team.undo(true, false).await.unwrap();
        assert!(o.cwd.join("b.txt").exists());
    }

    #[tokio::test]
    async fn a_second_look_finds_misunderstandings() {
        // The change is made by a command, which no tool keeps track of.
        let worker = vec![put("wrong"), say("made it"), put("right"), say("fixed it")];
        let o = direct(vec![forward(), say("ok"), say("done")], vec![], worker);
        std::fs::write(o.cwd.join("a.txt"), "old\n").unwrap();
        let problem = json!({"request": "my words", "file": "a.txt", "problem": "says wrong"});
        o.worker.forms.lock().unwrap().push_back(json!({"problems": [problem]}));
        o.team.user_says("my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let told = seen(&o.worker);
        let asked = o.worker.asked.lock().unwrap().clone();
        assert!(asked[0].contains("my words") && asked[0].contains("-old\n+wrong"), "{asked:?}");
        assert!(told[2].contains("a.txt: says wrong (\"my words\")"), "{}", told[2]);
        let report = &seen(&o.interface)[2];
        assert!(report.contains("fixed it") && report.contains("Files changed: a.txt"), "{report}");
        assert_eq!((told.len(), asked.len()), (4, 1), "one look only");
    }

    #[tokio::test]
    async fn older_messages_come_back_when_they_matter() {
        let interface = vec![calls("search_history", json!({"query": "sandbox"})), say("we did"), say("no idea")];
        let o = office(interface, vec![], vec![], 0);
        o.interface.forms.lock().unwrap().extend([json!({"choice": "answered"}), json!({"choice": "answered"})]);
        // As after folding: in the file, but not in the window.
        let mut session = Session::at(o.records.with_extension("jsonl"));
        session.append(&Message::new("user", "Commands should run in a sandbox without internet")).unwrap();
        o.team.user_says("where did we discuss the sandbox for commands?");
        o.settled().await;
        o.team.user_says("give me a recipe for apple pie");
        o.settled().await;
        let seen = seen(&o.interface);
        assert!(
            seen[0].contains("# Earlier in this conversation") && seen[0].contains("without internet"),
            "{}",
            seen[0]
        );
        assert!(
            seen[1].contains("- user: Commands should run") && !seen[1].contains("- user: where did"),
            "{}",
            seen[1]
        );
        assert!(!seen[2].contains("# Earlier"), "{}", seen[2]);
    }

    #[tokio::test]
    async fn notes_reach_the_next_request() {
        let worker = vec![put("one"), say("made it"), calls("read", json!({"path": "a.txt"})), put("two"), say("done")];
        let interface = vec![forward(), say("ok"), say("done"), forward(), say("ok"), say("done")];
        let o = direct(interface, vec![], worker);
        std::fs::write(o.cwd.join("a.txt"), "old\n").unwrap();
        let note =
            |text: &str| json!({"note": text, "from": "user", "files": ["a.txt"], "because": [9], "replaces": []});
        let forms = [
            json!({"problems": [], "notes": [note("Revert data stays outside the project, because the user wants it clean.")]}),
            json!({"problems": [], "notes": []}),
        ];
        o.worker.forms.lock().unwrap().extend(forms);
        o.team.user_says("change it");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let notes = o.team.notes().unwrap().all();
        assert_eq!((notes.len(), notes[0].because.len()), (1, 0), "it links only to notes that exist");
        o.team.user_says("keep the undo data inside the project");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let (interface, worker) = (seen(&o.interface), seen(&o.worker));
        assert!(interface[3].contains("1. Revert data stays outside"), "{}", interface[3]);
        assert!(
            worker[2].contains("1. Revert data stays outside") && worker[2].contains("may be wrong or outdated"),
            "{}",
            worker[2]
        );
        assert!(worker[3].contains("changed since: a.txt") || worker[3].contains("about a.txt"), "{}", worker[3]);
        assert!(o.worker.asked.lock().unwrap()[1].contains("1. Revert data stays outside"));
    }

    #[tokio::test]
    async fn a_rule_of_the_user_is_noted_in_their_words() {
        let o = direct(vec![say("fine"); 6], vec![], vec![]);
        let rules = || o.team.notes().unwrap().all().into_iter().map(|n| n.text).collect::<Vec<_>>();
        let says = async |text: &str, words: &str, kind: &str, replaces: Value| {
            let answered = json!({"next": "answered"});
            let found = json!({"kind": kind, "words": words, "replaces": replaces});
            o.interface.forms.lock().unwrap().extend([answered, found]);
            o.team.user_says(text);
            o.settled().await;
        };
        says("Fix it. Never use  tabs here.", "Never use tabs here.", "lasting", json!([])).await;
        assert_eq!(rules(), ["Never use tabs here."]);
        says("Use the name total for it.", "Use the name total for it.", "task", json!([])).await;
        says("Always write tests first.", "Always write tests first, because they matter.", "lasting", json!([])).await;
        assert_eq!(rules().len(), 1, "what the user did not say is not noted");
        says("Tabs are fine from now on.", "Tabs are fine from now on.", "lasting", json!([1, 7])).await;
        assert_eq!(rules(), ["Tabs are fine from now on."]);
    }

    #[tokio::test]
    async fn a_plan_gets_its_second_look_at_the_end() {
        let steps = json!([step("x", &[]), step("y", &["x"])]);
        let worker = vec![put("wrong"), say("made x"), say("made y"), put("right"), say("fixed it")];
        let o = office(vec![forward(), say("ok"), say("done")], vec![add(steps), say("done")], worker, 0);
        std::fs::write(o.cwd.join("a.txt"), "old\n").unwrap();
        let problem = json!({"request": "my words", "file": "a.txt", "problem": "says wrong"});
        o.worker.forms.lock().unwrap().push_back(json!({"problems": [problem]}));
        o.team.user_says("my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let asked = o.worker.asked.lock().unwrap().clone();
        assert_eq!(asked.len(), 1, "one look only");
        assert!(asked[0].contains("my words") && asked[0].contains("-old\n+wrong"), "{asked:?}");
        assert!(asked[0].contains("made x") && asked[0].contains("made y"), "{asked:?}");
        let told = seen(&o.worker);
        assert!(told[3].contains("a.txt: says wrong") && told[3].contains("my words"), "{}", told[3]);
        assert_eq!(seen(&o.manager).len(), 2, "told once, at the end");
        assert!(seen(&o.manager)[1].contains("fixed it"));
    }

    #[tokio::test]
    async fn new_words_reach_a_running_worker_before_its_work_counts() {
        let o = direct(
            vec![forward(), say("ok"), forward(), say("ok"), say("done"), say("done")],
            vec![say("the worker knows"); 2],
            vec![
                calls("bash", json!({"command": "sleep 0.5; echo tabs > a.txt"})),
                say("used tabs"),
                say("now spaces"),
            ],
        );
        o.team.user_says("indent it");
        tokio::time::sleep(Duration::from_millis(200)).await;
        o.team.user_says("use spaces please");
        o.settled().await;
        let told = seen(&o.worker);
        let news = told.iter().position(|m| m.contains("While you worked")).expect("the worker hears of it");
        assert!(told[news].contains("use spaces please") && !told[news].contains("indent it"), "{}", told[news]);
        assert!(o.team.describe_plan().contains("now spaces"), "{}", o.team.describe_plan());
    }

    #[tokio::test]
    async fn a_worker_hears_when_a_file_it_read_has_changed() {
        let o = office(vec![forward(), say("ok"), say("done")], vec![say("ok")], vec![say("x"); 2], 0);
        std::fs::write(o.cwd.join("a.txt"), "one").unwrap();
        let step = |files: &[&str]| Step { files: files.iter().map(|f| f.to_string()).collect(), ..Default::default() };
        let mut ui = AgentUi::new(o.team.setup.screen.clone(), Voice::Worker("x".into()));
        for (files, calls) in [(&["b.txt"][..], 1), (&[][..], 0)] {
            let step = step(files);
            let mut worker = o.team.worker(&step);
            let read = worker.tools.iter().find(|t| t.name() == "read").unwrap().clone();
            read.run(&json!({"path": "a.txt"}), &worker.ctx).await.unwrap();
            std::fs::write(o.cwd.join("a.txt"), format!("two {calls}")).unwrap();
            let before = seen(&o.worker).len();
            let (ok, _) = o.team.catch_up(&step, &mut worker, "r".into(), &mut 0, &mut ui).await;
            let told = seen(&o.worker);
            assert!(ok && told.len() == before + calls, "with a shell, it was most likely the step itself: {told:?}");
            assert!(
                calls == 0
                    || told[before].contains("changed since you last saw them") && told[before].contains("a.txt")
            );
        }
    }

    #[tokio::test]
    async fn the_second_look_has_its_own_model() {
        for works in [true, false] {
            let o = direct(vec![forward(), say("ok"), say("done")], vec![], vec![put("new"), say("made it")]);
            let reviewer = Arc::new(Script { no_schema: true, ..Default::default() });
            if works {
                reviewer.forms.lock().unwrap().push_back(json!({"problems": []}));
            }
            o.team
                .setup
                .shared
                .models
                .lock()
                .await
                .add_for_test(Role::Reviewer, target("near", "strong", reviewer.clone()));
            std::fs::write(o.cwd.join("a.txt"), "old\n").unwrap();
            o.team.user_says("change it");
            assert!(o.settled().await, "{}", o.team.describe_plan());
            assert!(!reviewer.asked.lock().unwrap().is_empty() || !seen(&reviewer).is_empty());
            assert_eq!(o.worker.asked.lock().unwrap().len(), usize::from(!works), "the worker's model stands in");
        }
    }

    #[tokio::test]
    async fn work_taken_over_by_the_manager_is_compared_with_the_start() {
        let plan = calls("plan", json!({"steps": [step("other", &[])], "remove": ["work"]}));
        let worker = vec![put("half"), say("FAILED: too much"), say("did the rest"), put("new"), say("made it")];
        let interface = vec![vec![forward(), say("ok"), say("done")]; 2].concat();
        let o = direct(interface, vec![plan, say("done")], worker);
        std::fs::write(o.cwd.join("a.txt"), "old\n").unwrap();
        o.team.user_says("my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let asked = || o.worker.asked.lock().unwrap().clone();
        assert!(asked().len() == 1 && asked()[0].contains("-old\n+half"), "{:?}", asked());
        // The next request is compared with its own start.
        o.team.user_says("more words");
        assert!(o.settled().await);
        let last = asked().pop().unwrap();
        assert!(last.contains("-half\n+new") && last.contains("more words") && !last.contains("my words"), "{last}");
    }

    #[tokio::test]
    async fn a_request_that_is_passed_on_twice_is_done_once() {
        let o = direct(vec![forward(), forward(), say("ok"), say("done")], vec![], vec![say("did it")]);
        o.team.user_says("my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        assert!(seen(&o.manager).is_empty() && seen(&o.worker).len() == 1);
        assert!(seen(&o.interface)[3].contains("did it"));
    }

    #[tokio::test]
    async fn more_workers_come_when_the_work_has_parts() {
        let plan = add(json!([editor("a"), editor("b")]));
        let worker = vec![say("SPLIT: a.txt and b.txt are separate"), say("r1"), say("r2")];
        let o = direct(vec![forward(), say("ok"), say("done")], vec![plan, say("done")], worker);
        o.team.user_says("my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let told = seen(&o.manager);
        assert!(told[0].contains("my words") && told[0].contains("a.txt and b.txt are separate"), "{told:?}");
        assert!(!o.team.describe_plan().contains("work:") && o.team.board().retries == 0);
    }

    #[tokio::test]
    async fn the_manager_takes_over_when_one_worker_fails() {
        let plan = calls("plan", json!({"steps": [step("other", &[])], "remove": ["work"]}));
        let worker = vec![say("FAILED: no idea"), say("did it")];
        let o = direct(vec![forward(), say("ok"), say("done")], vec![plan, say("done")], worker);
        o.team.user_says("my words");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        assert!(seen(&o.manager)[0].contains("my words") && seen(&o.manager)[0].contains("no idea"));
        // A user who wants to see the plan first gets one.
        let o = direct(vec![forward(), say("ok"), say("see")], vec![add(json!([step("a", &[])]))], vec![say("r")]);
        o.team.pause();
        o.team.user_says("my words");
        o.settled().await;
        assert!(seen(&o.worker).is_empty() && seen(&o.manager)[0].contains("my words"));
    }

    #[tokio::test]
    async fn a_skipped_check_does_not_count_as_passed() {
        let interface = scripted(vec![forward(), say("ok"), say("done")], vec![]);
        let manager = scripted(vec![add(json!([checked("a", "true", &[])])), say("done")], vec![]);
        // Nobody is there to approve the check.
        let o = office_that_allows(true, false, interface, manager, vec![say("made it")], 0);
        o.team.user_says("go");
        assert!(o.settled().await);
        assert_eq!(o.team.unverified().as_deref(), Some("a"));
        assert!(o.team.describe_plan().contains("(NOT CHECKED)"), "{}", o.team.describe_plan());
        assert!(seen(&o.manager)[1].contains("nobody knows if it works: a"));
    }

    #[tokio::test]
    async fn a_step_that_was_put_off_learns_what_changed() {
        let o = office(vec![], vec![], vec![say("r"); 3], 0);
        std::fs::write(o.cwd.join("a.txt"), "old").unwrap();
        o.team
            .board()
            .plan
            .add(vec![Step { key: "x".into(), title: "X".into(), description: "X".into(), ..Default::default() }])
            .unwrap();
        o.team.board().plan.start_next(1);
        o.team.board().blocked.insert("x".into(), "a.txt".into());
        let mut ui = AgentUi::new(o.team.setup.screen.clone(), Voice::Worker("x".into()));
        assert!(o.team.postpone("x", "half done", &mut ui).await);
        std::fs::write(o.cwd.join("a.txt"), "changed by another").unwrap();
        o.team.dispatch().await;
        for _ in 0..200 {
            if !seen(&o.worker).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let told = seen(&o.worker).remove(0);
        assert!(told.contains("half done") && told.contains("others changed since that attempt\na.txt"), "{told}");
        assert!(o.team.board().put_off.is_empty());
    }

    #[tokio::test]
    async fn checks_that_change_files_do_not_go_on_forever() {
        let steps =
            json!([checked("a", "date >> log; echo $RANDOM >> x", &[]), checked("b", "echo $RANDOM >> y", &[])]);
        let o = office(vec![forward(), say("ok"), say("done")], vec![add(steps), say("done")], vec![say("r"); 2], 0);
        o.team.user_says("go");
        assert!(o.settled().await);
        assert!(std::fs::read_to_string(o.cwd.join("log")).unwrap().lines().count() <= 2);
    }

    #[tokio::test]
    async fn failed_attempts_are_limited_for_the_whole_request() {
        // A manager that never gives up, with a new step every time.
        let next = |i: usize| {
            let old = if i == 0 { vec![] } else { vec![format!("s{}", i - 1)] };
            calls("plan", json!({"steps": [step(&format!("s{i}"), &[])], "remove": old}))
        };
        let interface = [vec![forward()], vec![say("ok"); 8], vec![forward()], vec![say("ok"); 5]].concat();
        let worker = [vec![say("FAILED: no"); MAX_RETRIES], vec![say("fine")]].concat();
        let o = office(interface, (0..=MAX_RETRIES).map(next).chain([say("done"); 1]).collect(), worker, 0);
        o.team.user_says("go");
        assert!(!o.settled().await && o.team.is_paused());
        assert_eq!(seen(&o.worker).len(), MAX_RETRIES);
        assert!(seen(&o.interface).iter().any(|m| m.contains("attempts at this request have failed")));
        o.team.go().await;
        assert!(o.settled().await, "{}", o.team.describe_plan());
    }

    /// As many different calls as a step of medium size has.
    fn no_end(path: &str) -> Vec<Message> {
        let write = |i| calls("bash", json!({"command": format!("echo wrong {i} > {path}")}));
        (0..Size::Medium.max_steps()).map(write).collect()
    }

    #[tokio::test]
    async fn attempts_that_run_out_of_steps_do_not_pile_up() {
        let next = |i: usize| {
            let old = if i < 2 { vec![] } else { vec![format!("s{}", i - 1)] };
            calls("plan", json!({"steps": [step(&format!("s{i}"), &[])], "remove": old}))
        };
        let good = calls("bash", json!({"command": "printf good > good.txt"}));
        let worker = [vec![good, say("made it")], no_end("a.txt"), no_end("b.txt"), no_end("a.txt")].concat();
        let interface = vec![forward(), say("ok"), say("ok"), say("ok")];
        let o = office(interface, (0..4).map(next).chain(vec![say("ok"); 3]).collect(), worker, 0);
        std::fs::write(o.cwd.join("a.txt"), "old").unwrap();
        let tried = |s: &str| json!({"tried": s, "learned": "it is hard"});
        // The second look at the good step finds nothing.
        o.worker.forms.lock().unwrap().extend([json!({"problems": []}), tried("one"), tried("two"), tried("three")]);
        o.team.user_says("go");
        assert!(!o.settled().await && o.team.is_paused(), "{}", o.team.describe_plan());
        let manager = seen(&o.manager).join("\n");
        assert!(manager.contains("Put back: a.txt, b.txt") && manager.contains("What was tried: two"), "{manager}");
        assert!(!o.cwd.join("b.txt").exists(), "the third attempt started without what the second left");
        assert_eq!(std::fs::read_to_string(o.cwd.join("good.txt")).unwrap(), "good", "finished work stays");
        assert!(seen(&o.interface).iter().any(|m| m.contains("3 attempts at this request have failed")));
        o.team.undo(false, false).await.unwrap();
        assert_eq!(std::fs::read_to_string(o.cwd.join("a.txt")).unwrap(), "old");
    }

    #[test]
    fn a_step_with_a_check_runs_alone() {
        let (_d, ctx) = crate::tools::test_ctx();
        let step = |check: &str| parse_step(&json!({"key": "x", "task": "X", "files": ["a"], "check": check}), &ctx);
        assert_eq!(step("`cargo test`").unwrap().check, "cargo test");
        assert_eq!(step("cargo test").unwrap().reach(), Reach::Everything);
        assert!(step("None").unwrap().check.is_empty() && step("").unwrap().reach() != Reach::Everything);
    }

    #[tokio::test]
    async fn a_worker_can_ask_and_get_an_answer() {
        let o = office(
            vec![forward(), say("ok"), say("done")],
            vec![
                add(json!([{"key": "x", "task": "X"}])),
                calls("answer_worker", json!({"key": "x", "answer": "use tabs"})),
                say(""),
                say("done"),
            ],
            vec![calls("ask_manager", json!({"question": "tabs or spaces?"})), say("used tabs")],
            0,
        );
        o.team.user_says("go");
        assert!(o.settled().await);
        assert!(seen(&o.manager)[1].contains("tabs or spaces?"));
        assert_eq!(seen(&o.worker)[1], "use tabs");
    }

    fn editor(key: &str) -> Value {
        json!({"key": key, "task": format!("do {key}"), "files": [format!("{key}.txt")]})
    }

    #[tokio::test]
    async fn a_question_is_answered_even_if_the_manager_forgets() {
        // It changes the plan, which ends its turn, but does not reply.
        let forms = |last: Value| {
            vec![json!({"steps": [editor("a")]}), json!({"parts": []}), json!({"steps": [editor("b")]}), last]
        };
        for (answer, told) in
            [(json!({"next": "answer", "answer": "b does it"}), "b does it"), (json!({}), "own judgment")]
        {
            let manager =
                scripted(vec![calls("plan", json!({})), calls("plan", json!({})), say("done")], forms(answer));
            let worker = vec![calls("ask_manager", json!({"question": "b.txt too?"})), say("r"), say("r")];
            let o = office_with(vec![forward(), say("ok"), say("done")], manager, worker, 0);
            o.team.user_says("go");
            assert!(o.settled().await, "{}", o.team.describe_plan());
            assert!(seen(&o.worker).iter().any(|m| m.contains(told)), "{:?}", seen(&o.worker));
            assert!(o.team.board().questions.is_empty());
        }
    }

    #[tokio::test]
    async fn a_worker_gets_a_free_file_and_leaves_a_taken_one() {
        let put = |path: &str| calls("write", json!({"path": path, "content": "x"}));
        // Both workers share one script, so the first one to run is `a`.
        for (path, runs) in [("free.txt", 2), ("b.txt", 3)] {
            let plan = vec![add(json!([editor("a"), editor("b")])), say("done")];
            let worker = vec![put(path), say("r1"), say("r2"), say("r3"), say("r4")];
            let o = office(vec![forward(), say("ok"), say("done")], plan, worker, 50);
            o.team.user_says("go");
            assert!(o.settled().await, "{}", o.team.describe_plan());
            let starts: Vec<_> = seen(&o.worker).into_iter().filter(|m| m.contains("# Your step")).collect();
            assert_eq!(starts.len(), runs, "{starts:?}");
            assert_eq!(o.cwd.join(path).exists(), runs == 2);
            assert!(runs == 2 || starts[2].contains("An earlier attempt"), "{starts:?}");
            assert!(o.team.board().blocked.is_empty());
        }
    }

    #[tokio::test]
    async fn a_failed_step_is_never_left_behind_in_silence() {
        let first = || json!({"steps": [step("x", &[])]});
        let fail = || say("FAILED: no");
        // The manager says nothing at all, but wants to go on when asked.
        let forms = vec![
            first(),
            json!({"parts": []}),
            json!({"next": "change_plan"}),
            json!({"steps": [step("y", &[])]}),
            json!({"steps": [step("y", &[])], "remove": ["x"]}),
        ];
        let manager = scripted(vec![calls("plan", json!({})), say(""), say("done")], forms);
        let o = office_with(vec![forward(), say("ok"), say("done")], manager, vec![fail(), say("fine")], 0);
        o.team.user_says("go");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        assert!(!o.team.describe_plan().contains("x:"), "a plan that kept the failed step was sent back");
        // It gives up without telling anyone.
        let manager = scripted(
            vec![calls("plan", json!({})), say("")],
            vec![first(), json!({"parts": []}), json!({"next": "tell_user"})],
        );
        let o = office_with(vec![forward(), say("ok"), say("sorry")], manager, vec![fail()], 0);
        o.team.user_says("go");
        assert!(!o.settled().await);
        assert!(seen(&o.interface)[2].contains("Held up by failed steps: x"));
        // It removes the failed step and gives no other. That goes back.
        let forms = vec![
            first(),
            json!({"parts": []}),
            json!({"steps": [], "remove": ["x"]}),
            json!({"steps": [step("y", &[])], "remove": ["x"]}),
        ];
        let manager = scripted(vec![calls("plan", json!({})), calls("plan", json!({})), say("done")], forms);
        let o = office_with(vec![forward(), say("ok"), say("done")], manager, vec![fail(), say("fine")], 0);
        o.team.user_says("go");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        assert!(o.team.describe_plan().contains("y:"), "{}", o.team.describe_plan());
    }

    #[tokio::test]
    async fn the_user_hears_how_it_ended_after_the_last_change_of_the_plan() {
        // `x` turns out not to be needed, so nothing runs after the change.
        let forms = vec![
            json!({"steps": [step("a", &[]), step("x", &["a"])]}),
            json!({"parts": []}),
            json!({"steps": [], "remove": ["x"]}),
        ];
        let manager = scripted(vec![calls("plan", json!({})), calls("plan", json!({})), say("a was enough")], forms);
        let worker = vec![say("made a"), say("FAILED: no")];
        let o = office_with(vec![forward(), say("ok"), say("done")], manager, worker, 0);
        o.team.user_says("go");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        assert!(seen(&o.interface).iter().any(|m| m.contains("a was enough")), "{:?}", seen(&o.interface));
    }

    #[tokio::test]
    async fn a_request_that_is_not_passed_on_is_not_called_sent() {
        let interface = vec![forward(), say("ok"), forward(), say("all done")];
        let o = direct(interface, vec![], vec![say("made it")]);
        o.team.user_says("go");
        assert!(o.settled().await, "{}", o.team.describe_plan());
        let results = seen(&o.interface);
        let got = |text: &str| results.iter().any(|r| r.starts_with(text));
        assert!(got(prompt::PASSED_ON) && got(prompt::ALREADY_DONE), "{results:#?}");
        assert_eq!(seen(&o.worker).len(), 1);
    }

    #[tokio::test]
    async fn an_investigation_nobody_uses_goes_back() {
        let look = json!({"key": "look", "task": "look", "read_only": true});
        let used = json!({"steps": [look, step("a", &["look"])]});
        let parts = |key: &str| json!({"parts": [{"part": "it", "step": key}]});
        let (_o, plan) =
            planned(vec![json!({"steps": [look, step("a", &[])]}), parts("a"), used, parts("a")], false).await;
        assert!(plan.contains("after look"), "{plan}");
        // Fine when the user asked for it.
        let (o, _) =
            planned(vec![json!({"steps": [look, step("a", &[])]}), parts("look"), json!("unused")], false).await;
        assert_eq!(o.manager.forms.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn an_unanswered_question_does_not_hang_an_unattended_run() {
        let o = office(
            vec![forward(), say("ok"), say("I need to know")],
            vec![add(json!([{"key": "x", "task": "X"}])), say("no idea")],
            vec![calls("ask_manager", json!({"question": "?"}))],
            0,
        );
        o.team.user_says("go");
        assert!(!o.settled().await, "settles, but unfinished");
    }

    #[tokio::test]
    async fn pausing_stopping_and_resuming() {
        let o = office(
            vec![forward(), say("ok"), say("have a look"), say("done")],
            vec![add(json!([{"key": "x", "task": "X"}])), say("done")],
            vec![calls("bash", json!({"command": "sleep 5; touch late"})), say("r")],
            0,
        );
        o.team.pause();
        o.team.user_says("plan it");
        assert!(!o.settled().await);
        assert_eq!((o.team.running(), seen(&o.worker).len()), (0, 0));
        o.team.go().await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(o.team.running(), 1);
        o.team.stop();
        assert!(!o.settled().await && o.team.is_paused());
        let saved = Session::last_plan(&o.records.join("plan.jsonl")).unwrap();
        assert!(saved.has_ready(), "the step is pending again");
        o.team.go().await;
        assert!(o.settled().await);
        assert!(!o.cwd.join("late").exists());
    }

    /// Forms answered by the manager's model: drafts of a plan and reviews.
    async fn planned(forms: Vec<Value>, no_schema: bool) -> (Office, String) {
        let manager = Script {
            replies: Mutex::new([calls("plan", json!({})), say("done")].into()),
            forms: Mutex::new(forms.into()),
            no_schema,
            ..Default::default()
        };
        let o = office_with(vec![forward(), say("ok"), say("done")], manager, vec![say("r"); 3], 0);
        o.team.pause();
        o.team.user_says("fix add, then add multiply");
        o.settled().await;
        let plan = o.team.describe_plan();
        (o, plan)
    }

    fn step(key: &str, after: &[&str]) -> Value {
        json!({"key": key, "task": format!("do {key}"), "after": after})
    }

    #[tokio::test]
    async fn problems_in_a_plan_go_back_to_the_model() {
        let forms = vec![
            json!({"steps": [step("a", &["ghost"])]}),
            json!({"steps": [step("a", &[]), step("a", &[])]}),
            json!({"steps": [step("a", &[]), step("b", &["a"])]}),
            json!({"parts": [{"part": "fix add", "step": "a"}]}),
        ];
        let (o, plan) = planned(forms, false).await;
        assert!(plan.contains("[ ] a: do a") && plan.contains("[ ] b: do b (after a)"), "{plan}");
        assert!(o.manager.forms.lock().unwrap().is_empty());
        assert_eq!(seen(&o.manager).len(), 1, "the drafts are not part of the conversation");
    }

    #[tokio::test]
    async fn a_plan_that_forgets_something_is_extended() {
        let forms = vec![
            json!({"steps": [step("a", &[])]}),
            json!({"parts": [{"part": "fix add", "step": "a"}, {"part": "add multiply", "step": "NONE"}]}),
            json!({"steps": [step("a", &[]), step("b", &[])]}),
            json!({"parts": [{"part": "add multiply", "step": "b"}]}),
        ];
        // The same without schema support, where the shape is only described.
        for no_schema in [false, true] {
            let (_o, plan) = planned(forms.clone(), no_schema).await;
            assert!(plan.contains("b: do b"), "{plan}");
        }
    }

    #[tokio::test]
    async fn an_unusable_plan_is_not_applied() {
        let bad = json!({"steps": [step("a", &["b"]), step("b", &["a"])]});
        let (o, _) = planned(vec![bad; 3], false).await;
        assert!(o.team.board().plan.is_empty());
        assert!(seen(&o.manager)[1].contains("cycle"));
    }

    fn scripted(replies: Vec<Message>, forms: Vec<Value>) -> Script {
        Script { replies: Mutex::new(replies.into()), forms: Mutex::new(forms.into()), ..Default::default() }
    }

    #[tokio::test]
    async fn a_request_is_not_lost_when_nobody_acts() {
        // Both only talk about acting. The questions afterwards make it happen.
        let interface = scripted(vec![say("I will tell the manager."), say("done")], vec![json!({"next": "pass_on"})]);
        let forms = vec![
            json!({"next": "make_plan"}),
            json!({"steps": [step("x", &[])]}),
            json!({"parts": [{"part": "it", "step": "x"}]}),
        ];
        let manager = scripted(vec![say("Now making the changes."), say("all done")], forms);
        let o = office_of(interface, manager, vec![say("r")], 0);
        o.team.user_says("fix the bug");
        assert!(o.settled().await);
        assert_eq!(seen(&o.worker).len(), 1);
        assert!(seen(&o.manager)[0].contains("fix the bug"));
        let told = seen(&o.interface);
        assert!(told.len() == 2 && told[1].contains("all done"), "{told:?}");
    }

    #[tokio::test]
    async fn chat_stays_with_the_interface_agent() {
        let interface = scripted(vec![say("It is a parser.")], vec![json!({"next": "answered"})]);
        let o = office_of(interface, scripted(vec![], vec![]), vec![], 0);
        o.team.user_says("what is this project?");
        assert!(o.settled().await);
        assert!(seen(&o.manager).is_empty());
    }

    #[tokio::test]
    async fn undone_work_is_not_a_success() {
        let ask = vec![json!({"next": "wait_for_user"})];
        let o = office_with(vec![forward(), say("ok"), say("?")], scripted(vec![say("Which one?")], ask), vec![], 0);
        o.team.user_says("delete it");
        assert!(!o.settled().await);
        assert!(seen(&o.interface)[2].contains("Which one?"));
        // The manager's model is unreachable.
        let o = office(vec![forward(), say("ok"), say("sorry")], vec![], vec![], 0);
        o.team.user_says("fix it");
        assert!(!o.settled().await);
    }
}
