//! How a step is carried out: a worker, its check, and what follows from the outcome.
use super::*;
use crate::plan::MAX_RESULT;

/// Times a worker looks at what happened meanwhile. More could go on for as long as others work.
const MAX_CATCH_UP: usize = 2;

/// Times a worker is sent back to a failed command.
const MAX_CORRECTIONS: usize = 2;

/// Room in a result for remarks about the report.
const MARGIN: usize = 200;

/// Attempts at passing a check before the manager has to decide.
const MAX_ROUNDS: usize = 3;

/// A failure without its numbers, such as times and process ids, so that the
/// same failure is recognized.
fn essence(output: &str) -> String {
    output.chars().filter(|c| !c.is_ascii_digit()).collect()
}

/// Some models write `**FAILED**: ...`.
fn plain_start(text: String) -> String {
    let marks = ['*', '#', '_', '`', ' '];
    let plain = text.trim_start_matches(marks);
    match ["FAILED", SPLIT].iter().find(|word| plain.starts_with(*word)) {
        Some(word) => format!("{word}{}", plain[word.len()..].trim_start_matches(['*', '_', '`'])),
        None => text,
    }
}

/// A report without lines that only xo adds, from what the tools show. Models copy them from the reports of earlier
/// steps.
fn own_words(text: &str) -> String {
    let is_shown = |line: &str| [CHANGED, COMMANDS].iter().any(|start| line.starts_with(start.trim_start()));
    text.lines().filter(|line| !is_shown(line)).collect::<Vec<_>>().join("\n").trim().to_string()
}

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

impl Team {
    /// Run the check of `step` and remember what the project looked like.
    pub(super) async fn check(&self, worker: &Agent, step: &Step, ui: &mut AgentUi) -> Check {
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
    pub(super) async fn reopen_outdated(&self) {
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
    pub(super) fn claims(self: &Arc<Self>, key: &str) -> Claim {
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
    pub(super) async fn carry_out(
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
        // What the worker's tools show.
        let mut shown = String::new();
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
                    shown += &format!("\n\nThe last command failed:\n{}", clip_tail(output, 1000));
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
            shown += &format!("{COMMANDS}{}", commands(&worker.work.ran));
        }
        if !changed.is_empty() {
            shown += &format!("{CHANGED}{}", clip_head(&changed.join(", "), 600));
        }
        if !step.whole || !ok {
            // The plan keeps only so much of a report, and this part matters more than the worker's words.
            report = clip_head(&report, MAX_RESULT.saturating_sub(shown.len() + MARGIN).max(300));
        }
        (ok, report + &shown)
    }

    /// Before work counts as done, have the worker look at what happened meanwhile: new words of the user, and changes
    /// to files it has read. `heard` is how much of what was asked it knows.
    pub(super) async fn catch_up(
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

    /// Whether a worker that used neither `write` nor `edit` did its work. Small models describe changes instead of
    /// making them, and a check that passed before the work passes without it too.
    async fn is_done(&self, key: &str, worker: &Agent) -> bool {
        // Only one step works on a whole request, so all changes since then are its own.
        let before = {
            let b = self.board();
            b.before.clone().filter(|_| b.plan.get(key).is_some_and(|s| s.whole))
        };
        if let Some(before) = before
            && self.changed_since(&before).await.is_some_and(|(files, _)| !files.is_empty())
        {
            return true;
        }
        // Without a usable answer, its report counts.
        worker.choose(prompt::DONE_CHECK, &["still_to_do", "finished"]).await.as_deref() != Some("still_to_do")
    }

    /// Let the worker work, and send it back while its tests are failing or
    /// missing. If the step has a check, that decides about the tests.
    pub(super) async fn supervise(
        &self,
        key: &str,
        worker: &mut Agent,
        mut message: String,
        has_check: bool,
        ui: &mut AgentUi,
    ) -> (bool, String) {
        let can_test = worker.tools.iter().any(|t| t.name() == "bash");
        let can_change = worker.tools.iter().any(|t| t.name() == "write");
        let (mut corrections, mut reminded) = (0, false);
        loop {
            let text = match worker.run(&message, ui).await {
                Ok(Outcome::Answer(text)) if text.is_empty() => return (false, "ended without a report".into()),
                Ok(Outcome::Answer(text)) => own_words(&plain_start(text)),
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
            } else if can_change && !changed && !self.is_done(key, worker).await {
                if corrections == MAX_CORRECTIONS {
                    return (false, format!("Nothing was changed, only described.\n\n{text}"));
                }
                corrections += 1;
                ui.notice("it only described the work, so it is not done yet");
                prompt::ONLY_WORDS.into()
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

    pub(super) fn worker(self: &Arc<Self>, step: &Step) -> Agent {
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

    pub(super) async fn finish(self: &Arc<Self>, key: &str, ok: bool, report: &str, ui: &mut AgentUi) {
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
        // Before the project is saved, because new work may begin meanwhile.
        let outcome = self.outcome(ok, &report);
        if self.running() == 0 {
            self.history.close().await;
        }
        if let Some((to, text)) = outcome {
            to.send(text);
        }
    }

    /// Who has to hear about a finished step, and what.
    fn outcome(&self, ok: bool, report: &str) -> Option<(&Outbox, String)> {
        let mut b = self.board();
        if ok && b.plan.is_complete() && b.direct.take().is_some() {
            // Nobody but this worker was involved, so its report is the outcome.
            b.news.clear();
            return Some((&self.to_interface, format!("[Message from the manager]\n{report}")));
        }
        // Successful steps speak for themselves. The manager is needed when
        // something failed or when nothing is left to do.
        if (ok && !b.workers.is_empty()) || b.news.is_empty() {
            return None;
        }
        let news = std::mem::take(&mut b.news);
        let reports: Vec<String> = news.iter().filter_map(|k| b.plan.get(k)).map(report_of).collect();
        let text = format!("[Finished steps]\n{}\n\n{}", reports.join("\n\n"), b.plan.outlook());
        drop(b);
        Some((&self.to_manager, self.missed() + &text))
    }
}
