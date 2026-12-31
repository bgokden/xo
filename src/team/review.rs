//! A second look at finished work, and what is noted down from it and from the user.
use super::*;

/// Notes from one second look.
const MAX_NOTES: usize = 2;

/// Bytes of changes shown for a second look. With a small context window, about
/// a quarter of it.
const MAX_REVIEW: usize = 60_000;

/// Words in the shortest message that can state a rule.
const MIN_RULE: usize = 3;

/// Bytes of a message in which a rule is looked for. The rest is most likely pasted.
const MAX_RULE_CHECK: usize = 4000;

impl Team {
    /// Save a lasting rule in the user's message. This is a question of its own, because small models answer it well
    /// but hardly ever think of `remember`. The note has the user's own words, because models invent reasons.
    pub(super) async fn note_rule(self: &Arc<Self>, message: &str, ui: &mut AgentUi) {
        let Some(notes) = self.notes.clone() else { return };
        if message.split_whitespace().count() < MIN_RULE {
            return;
        }
        let message = clip_head(message, MAX_RULE_CHECK);
        let mut rules = notes.all();
        rules.retain(|n| n.from == Source::User);
        let mut asker = self.agent(Role::Interface, "", Session::at(PathBuf::new()));
        asker.pinned = None;
        if !asker.ready(ui).await {
            return;
        }
        let answer =
            json!({"kind": {"type": "string", "enum": ["task", "talk", "lasting"]}, "words": {"type": "string"}});
        let ask = format!("{}\n\n# The message\n{message}", prompt::RULE_CHECK);
        // Without an answer, there is no note. That is no reason to bother the user.
        let Ok(found) = asker.ask_json(&[Message::new("user", ask)], &object(answer.clone())).await else { return };
        // Asked for both at once, small models miss rules as soon as there are earlier ones. Asked for nothing but the
        // rules that are taken back, they find too many.
        let mut replaces = vec![];
        if !rules.is_empty() {
            let list: Vec<_> = rules.iter().map(|n| format!("{}. {}", n.id, n.text)).collect();
            let ask = format!(
                "{}\n\n{}\n\n# Earlier rules\n{}\n\n# The message\n{message}",
                prompt::RULE_CHECK,
                prompt::RULES_TAKEN_BACK,
                list.join("\n")
            );
            let mut answer = answer;
            answer["replaces"] = json!({"type": "array", "items": {"type": "integer"}});
            let taken = asker.ask_json(&[Message::new("user", ask)], &object(answer)).await.unwrap_or_default();
            if taken["kind"] != "talk" {
                replaces = taken["replaces"].as_array().cloned().unwrap_or_default();
                replaces.retain(|id| rules.iter().any(|n| id.as_u64() == Some(n.id.into())));
            }
        }
        let plain = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut words = plain(found["words"].as_str().unwrap_or(""));
        let theirs = !words.is_empty() && plain(&message).contains(&words);
        // A task can take back an earlier rule too. Without the exact words for it, the whole message is the note.
        let takes_back = !replaces.is_empty();
        if takes_back && !theirs {
            words = plain(&message);
            while words.len() > MAX_NOTE {
                words.truncate(words.rfind(' ').unwrap_or(0));
            }
        } else if !takes_back && (found["kind"] != "lasting" || !theirs) {
            return;
        }
        // Next to a task, models take its details for rules. A message that is nothing but the rule has no such details.
        if !takes_back && words != plain(&message) {
            let ask = format!("{}\n\n# The message\n{message}\n\n# The marked sentence\n{words}", prompt::RULE_SCOPE);
            let form = object(json!({"about": {"type": "string", "enum": ["this", "project"]}}));
            let about = asker.ask_json(&[Message::new("user", ask)], &form).await.unwrap_or_default();
            if about["about"] == "this" {
                ui.notice(&format!(
                    "not noted, only about this task: {words} (to keep it as a rule, send it on its own)"
                ));
                return;
            }
        }
        self.note_down(Source::User, &json!({"note": words, "replaces": replaces}), &rules, ui).await;
    }

    /// The files that differ from `before` by whatever means, and the state now.
    pub(super) async fn changed_since(&self, before: &str) -> Option<(Vec<String>, State)> {
        let now = self.history.save().await.ok()?;
        Some((self.history.changed(before, &now).await.ok()?, now))
    }

    /// Have someone who did not do the work compare the changes with the user's
    /// words. A worker's own tests cannot show what it misunderstood. Returns
    /// the problems, if any.
    pub(super) async fn second_look(self: &Arc<Self>, before: &str, report: &str, ui: &mut AgentUi) -> Option<String> {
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
            self.note_down(Source::Work, note, &known, ui).await;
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
    pub(super) async fn review(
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

    /// Save a note. It can only link to notes that the model was shown. The model does not say who it is from, because
    /// it took its own remarks for the user's words, and those must be followed.
    pub(super) async fn note_down(&self, from: Source, given: &Value, known: &[Note], ui: &mut AgentUi) {
        let Some(notes) = self.notes.clone() else { return };
        let list = |k: &str| given[k].as_array().cloned().unwrap_or_default();
        let ids = |k: &str| -> Vec<u32> {
            let ids = list(k).iter().filter_map(|v| v.as_u64()?.try_into().ok()).collect::<Vec<_>>();
            ids.into_iter().filter(|id| known.iter().any(|n| n.id == *id)).collect()
        };
        let note = Note {
            text: given["note"].as_str().unwrap_or("").into(),
            from,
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

    /// A second look at a plan before its last step counts as done, so that a
    /// message from the user still meets work in progress. Returns the step
    /// that corrects what it found.
    pub(super) async fn last_look(self: &Arc<Self>, key: &str, report: &str, ui: &mut AgentUi) -> Option<Step> {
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
}
