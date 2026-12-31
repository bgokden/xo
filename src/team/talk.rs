//! The tools that agents use to talk to each other and to change the plan.
use super::*;

pub(super) struct TellManager(pub(super) Arc<Team>);
pub(super) struct TellUser(pub(super) Arc<Team>);
pub(super) struct EditPlan(pub(super) Arc<Team>);
pub(super) struct AnswerWorker(pub(super) Arc<Team>);
/// The latest commands, for a report.
pub(super) fn commands(ran: &[(String, bool)]) -> String {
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

pub(super) struct AskManager {
    pub(super) team: Arc<Team>,
    pub(super) key: String,
}

pub(super) fn text<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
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
pub(super) struct SearchHistory(pub(super) PathBuf);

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
pub(super) struct Remember(pub(super) Arc<Notes>);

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
pub(super) fn normalize(key: &str) -> String {
    let safe = |c: char| if c.is_ascii_alphanumeric() || c == '_' { c } else { '-' };
    key.trim().chars().take(40).map(safe).collect()
}

/// A list of strings; models also send a bare string.
pub(super) fn strings(v: &Value) -> Vec<String> {
    match v {
        Value::String(s) if !s.is_empty() => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(Value::as_str).map(String::from).collect(),
        _ => vec![],
    }
}

pub(super) fn parse_step(v: &Value, ctx: &Ctx) -> Result<Step> {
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

pub(super) fn clip_line(s: &str, max: usize) -> String {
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
pub(super) fn object(properties: Value) -> Value {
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
