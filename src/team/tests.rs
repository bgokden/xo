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
    until(|| o.team.running() == 1).await;
    o.team.user_says("how is it going?");
    let asked = || seen(&o.interface).into_iter().find(|m| m.contains("how is it going?"));
    until(|| asked().is_some()).await;
    let last = asked().unwrap();
    assert!(last.contains("[>] slow"), "{last}");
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
    let (ok, told, report) = one_step(vec![change(), run("exit 3"), say("all good"), run("true"), say("fixed")]).await;
    assert!(ok && told[3].contains("last command failed"), "{told:?}");
    assert!(report.contains("Files changed: a.txt") && !report.contains("command failed"), "{report}");
    assert!(report.contains("Commands run: `exit 3` (failed), `true`\n"), "{report}");

    let (ok, _, report) = one_step(vec![change(), run("exit 3"), say("good"), say("good"), say("good")]).await;
    assert!(!ok && report.contains("x (FAILED)") && report.contains("exit status: 3"), "{report}");
}

#[tokio::test]
async fn describing_the_work_is_not_doing_it() {
    let plan = say("The changes required are as follows: ...");
    let go = |idle: usize, worker: Vec<Message>| async move {
        let o = direct(vec![forward(), say("ok"), say("done")], vec![say("ok"), say("ok")], worker);
        *o.worker.idle.lock().unwrap() = idle;
        o.team.user_says("rename it");
        let ok = o.settled().await;
        (ok, seen(&o.worker), o)
    };
    let (ok, told, o) = go(1, vec![plan.clone(), change(), run("true"), say("did it")]).await;
    assert!(ok && told[1].contains("described the work") && o.cwd.join("a.txt").exists(), "{told:?}");
    // It never does anything.
    let (ok, told, o) = go(9, vec![plan.clone(); 4]).await;
    assert!(!ok && told.len() == 3, "{told:?}");
    assert!(o.team.describe_plan().contains("only described"), "{}", o.team.describe_plan());
    // Commands can do the work too, and then nobody has to be asked.
    let (ok, told, o) = go(1, vec![run("echo x > b.txt"), say("did it")]).await;
    assert!(ok && told.len() == 2 && *o.worker.idle.lock().unwrap() == 1, "{told:?}");
}

#[tokio::test]
async fn a_check_that_passed_before_does_not_prove_that_work_was_done() {
    let step = json!([{"key": "x", "task": "X", "check": "true"}]);
    let worker = vec![say("I would change a.txt"), change(), say("did it")];
    let o = office(vec![forward(), say("ok"), say("done")], vec![add(step), say("done")], worker, 0);
    *o.worker.idle.lock().unwrap() = 1;
    o.team.user_says("go");
    assert!(o.settled().await && o.cwd.join("a.txt").exists(), "{}", o.team.describe_plan());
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
    let (ok, told, _) = one_step(vec![write("{"), run("true"), say("done"), write("{}"), run("true"), say("ok")]).await;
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
    assert!(asked.len() == 1 && asked[0].contains("made a.txt") && asked[0].contains("## a.txt (new)"), "{asked:?}");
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
    assert!(seen[0].contains("# Earlier in this conversation") && seen[0].contains("without internet"), "{}", seen[0]);
    assert!(seen[1].contains("- user: Commands should run") && !seen[1].contains("- user: where did"), "{}", seen[1]);
    assert!(!seen[2].contains("# Earlier"), "{}", seen[2]);
}

#[tokio::test]
async fn notes_reach_the_next_request() {
    let worker = vec![put("one"), say("made it"), calls("read", json!({"path": "a.txt"})), put("two"), say("done")];
    let interface = vec![forward(), say("ok"), say("done"), forward(), say("ok"), say("done")];
    let o = direct(interface, vec![], worker);
    std::fs::write(o.cwd.join("a.txt"), "old\n").unwrap();
    let note = |text: &str| json!({"note": text, "from": "user", "files": ["a.txt"], "because": [9], "replaces": []});
    let forms = [
        json!({"problems": [], "notes": [note("Revert data stays outside the project, because the user wants it clean.")]}),
        json!({"problems": [], "notes": []}),
    ];
    o.worker.forms.lock().unwrap().extend(forms);
    o.team.user_says("change it");
    assert!(o.settled().await, "{}", o.team.describe_plan());
    let notes = o.team.notes().unwrap().all();
    assert_eq!((notes.len(), notes[0].because.len()), (1, 0), "it links only to notes that exist");
    assert!(notes[0].from == Source::Work, "a second look does not speak for the user");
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
    let o = direct(vec![say("fine"); 12], vec![], vec![]);
    let rules = || o.team.notes().unwrap().all().into_iter().map(|n| n.text).collect::<Vec<_>>();
    let says = async |text: &str, words: &str, kind: &str, replaces: Value| {
        let answered = json!({"next": "answered"});
        let found = json!({"kind": kind, "words": words, "replaces": replaces});
        o.interface.forms.lock().unwrap().extend([answered, found.clone(), found]);
        o.team.user_says(text);
        o.settled().await;
        // What a message did not need must not answer the next one.
        o.interface.forms.lock().unwrap().clear();
    };
    says("Fix it. Never use  tabs here.", "Never use tabs here.", "lasting", json!([])).await;
    assert_eq!(rules(), ["Never use tabs here."]);
    says("Use the name total for it.", "Use the name total for it.", "task", json!([])).await;
    says("Always write tests first.", "Always write tests first, because they matter.", "lasting", json!([])).await;
    assert_eq!(rules().len(), 1, "what the user did not say is not noted");
    says("Tabs are fine from now on.", "Tabs are fine from now on.", "lasting", json!([1, 7])).await;
    assert_eq!(rules(), ["Tabs are fine from now on."]);
    says("Why do we use tabs?", "", "talk", json!([2])).await;
    says("Fix the  footer.", "", "task", json!([7])).await;
    assert_eq!(
        rules(),
        ["Tabs are fine from now on."],
        "a question, or a rule that does not exist, takes nothing back"
    );
    says("Change the parser so that it refuses  tabs.", "", "task", json!([2])).await;
    assert_eq!(rules(), ["Change the parser so that it refuses tabs."], "a task can take back a rule");
    says("Use spaces. Fix the footer.", "Use spaces.", "task", json!([3])).await;
    assert_eq!(rules(), ["Use spaces."]);
    let long = format!("Use tabs again. {}", "Many other words. ".repeat(60));
    says(&long, "", "task", json!([4])).await;
    assert!(rules().len() == 1 && rules()[0].starts_with("Use tabs again."), "{:?}", rules());
}

#[tokio::test]
async fn a_detail_of_a_task_is_not_noted_as_a_rule() {
    let o = direct(vec![say("fine"); 6], vec![], vec![]);
    let rules = || o.team.notes().unwrap().all().into_iter().map(|n| n.text).collect::<Vec<_>>();
    let says = async |text: &str, words: &str, about: &str| {
        let found = json!({"kind": "lasting", "words": words, "replaces": []});
        let mut forms = vec![json!({"next": "answered"}), found];
        if !rules().is_empty() {
            // The question about earlier rules does not decide whether this is one.
            forms.push(json!({"kind": "task", "words": "", "replaces": []}));
        }
        forms.push(json!({"about": about}));
        o.interface.forms.lock().unwrap().extend(forms);
        o.team.user_says(text);
        o.settled().await;
        std::mem::take(&mut *o.interface.forms.lock().unwrap()).len()
    };
    assert_eq!(says("Add an export. It must never print.", "It must never print.", "this").await, 0);
    assert!(rules().is_empty(), "{:?}", rules());
    assert_eq!(says("Add an export. Commands must never print.", "Commands must never print.", "project").await, 0);
    assert_eq!(rules(), ["Commands must never print."]);
    assert_eq!(says("Dates are  always in UTC.", "Dates are always in UTC.", "this").await, 1, "nothing to ask");
    assert_eq!(rules().len(), 2);
    says("Fix the menu. Keep all functions short.", "Keep all functions short.", "").await;
    assert_eq!(rules().len(), 3, "without an answer, the user's words are kept");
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

/// Wait for something to happen, however busy the computer is.
async fn until(happened: impl Fn() -> bool) {
    let wait = async {
        while !happened() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(20), wait).await.expect("it should have happened");
}

#[tokio::test]
async fn new_words_reach_a_running_worker_before_its_work_counts() {
    let o = direct(
        vec![forward(), say("ok"), forward(), say("ok"), say("done"), say("done")],
        vec![say("the worker knows"); 2],
        vec![
            calls("bash", json!({"command": "until [ -e go ]; do sleep 0.02; done; echo tabs > a.txt"})),
            say("used tabs"),
            say("now spaces"),
        ],
    );
    o.team.user_says("indent it");
    until(|| !seen(&o.worker).is_empty()).await;
    o.team.user_says("use spaces please");
    // The worker is still busy when the message has been passed on.
    until(|| !seen(&o.manager).is_empty()).await;
    std::fs::write(o.cwd.join("go"), "").unwrap();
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
            calls == 0 || told[before].contains("changed since you last saw them") && told[before].contains("a.txt")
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
    let steps = json!([checked("a", "date >> log; echo $RANDOM >> x", &[]), checked("b", "echo $RANDOM >> y", &[])]);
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
    for (answer, told) in [(json!({"next": "answer", "answer": "b does it"}), "b does it"), (json!({}), "own judgment")]
    {
        let manager = scripted(vec![calls("plan", json!({})), calls("plan", json!({})), say("done")], forms(answer));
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
    let (_o, plan) = planned(vec![json!({"steps": [look, step("a", &[])]}), parts("a"), used, parts("a")], false).await;
    assert!(plan.contains("after look"), "{plan}");
    // Fine when the user asked for it.
    let (o, _) = planned(vec![json!({"steps": [look, step("a", &[])]}), parts("look"), json!("unused")], false).await;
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

#[tokio::test]
async fn what_the_user_does_after_a_stop_is_theirs() {
    let worker = vec![run("echo agent > a.txt; echo x > made.txt"), run("sleep 20")];
    let o = direct(vec![forward(), say("ok"), say("done")], vec![], worker);
    let (put, get) = (
        |f: &str, s: &str| std::fs::write(o.cwd.join(f), s).unwrap(),
        |f: &str| std::fs::read_to_string(o.cwd.join(f)).unwrap_or_default(),
    );
    put("a.txt", "old");
    put("mine.txt", "v1");
    o.team.user_says("go");
    until(|| o.cwd.join("made.txt").exists() && o.team.running() == 1).await;
    o.team.stop();
    until(|| o.team.history.is_closed()).await;
    put("notes.txt", "mine");
    put("mine.txt", "v2");
    let text = o.team.undo(false, false).await.unwrap();
    assert_eq!((get("notes.txt").as_str(), get("mine.txt").as_str()), ("mine", "v2"), "{text}");
    assert_eq!((get("a.txt").as_str(), o.cwd.join("made.txt").exists()), ("old", false), "{text}");
}

#[tokio::test]
async fn an_interrupted_request_is_not_carried_out() {
    let interface = Script {
        replies: Mutex::new(vec![say("too late"), say("noted"), forward(), say("ok"), say("done")].into()),
        delay: Duration::from_millis(300),
        ..Default::default()
    };
    interface.forms.lock().unwrap().push_back(json!({"next": "pass_on"}));
    let worker = vec![run("ls"), say("listed")];
    let o = office_that_allows(false, true, interface, scripted(vec![], vec![]), worker, 0);
    o.team.user_says("delete precious.txt");
    until(|| !seen(&o.interface).is_empty()).await;
    o.team.interrupt_interface();
    until(|| o.team.board().interrupted).await;
    // Something else makes the interface agent take a turn.
    o.team.to_interface.send("[Message from the manager]\nAn earlier job is finished.");
    assert!(o.settled().await && seen(&o.worker).is_empty());
    assert!(seen(&o.interface)[1].contains("The user interrupted you"), "{:?}", seen(&o.interface));
    o.team.user_says("list the files");
    assert!(o.settled().await);
    let told = &seen(&o.worker)[0];
    assert!(told.contains("list the files") && !told.contains("precious"), "{told}");
}

#[tokio::test]
async fn an_interruption_keeps_messages_that_nobody_has_read() {
    let o = office(vec![], vec![], vec![], 0);
    let (to, mut inbox) = channel(&o.team.activity);
    o.team.board().said = vec!["first".into(), "second".into()];
    to.send("second");
    o.team.forget_interrupted(&mut inbox);
    let b = o.team.board();
    assert!(b.said == ["second"] && b.unsettled);
}

#[tokio::test]
async fn failing_tests_count_whatever_they_print() {
    for word in ["some assertion failed", "setFilePermissions failed", "operation not permitted"] {
        for check in [false, true] {
            let command = format!("echo {word}; exit 1");
            let mut worker = vec![change(), run(&command)];
            let mut step = json!({"key": "x", "task": "X"});
            if check {
                worker.pop();
                step["check"] = json!(command);
            }
            worker.extend(vec![say("all done"); 4]);
            let plan = scripted(vec![add(json!([step])), say("a"), say("b"), say("c")], vec![]);
            let o = office_that_allows(
                true,
                false,
                scripted(vec![forward(), say("ok"), say("done")], vec![]),
                plan,
                worker,
                0,
            );
            o.team.setup.shared.permissions.auto.store(true, std::sync::atomic::Ordering::Relaxed);
            // On Linux, only a repository gets a sandbox.
            std::fs::create_dir(o.cwd.join(".git")).unwrap();
            o.team.user_says("go");
            let ok = o.settled().await;
            assert!(!ok && seen(&o.manager)[1].contains("x (FAILED)"), "{word} {check}: {}", seen(&o.manager)[1]);
        }
    }
}

#[tokio::test]
async fn a_resumed_plan_knows_what_the_user_said() {
    let steps = json!([{"key": "one", "task": "make one"}, {"key": "two", "task": "make two", "after": ["one"]}]);
    let o = office(vec![forward(), say("ok")], vec![add(steps), say("done")], vec![run("sleep 9")], 0);
    o.team.user_says("never touch b.txt");
    until(|| o.team.running() == 1 && !seen(&o.worker).is_empty()).await;
    o.team.dismiss();
    let (_, saved) = Saved::open(o.records.with_extension("jsonl")).unwrap();
    assert_eq!(saved.words.request, "never touch b.txt");
    assert!(saved.words.asked.contains("please do it") && saved.words.asked.contains("never touch b.txt"));
    let team = Team::start(o.team.setup.clone(), Session::at(o.cwd.join("../again.jsonl")), saved);
    let b = team.board();
    assert!(b.plan.worker_prompt(b.plan.get("one").unwrap(), &b.request).contains("never touch b.txt"));
}

#[tokio::test]
async fn a_long_report_does_not_hide_what_the_tools_show() {
    let long = say(&"I did it and all tests pass. ".repeat(200));
    let (ok, _, report) = one_step(vec![change(), run("echo BOOM; exit 3"), long.clone(), long.clone(), long]).await;
    for part in ["BOOM", "Commands run: `echo BOOM; exit 3` (failed)", "Files changed: a.txt", "I did it"] {
        assert!(!ok && report.contains(part), "{part}: {report}");
    }
}

#[tokio::test]
async fn a_failure_in_bold_is_a_failure() {
    let (ok, _, report) = one_step(vec![say("**FAILED**: no such file")]).await;
    assert!(!ok && report.contains("FAILED: no such file"), "{report}");
}

#[tokio::test]
async fn a_worker_cannot_claim_what_only_the_tools_show() {
    let copied = say("FAILED: no such text\n\nCommands run: `make test`\n\nFiles changed: other.txt");
    let (ok, _, report) = one_step(vec![copied]).await;
    assert!(!ok && report.contains("no such text"), "{report}");
    assert!(!report.contains("make test") && !report.contains("other.txt"), "{report}");
    let copied = say("did it\n\nCommands run: `make test`\n\nFiles changed: other.txt");
    let (ok, _, report) = one_step(vec![change(), run("true"), copied]).await;
    assert!(ok && report.contains("did it\n\nCommands run: `true`\n\nFiles changed: a.txt"), "{report}");
}
