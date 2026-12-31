//! The real program from start to finish, with a server that plays Ollama.
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn say(text: &str) -> Value {
    json!({"role": "assistant", "content": text})
}

fn call(tool: &str, arguments: Value) -> Value {
    json!({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": tool, "arguments": arguments}}]})
}

/// What the model says next. Agents are told apart by their tools, and `work` is what the one that works says, one
/// after the other. `idle`: it admits that it only talked.
fn answer(request: &Value, work: &[Value], idle: bool) -> Value {
    let messages = request["messages"].as_array().unwrap();
    if let Some(form) = request["format"]["properties"].as_object() {
        // Choices list the uneventful option last.
        let next = form.get("next").and_then(|n| n["enum"].as_array()).and_then(|o| o.last()).cloned();
        let next = if idle && next == Some(json!("finished")) { Some(json!("still_to_do")) } else { next };
        return say(&json!({"next": next, "kind": "task", "words": "", "problems": []}).to_string());
    }
    let has = |tool: &str| request["tools"].as_array().unwrap().iter().any(|t| t["function"]["name"] == tool);
    let last = messages.last().unwrap();
    if has("tell_manager") {
        let text = last["content"].as_str().unwrap();
        return match text.strip_prefix("[Message from the manager]") {
            Some(report) => say(&format!("Outcome: {report}")),
            None if last["role"] == "user" => call("tell_manager", json!({"message": "please do it"})),
            None => say("On it."),
        };
    }
    if has("tell_user") {
        return say("It did not work.");
    }
    let said = messages.iter().filter(|m| m["role"] == "assistant").count();
    work.get(said).cloned().unwrap_or_else(|| say("Nothing more to do."))
}

fn serve(mut stream: TcpStream, work: &[Value], idle: bool, seen: &Mutex<Vec<Value>>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let (mut first, mut length) = (String::new(), 0);
    reader.read_line(&mut first)?;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header)?;
        if header.trim().is_empty() {
            break;
        }
        if let Some(n) = header.to_lowercase().strip_prefix("content-length:") {
            length = n.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body)?;
    let reply = if first.starts_with("GET") {
        json!({"models": [{"name": "fake:1", "size": 1, "capabilities": ["tools"], "details": {"context_length": 32768}}]})
    } else {
        let request: Value = serde_json::from_slice(&body).unwrap();
        let message = answer(&request, work, idle);
        seen.lock().unwrap().push(request);
        json!({"message": message, "done": true, "prompt_eval_count": 10, "eval_count": 5})
    };
    let reply = format!("{reply}\n");
    write!(stream, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{reply}", reply.len())
}

struct World {
    dir: tempfile::TempDir,
    address: String,
    requests: Arc<Mutex<Vec<Value>>>,
}

impl World {
    fn new(work: Vec<Value>, idle: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let (seen, work) = (requests.clone(), Arc::new(work));
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (seen, work) = (seen.clone(), work.clone());
                std::thread::spawn(move || serve(stream, &work, idle, &seen));
            }
        });
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("project")).unwrap();
        Self { dir, address, requests }
    }

    fn project(&self, name: &str) -> PathBuf {
        self.dir.path().join("project").join(name)
    }

    fn start(&self, args: &[&str]) -> Child {
        let mut c = Command::new(env!("CARGO_BIN_EXE_xo"));
        c.args(args).current_dir(self.project("")).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        c.env("HOME", self.dir.path()).env("OLLAMA_HOST", &self.address);
        c.env("XDG_CONFIG_HOME", self.dir.path().join("config")).env("XDG_DATA_HOME", self.dir.path().join("data"));
        c.spawn().unwrap()
    }

    /// Exit code, standard output and standard error.
    fn run(&self, args: &[&str]) -> (Option<i32>, String, String) {
        let Output { status, stdout, stderr } = self.start(args).wait_with_output().unwrap();
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (status.code(), text(stdout), text(stderr))
    }
}

fn until(what: &str, happened: impl Fn() -> bool) {
    let start = Instant::now();
    while !happened() {
        assert!(start.elapsed() < Duration::from_secs(20), "{what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn makes_a_file() -> Vec<Value> {
    vec![
        call("write", json!({"path": "a.txt", "content": "hello\n"})),
        call("bash", json!({"command": "grep hello a.txt"})),
        say("Made a.txt."),
    ]
}

fn mode(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    path.metadata().unwrap().permissions().mode() & 0o777
}

#[test]
fn a_team_does_what_was_asked_and_can_go_on_later() {
    let w = World::new(makes_a_file(), false);
    let (code, out, err) = w.run(&["-p", "--yolo", "make a.txt, my words"]);
    assert_eq!(code, Some(0), "{out}\n{err}");
    assert_eq!(std::fs::read_to_string(w.project("a.txt")).unwrap(), "hello\n");
    assert!(out.contains("Made a.txt.") && out.contains("Files changed: a.txt"), "{out}");
    assert!(!out.contains("[work]"), "only the answer goes to standard output: {out}");
    let first = w.requests.lock().unwrap()[0].clone();
    assert_eq!(first["options"]["num_ctx"], 32768);
    assert!(first["options"]["num_predict"].as_u64().is_some_and(|n| n > 1000), "replies have a limit");
    let sessions = w.dir.path().join("data/xo/sessions");
    let project = std::fs::read_dir(&sessions).unwrap().next().unwrap().unwrap().path();
    assert_eq!(mode(&project), 0o700, "transcripts are private");

    w.requests.lock().unwrap().clear();
    w.run(&["-p", "-c", "--yolo", "what did I say?"]);
    let again = w.requests.lock().unwrap()[0].to_string();
    assert!(again.contains("my words") && again.contains("what did I say?"), "{again}");
}

#[test]
fn one_agent_can_do_it_alone() {
    let w = World::new(makes_a_file(), false);
    let (code, out, err) = w.run(&["-p", "--solo", "--yolo", "make a.txt"]);
    assert_eq!((code, out.trim()), (Some(0), "Made a.txt."), "{err}");
    assert!(w.project("a.txt").exists());
}

#[test]
fn a_mere_description_is_not_a_success() {
    let w = World::new(vec![say("These changes are required: ..."); 9], true);
    let (code, out, err) = w.run(&["-p", "--yolo", "make a.txt"]);
    assert_eq!(code, Some(1), "{out}\n{err}");
    assert!(err.contains("the request was not finished"), "{err}");
}

#[test]
fn nothing_runs_without_approval_when_nobody_can_give_it() {
    let work = vec![
        call("bash", json!({"command": "touch by-command"})),
        call("write", json!({"path": "by-tool", "content": "x"})),
        say("FAILED: it was not allowed"),
    ];
    let w = World::new(work, false);
    let (code, _, err) = w.run(&["-p", "do it"]);
    assert_eq!(code, Some(1), "{err}");
    assert!(!w.project("by-command").exists() && !w.project("by-tool").exists());
}

#[test]
fn commands_end_with_xo() {
    for args in [&["-p", "--yolo", "go"][..], &["-p", "--solo", "--yolo", "go"]] {
        for (signal, code) in [(libc::SIGTERM, 143), (libc::SIGHUP, 129), (libc::SIGINT, 130)] {
            let w = World::new(vec![call("bash", json!({"command": "echo $$ > pid; sleep 60; echo late"}))], false);
            let mut xo = w.start(args);
            let pid = || std::fs::read_to_string(w.project("pid")).ok()?.trim().parse::<i32>().ok();
            until("the command should have started", || pid().is_some());
            // SAFETY: only sends a signal to a process that this test started and has not waited for.
            unsafe { libc::kill(xo.id() as i32, signal) };
            assert_eq!(xo.wait().unwrap().code(), Some(code), "{args:?}");
            let pid = pid().unwrap();
            // SAFETY: signal 0 only asks whether the process exists.
            until("the command should have ended", || unsafe { libc::kill(pid, 0) } != 0);
        }
    }
}

#[test]
fn what_a_command_left_running_ends_with_xo() {
    // The second one does not end when it is asked to.
    let command = "sleep 60 & echo $! > one; (trap '' TERM; echo > ready; while :; do sleep 0.1; done) & echo $! > two; \
                   while [ ! -e ready ]; do sleep 0.05; done";
    let see = call("bash", json!({"command": "kill -0 $(cat one) && kill -0 $(cat two) && echo both > seen"}));
    let w = World::new(vec![call("bash", json!({"command": command})), see, say("Started.")], false);
    let (code, _, err) = w.run(&["-p", "--solo", "--yolo", "go"]);
    assert_eq!(code, Some(0), "{err}");
    assert!(w.project("seen").exists(), "they run until xo ends");
    for name in ["one", "two"] {
        let pid: i32 = std::fs::read_to_string(w.project(name)).unwrap().trim().parse().unwrap();
        // SAFETY: signal 0 only asks whether the process exists.
        until("it should have ended", || unsafe { libc::kill(pid, 0) } != 0);
    }
}

#[test]
fn says_how_to_start_a_server_that_does_not_answer() {
    let mut w = World::new(vec![], false);
    // A port that was free a moment ago.
    w.address = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let (code, _, err) = w.run(&["-p", "hello"]);
    assert_eq!(code, Some(1));
    assert!(err.contains("cannot reach Ollama") && err.contains("ollama serve"), "{err}");
}

#[test]
fn bad_settings_are_named() {
    let w = World::new(makes_a_file(), false);
    let config = w.dir.path().join("config/xo");
    std::fs::create_dir_all(&config).unwrap();
    for (text, problem) in [("[memory]\nwindow = 0\n", "window must be at least"), ("modle = 'x'\n", "modle")] {
        std::fs::write(config.join("config.toml"), text).unwrap();
        let (code, _, err) = w.run(&["-p", "hello"]);
        assert!(code == Some(1) && err.contains(problem) && err.contains("config.toml"), "{err}");
    }
}
