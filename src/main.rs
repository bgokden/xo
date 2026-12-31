mod agent;
mod config;
mod embed;
mod history;
mod input;
mod mail;
mod memory;
mod models;
mod notes;
mod plan;
mod prompt;
mod provider;
mod recall;
mod repl;
mod session;
mod snapshot;
mod solo;
mod target;
mod team;
mod text;
mod theme;
mod tools;
mod types;
mod ui;
mod window;

use agent::{Permissions, Shared, send_key};
use anyhow::{Context, Result, bail};
use clap::Parser;
use models::{Models, Role};
use session::Session;
use std::io::{IsTerminal, Read};
use std::sync::{Arc, RwLock};
use team::{Saved, Setup, Team};
use ui::Screen;

/// A local-first coding agent. Runs on Ollama by default.
#[derive(Parser)]
#[command(version)]
struct Cli {
    /// Initial prompt
    prompt: Vec<String>,
    /// Answer the prompt, print the result and exit
    #[arg(short, long)]
    print: bool,
    /// With --print: use one agent instead of a team
    #[arg(long, requires = "print")]
    solo: bool,
    /// Model name (default: config, or the largest installed model that fits)
    #[arg(short, long)]
    model: Option<String>,
    /// Backend name: ollama, or one defined in the config
    #[arg(short, long)]
    backend: Option<String>,
    /// Continue the last session in this directory
    #[arg(short = 'c', long = "continue")]
    resume: bool,
    /// Context window in tokens
    #[arg(long)]
    ctx: Option<usize>,
    /// Turn off thinking for models that support it
    #[arg(long)]
    no_think: bool,
    /// Run every tool call without asking, and allow hosted models from the config
    #[arg(long)]
    yolo: bool,
    /// Do not ask about changes in the project, or commands that work in a sandbox
    #[arg(long)]
    auto: bool,
    /// List available models and exit
    #[arg(long)]
    list_models: bool,
}

#[tokio::main]
async fn main() {
    let ended = start().await;
    tools::end_all().await;
    match ended {
        // Exit without waiting for blocked threads, such as the one reading input.
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("error: {e:#}");
            std::process::exit(1);
        }
    }
}

/// Whether to read stdin. Editors and other agents often start programs with a
/// socket on stdin that never closes, so with a prompt in hand only a pipe or a
/// file counts as input.
fn stdin_has_input(required: bool) -> bool {
    use std::os::{fd::AsFd, unix::fs::FileTypeExt};
    if std::io::stdin().is_terminal() {
        return false;
    }
    let fd = std::io::stdin().as_fd().try_clone_to_owned();
    let kind = fd.and_then(|fd| std::fs::File::from(fd).metadata()).map(|m| m.file_type());
    required || kind.is_ok_and(|t| t.is_fifo() || t.is_file())
}

/// The prompt from the arguments, followed by anything piped in.
fn read_prompt(args: &[String]) -> Result<String> {
    let mut prompt = args.join(" ");
    if stdin_has_input(prompt.is_empty()) {
        let mut piped = String::new();
        std::io::stdin().read_to_string(&mut piped).context("reading stdin")?;
        prompt = format!("{prompt}\n\n{piped}");
    }
    Ok(prompt.trim().to_string())
}

/// A main model to start with. Agents choose their own later, and may ask.
async fn first_available(models: &mut Models, permissions: &Permissions) -> Result<target::Target> {
    let mut errors = Vec::new();
    for c in models.candidates(Role::Main).to_vec() {
        if models.is_hosted(&c) && !permissions.allows(&send_key(&c)) {
            errors.push(format!("{c}: hosted, needs approval"));
            continue;
        }
        match models.resolve(&c).await {
            Ok(t) => return Ok(t),
            Err(e) => errors.push(format!("{c}: {e:#}")),
        }
    }
    bail!("no model is available\n  {}", errors.join("\n  "))
}

/// Wait until xo is told to end, by another program or because the terminal was closed. Commands have process groups of
/// their own, so they would go on without it. Returns the exit code.
async fn killed() -> i32 {
    use tokio::signal::unix::{SignalKind, signal};
    let wait = |kind: SignalKind| async move {
        match signal(kind) {
            Ok(mut s) => drop(s.recv().await),
            Err(_) => std::future::pending().await,
        }
        128 + kind.as_raw_value()
    };
    tokio::select! {
        code = wait(SignalKind::terminate()) => code,
        code = wait(SignalKind::hangup()) => code,
    }
}

/// The same, or Ctrl-C.
async fn stopped() -> i32 {
    tokio::select! {
        code = killed() => code,
        _ = tokio::signal::ctrl_c() => 130,
    }
}

/// Returns the exit code.
async fn start() -> Result<i32> {
    let cli = Cli::parse();
    let mut cfg = config::load()?;
    if cli.model.is_some() || cli.backend.is_some() {
        // An explicit choice on the command line replaces the configured roles.
        cfg.models = Default::default();
    }
    if let Some(b) = cli.backend.filter(|b| *b != cfg.backend) {
        // A configured model name belongs to the configured backend.
        cfg.model = None;
        cfg.backend = b;
    }
    cfg.model = cli.model.or(cfg.model);
    if let Some(n) = cli.ctx {
        (cfg.num_ctx, cfg.hosted_ctx) = (n, n);
    }
    if cfg.num_ctx.min(cfg.hosted_ctx) < target::MIN_CTX {
        bail!("the context window must be at least {} tokens", target::MIN_CTX);
    }
    cfg.think &= !cli.no_think;

    if cli.list_models {
        let models = provider::build(&cfg, &cfg.backend)?.models().await?;
        repl::print_models(&models, cfg.model.as_deref().unwrap_or(""));
        return Ok(0);
    }

    let interactive = !cli.print && std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    let prompt = read_prompt(&cli.prompt)?;
    if !interactive && prompt.is_empty() {
        bail!("no prompt given");
    }

    let mut models = Models::new(cfg.clone())?;
    let permissions = Permissions::new(cli.yolo, cfg.auto_approve.iter().cloned());
    permissions.auto.store(cli.auto, std::sync::atomic::Ordering::Relaxed);
    for c in models.first_choices() {
        permissions.allow(send_key(&c));
    }
    let target = first_available(&mut models, &permissions).await?;

    let cwd = std::env::current_dir()?.canonicalize()?;
    // A quarter of the context at most.
    let (context, loaded) = prompt::build(&cwd, target.num_ctx * 7 / 2 / 4);
    let data = config::data_dir();
    let (session, saved) = match Session::latest(&data, &cwd).filter(|_| cli.resume) {
        Some(p) => Saved::open(p)?,
        None => (Session::create(&data, &cwd), Saved::default()),
    };
    let setup = Setup {
        shared: Arc::new(Shared {
            models: tokio::sync::Mutex::new(models),
            permissions,
            limits: RwLock::new(cfg.memory.clone()),
        }),
        target,
        ctx: tools::Ctx {
            cwd,
            max_output: 0,
            spill: data.join("spill"),
            repos: data.join("repos"),
            claim: None,
            seen: Default::default(),
            links: Default::default(),
            checks: Arc::new(tools::Checks::new(&cfg.check)),
            about: None,
        },
        context,
        tools: tools::enabled(&cfg.disabled_tools)?,
        screen: Arc::new(if interactive { Screen::window() } else { Screen::plain() }),
        attended: interactive,
        plan_first: false,
        cfg,
    };
    if interactive {
        return repl::run(setup, session, saved, loaded, prompt).await.map(|()| 0);
    }
    if cli.solo {
        // Leaving on Ctrl-C cancels the agent, which ends its child processes.
        return tokio::select! {
            finished = solo::run(setup, session, saved.interface, &prompt) => Ok(i32::from(!finished)),
            code = stopped() => Ok(code),
        };
    }
    one_shot(setup, session, saved, &prompt).await
}

/// Handle one prompt and wait for all work to finish. Returns the exit code.
async fn one_shot(setup: Setup, session: Session, saved: Saved, prompt: &str) -> Result<i32> {
    let screen = setup.screen.clone();
    let team = Team::start(setup, session, saved);
    team.go().await;
    team.user_says(prompt);
    tokio::select! {
        finished = team.settled() => {
            if !finished {
                screen.error("the request was not finished");
            }
            if let Some(steps) = team.unverified() {
                screen.notice(&format!("not checked: {steps}"));
            }
            Ok(i32::from(!finished))
        }
        code = stopped() => {
            team.dismiss();
            // Let the cancelled tasks end their child processes.
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            Ok(code)
        }
    }
}
