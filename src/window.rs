//! The full-screen interface: the chat, and beside it the plan, one of its
//! steps, or a file. It draws `ui::View` and turns keys into lines of input;
//! what the lines mean is up to `repl`.
use crate::input::Input;
use crate::plan::Status;
use crate::text::{Run, cut, highlight, markdown, run, wrap};
use crate::theme::{BOLD, theme};
use crate::tools;
use crate::ui::{Entry, Kind, Opened, Screen, StepView, View};
use anyhow::Result;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEventKind};
use ratatui::crossterm::{execute, terminal};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::{Frame, Terminal};
use similar::{ChangeTag, TextDiff};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use unicode_width::UnicodeWidthStr;

pub enum Command {
    Line(String),
    Interrupt,
    End,
}

/// From this width on, there is room for two columns.
const WIDE: u16 = 100;
/// How long changed lines of an open file stay marked.
const FRESH: Duration = Duration::from_secs(10);
/// Time for more changes to arrive before drawing again.
const FRAME: Duration = Duration::from_millis(30);

/// Puts the terminal back in order, also when drawing panics.
struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        let mut out = std::io::stdout();
        let _ = execute!(out, event::DisableMouseCapture, event::DisableBracketedPaste);
        let _ = execute!(out, terminal::LeaveAlternateScreen, ratatui::crossterm::cursor::Show);
        let _ = terminal::disable_raw_mode();
    }
}

/// Show the window until the user leaves or nobody listens to `commands`.
pub async fn run_window(
    screen: Arc<Screen>,
    cwd: PathBuf,
    history: PathBuf,
    commands: mpsc::UnboundedSender<Command>,
) -> Result<()> {
    let _restore = Restore;
    terminal::enable_raw_mode()?;
    let mut out = std::io::stdout();
    execute!(out, terminal::EnterAlternateScreen, event::EnableBracketedPaste, event::EnableMouseCapture)?;
    let mut term = Terminal::new(CrosstermBackend::new(out))?;
    let mut events = read_events();
    let mut w = Window::new(cwd, Input::open(history));
    loop {
        w.refresh(&screen);
        term.draw(|f| w.draw(f, &screen))?;
        tokio::select! {
            e = events.recv() => {
                let mut next = e;
                while let Some(e) = next {
                    if let Some(command) = w.on(e, &screen) {
                        let end = matches!(command, Command::End);
                        if commands.send(command).is_err() || end {
                            return Ok(());
                        }
                    }
                    next = events.try_recv().ok();
                }
                if events.is_closed() {
                    let _ = commands.send(Command::End);
                    return Ok(());
                }
            }
            _ = screen.changed.notified() => tokio::time::sleep(FRAME).await,
            // Running times, and files that change.
            _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            _ = commands.closed() => return Ok(()),
        }
    }
}

/// Read events on a thread of its own, because reading blocks.
fn read_events() -> mpsc::UnboundedReceiver<Event> {
    let (tx, rx) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        while !tx.is_closed() {
            match event::poll(Duration::from_millis(100)) {
                Ok(false) => {}
                Ok(true) => match event::read() {
                    Ok(e) => drop(tx.send(e)),
                    Err(_) => return,
                },
                Err(_) => return,
            }
        }
    });
    rx
}

enum Pane {
    Plan,
    Step(String),
    File(Opened),
}

/// Lines that are longer than their area. `top` is the first visible line, or
/// None to stay at the end.
#[derive(Default)]
struct Scroll {
    top: Option<usize>,
    /// The largest useful `top`, and the height, when last drawn.
    limit: usize,
    page: usize,
}

impl Scroll {
    fn by(&mut self, lines: isize) {
        let top = self.top.unwrap_or(self.limit).saturating_add_signed(lines);
        self.top = (top < self.limit).then_some(top);
    }

    /// For text that is read from the beginning.
    fn from_start() -> Self {
        Self { top: Some(0), ..Default::default() }
    }

    fn view(&mut self, lines: &[Line<'static>], height: usize) -> Vec<Line<'static>> {
        self.limit = lines.len().saturating_sub(height);
        self.page = height;
        let top = self.top.unwrap_or(self.limit).min(self.limit);
        lines.iter().skip(top).take(height).cloned().collect()
    }
}

/// Lines of an entry, and the width and text length they were made for.
type Cached = (usize, usize, Vec<Line<'static>>);

struct Window {
    cwd: PathBuf,
    input: Input,
    pane: Pane,
    /// Whether the second column is shown; None decides by the width.
    side: Option<bool>,
    chat: Scroll,
    beside: Scroll,
    request: Scroll,
    /// The request that `request` belongs to.
    asked: String,
    cache: Vec<Cached>,
    file_cache: Option<(usize, Vec<Line<'static>>)>,
    /// The file as it was shown before it changed.
    previous: Option<(usize, Vec<Line<'static>>)>,
    /// Lines that changed, and when.
    fresh: Option<(Instant, HashSet<usize>)>,
    /// Project files, while the user is choosing one.
    files: Vec<String>,
    width: u16,
    /// Where the second column starts, for the mouse.
    split: u16,
}

/// The files that match what follows "/open ", best first.
pub fn matching<'a>(files: &'a [String], query: &str) -> Vec<&'a String> {
    let query = query.trim().trim_start_matches("./").to_lowercase();
    let mut hits: Vec<_> = files.iter().filter(|f| f.to_lowercase().contains(&query)).collect();
    hits.sort_by_key(|f| {
        let (path, name) = (f.to_lowercase(), f.rsplit('/').next().unwrap_or(f).to_lowercase());
        (path != query, name != query, !name.starts_with(&query), !name.contains(&query), f.len())
    });
    hits
}

const MAX_FILES: usize = 20_000;

impl Window {
    fn new(cwd: PathBuf, input: Input) -> Self {
        Self {
            cwd,
            input,
            pane: Pane::Plan,
            side: None,
            chat: Scroll::default(),
            beside: Scroll::default(),
            request: Scroll::from_start(),
            asked: String::new(),
            cache: vec![],
            file_cache: None,
            previous: None,
            fresh: None,
            files: vec![],
            width: 0,
            split: u16::MAX,
        }
    }

    fn show(&mut self, pane: Pane) {
        self.beside = if matches!(pane, Pane::File(_)) { Scroll::from_start() } else { Scroll::default() };
        (self.file_cache, self.previous, self.fresh) = (None, None, None);
        // The plan returns to where it would be by default.
        self.side = (!matches!(pane, Pane::Plan)).then_some(true);
        self.pane = pane;
    }

    /// Take a file the user asked for, and notice when the open one changed.
    fn refresh(&mut self, screen: &Screen) {
        if let Some(file) = screen.view().and_then(|mut v| v.open.take()) {
            self.show(Pane::File(file));
        }
        if let Pane::File(f) = &mut self.pane {
            let modified = std::fs::metadata(&f.path).and_then(|m| m.modified()).ok();
            if modified.is_some()
                && modified != f.modified
                && let Ok(new) = Opened::load(f.path.clone(), f.name.clone())
            {
                *f = new;
                self.previous = self.file_cache.take();
            }
        }
        let choosing = self.input.text().starts_with("/open ");
        if choosing && self.files.is_empty() {
            self.files = tools::project_files(&self.cwd, MAX_FILES);
        } else if !choosing {
            self.files.clear();
        }
    }

    // Input.

    fn on(&mut self, e: Event, screen: &Screen) -> Option<Command> {
        match e {
            Event::Key(k) if k.kind != KeyEventKind::Release => self.key(k, screen),
            Event::Paste(text) => {
                self.input.insert(&text);
                None
            }
            Event::Mouse(m) => {
                let lines = match m.kind {
                    MouseEventKind::ScrollUp => -3,
                    MouseEventKind::ScrollDown => 3,
                    _ => return None,
                };
                if m.column >= self.split { &mut self.beside } else { &mut self.chat }.by(lines);
                None
            }
            _ => None,
        }
    }

    fn key(&mut self, k: KeyEvent, screen: &Screen) -> Option<Command> {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        let i = &mut self.input;
        match k.code {
            KeyCode::Char('c') if ctrl => return Some(Command::Interrupt),
            KeyCode::Char('d') if ctrl && i.is_empty() => return Some(Command::End),
            KeyCode::Char('d') if ctrl => i.delete(),
            KeyCode::Char('j') if ctrl => i.insert("\n"),
            KeyCode::Char('a') if ctrl => i.home(),
            KeyCode::Char('e') if ctrl => i.end(),
            KeyCode::Char('w') if ctrl => i.delete_word(),
            KeyCode::Char('u') if ctrl => i.delete_to_start(),
            KeyCode::Char('k') if ctrl => i.delete_to_end(),
            KeyCode::Char('p') if ctrl => self.side = Some(!self.side.unwrap_or(self.width >= WIDE)),
            KeyCode::Char('y') if ctrl => copy_reply(screen),
            KeyCode::Char('o') if ctrl => self.watch(screen),
            KeyCode::Char('b') if alt => i.word_left(),
            KeyCode::Char('f') if alt => i.word_right(),
            // One key is enough for an answer, unless a message is being written.
            // Digits, because messages often begin with the letters y, n or a.
            KeyCode::Char(c @ '1'..='3') if !ctrl && !alt && i.is_empty() && screen.asking().is_some() => {
                screen.answer(ANSWERS[c as usize - '1' as usize]);
            }
            KeyCode::Char(c) if !ctrl && !alt => i.insert(&c.to_string()),
            KeyCode::Enter if alt || k.modifiers.contains(KeyModifiers::SHIFT) => i.insert("\n"),
            KeyCode::Enter => return self.enter(),
            KeyCode::Backspace if alt => i.delete_word(),
            KeyCode::Backspace => i.backspace(),
            KeyCode::Delete => i.delete(),
            KeyCode::Left if alt || ctrl => i.word_left(),
            KeyCode::Right if alt || ctrl => i.word_right(),
            KeyCode::Left => i.left(),
            KeyCode::Right => i.right(),
            KeyCode::Up => i.up(),
            KeyCode::Down => i.down(),
            KeyCode::Home => i.home(),
            KeyCode::End => i.end(),
            KeyCode::PageUp => self.page(-1),
            KeyCode::PageDown => self.page(1),
            KeyCode::Esc => self.show(Pane::Plan),
            KeyCode::Tab => self.tab(1, screen),
            KeyCode::BackTab => self.tab(-1, screen),
            _ => {}
        }
        None
    }

    fn enter(&mut self) -> Option<Command> {
        let text = self.input.submit();
        self.chat.top = None;
        if text.trim().is_empty() {
            return None;
        }
        Some(if matches!(text.trim(), "/quit" | "/exit" | "/q") { Command::End } else { Command::Line(text) })
    }

    /// Open the file that an agent changed last.
    fn watch(&mut self, screen: &Screen) {
        let Some(name) = screen.view().and_then(|v| v.changed.clone()) else {
            return screen.info("no file has been changed yet");
        };
        match Opened::load(self.cwd.join(&name), name) {
            Ok(file) => self.show(Pane::File(file)),
            Err(e) => screen.error(&format!("{e:#}")),
        }
    }

    /// Mark what changed in the open file and bring it into view.
    fn mark_changes(&mut self, height: usize) {
        let (Some((old_width, old)), Some((width, new))) = (self.previous.take(), &self.file_cache) else { return };
        if old_width != *width {
            return;
        }
        let words = |lines: &[Line]| lines.iter().map(|l| l.to_string()).collect::<Vec<_>>();
        let (old, new) = (words(&old), words(new));
        let (old, new): (Vec<&str>, Vec<&str>) =
            (old.iter().map(|s| s.as_str()).collect(), new.iter().map(|s| s.as_str()).collect());
        let diff = TextDiff::from_slices(&old, &new);
        let added = diff.iter_all_changes().filter(|c| c.tag() == ChangeTag::Insert).filter_map(|c| c.new_index());
        let lines: HashSet<usize> = added.filter(|i| !new[*i].trim().is_empty()).collect();
        let Some(first) = lines.iter().min().copied() else { return };
        let top = self.beside.top.unwrap_or(self.beside.limit);
        if first < top || first >= top + height {
            self.beside.top = Some(first.saturating_sub(height / 4));
        }
        self.fresh = Some((Instant::now(), lines));
    }

    /// Scroll what is being read: a long request, then a step or a file, then the chat.
    fn page(&mut self, direction: isize) {
        let target = if !self.asked.is_empty() && self.request.limit > 0 {
            &mut self.request
        } else if !matches!(self.pane, Pane::Plan) {
            &mut self.beside
        } else {
            &mut self.chat
        };
        let lines = target.page.saturating_sub(2).max(1) as isize;
        target.by(direction * lines);
    }

    /// Complete a file name, or go through the steps.
    fn tab(&mut self, direction: isize, screen: &Screen) {
        if let Some(query) = self.input.text().strip_prefix("/open ") {
            if let Some(best) = matching(&self.files, query).first() {
                self.input.set(&format!("/open {best}"));
            }
            return;
        }
        let Some(view) = screen.view() else { return };
        let keys: Vec<String> = view.steps.iter().map(|s| s.key.clone()).collect();
        if keys.is_empty() {
            return;
        }
        let now = match &self.pane {
            Pane::Step(key) => keys.iter().position(|k| k == key),
            _ => None,
        };
        let next = match now {
            Some(i) => (i as isize + direction).rem_euclid(keys.len() as isize) as usize,
            // Start with what is going on.
            None => view.steps.iter().position(|s| s.status == Status::Active).unwrap_or(0),
        };
        drop(view);
        self.show(Pane::Step(keys[next].clone()));
    }

    // Drawing.

    fn draw(&mut self, f: &mut Frame, screen: &Screen) {
        let Some(view) = screen.view() else { return };
        let area = f.area();
        self.width = area.width;
        if let Pane::Step(key) = &self.pane
            && !view.steps.iter().any(|s| s.key == *key)
        {
            self.show(Pane::Plan);
        }
        let wide = area.width >= WIDE;
        let busy = !view.steps.is_empty() || view.doing.contains_key("manager");
        let side = self.side.unwrap_or(wide) && (busy || matches!(self.pane, Pane::File(_)));
        let mut left = area;
        self.split = u16::MAX;
        if side && wide {
            let share = match self.pane {
                Pane::Plan => (area.width * 3 / 8).min(60),
                Pane::Step(_) => (area.width / 2).min(100),
                Pane::File(_) => (area.width * 11 / 20).min(110),
            };
            left.width -= share;
            self.split = left.width;
            for y in area.y..area.bottom() {
                f.buffer_mut()[(left.width, y)].set_symbol("│").set_style(theme().line);
            }
            let right = Rect { x: left.width + 2, width: share - 3, ..area };
            self.draw_side(f, right, &view, screen);
        }
        let inner = Rect { x: left.x + 1, width: left.width.saturating_sub(2), ..left };
        self.draw_chat(f, inner, &view, screen, side && !wide);
    }

    /// The first column. In a narrow window, `covered` puts the second one in
    /// the place of the conversation.
    fn draw_chat(&mut self, f: &mut Frame, area: Rect, view: &View, screen: &Screen, covered: bool) {
        let width = area.width as usize;
        let rule = || Line::styled("─".repeat(width), theme().line);
        let asking = screen.asking();
        let mut bottom: Vec<Line> = Vec::new();
        self.asked = asking
            .as_ref()
            .map(|(who, what, _)| format!("{who} {what}"))
            .filter(|a| {
                if *a != self.asked {
                    self.request = Scroll::from_start();
                }
                true
            })
            .unwrap_or_default();
        if let Some((who, what, key)) = &asking {
            bottom.extend(self.request(who, what, key, width, area.height as usize * 2 / 3));
        }
        bottom.extend(self.suggestions(width));
        let folded = !covered && self.split == u16::MAX && !view.steps.is_empty();
        if folded {
            bottom.push(rule());
            bottom.push(folded_plan(view, &screen.waiting(), width));
        }
        bottom.push(rule());
        let (typed, (row, column)) = self.input.layout(width.saturating_sub(3));
        // Keep the cursor in sight in a long text.
        let room = (area.height as usize / 3).max(1);
        let from = (row + 1).saturating_sub(room);
        let cursor = (bottom.len() + row - from, column + 2);
        for (i, l) in typed.iter().enumerate().skip(from).take(room) {
            bottom.push(Line::from(vec![
                Span::styled(if i == 0 { "› " } else { "  " }, theme().accent),
                Span::raw(l.clone()),
            ]));
        }
        bottom.push(rule());
        let status = [view.model.as_str(), &view.usage].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>();
        let hint = if self.chat.top.is_some() { "more below" } else { "/help" };
        bottom.push(ends(vec![run(status.join(" · "), theme().dim)], run(hint, theme().dim), width));

        let below = bottom.len().min(area.height as usize) as u16;
        let above = Rect { height: area.height - below, ..area };
        if covered {
            self.draw_side(f, above, view, screen);
        } else {
            let mut lines = self.conversation(view, width);
            if let Some(doing) = view.doing.get("xo") {
                lines.extend([Line::default(), Line::styled(format!("{doing}…"), theme().dim)]);
            }
            lines.push(Line::default());
            let shown = self.chat.view(&lines, above.height as usize);
            f.render_widget(Paragraph::new(shown), above);
        }
        let lower = Rect { y: above.bottom(), height: below, ..area };
        // In a tiny window, the prompt matters most.
        let skip = bottom.len() - below as usize;
        f.render_widget(Paragraph::new(bottom.split_off(skip)), lower);
        if cursor.0 >= skip {
            f.set_cursor_position((lower.x + cursor.1 as u16, lower.y + (cursor.0 - skip) as u16));
        }
    }

    fn conversation(&mut self, view: &View, width: usize) -> Vec<Line<'static>> {
        self.cache.truncate(view.chat.len());
        let mut out = Vec::new();
        for (i, e) in view.chat.iter().enumerate() {
            let fresh = self.cache.get(i).is_some_and(|(w, len, _)| (*w, *len) == (width, e.text.len()));
            if !fresh {
                let new = (width, e.text.len(), entry_lines(e, width));
                if i < self.cache.len() { self.cache[i] = new } else { self.cache.push(new) }
            }
            // Remarks stay together; what people say stands apart.
            let speech = |k: Kind| matches!(k, Kind::You | Kind::Reply);
            if i > 0 && (speech(e.kind) || speech(view.chat[i - 1].kind)) {
                out.push(Line::default());
            }
            out.extend(self.cache[i].2.iter().cloned());
        }
        out
    }

    /// A request for approval. It is never cut without saying so.
    fn request(&mut self, who: &str, what: &str, key: &str, width: usize, height: usize) -> Vec<Line<'static>> {
        let mut body = Vec::new();
        for l in what.trim().lines() {
            body.extend(wrap(
                &[run(l, diff_style(l).unwrap_or(BOLD))],
                width,
                &run("", theme().dim),
                &run("", theme().dim),
            ));
        }
        let choices = choices(key, width);
        let room = height.saturating_sub(choices.len() + 2).max(3);
        let shown = self.request.view(&body, room.min(body.len()));
        let hidden = body.len() - shown.len();
        let title = format!(" {who} needs your OK ");
        let more = if hidden > 0 { format!("{hidden} more lines: page up/down") } else { String::new() };
        let head = theme().ask.add_modifier(Modifier::REVERSED).add_modifier(Modifier::BOLD);
        // Who asks must stay readable, so in a narrow window the rest goes below.
        let beside = title.width() + more.width() < width;
        let (right, below) = if beside { (more.as_str(), "") } else { ("", more.as_str()) };
        let mut out = vec![ends(vec![run(title, head)], run(right, theme().ask), width)];
        out.extend(shown);
        if !below.is_empty() {
            out.push(ends(vec![run(below, theme().ask)], run("", theme().ask), width));
        }
        out.extend(choices);
        out
    }

    fn suggestions(&self, width: usize) -> Vec<Line<'static>> {
        let text = self.input.text();
        let Some(query) = text.strip_prefix("/open ") else { return vec![] };
        let hits = matching(&self.files, query);
        let style = |i| if i == 0 { theme().accent } else { theme().dim };
        hits.iter().take(6).enumerate().map(|(i, f)| Line::styled(cut(f, width), style(i))).collect()
    }

    fn draw_side(&mut self, f: &mut Frame, area: Rect, view: &View, screen: &Screen) {
        let (width, height) = (area.width as usize, (area.height as usize).saturating_sub(1));
        let (lines, hint) = match &self.pane {
            Pane::Plan => {
                let hint = match &view.changed {
                    Some(name) => format!("tab: open a step   ctrl-o: watch {name}"),
                    None => "tab: open a step   ctrl-p: hide".into(),
                };
                (plan_lines(view, &screen.waiting(), width, height), hint)
            }
            Pane::Step(key) => {
                let step = view.steps.iter().find(|s| s.key == *key);
                let mut lines: Vec<_> = step.map(|s| step_head(s, view, &screen.waiting(), width)).unwrap_or_default();
                let mut log = Vec::new();
                for e in view.logs.get(key).into_iter().flatten() {
                    log.extend(entry_lines(e, width));
                }
                lines.extend(self.beside.view(&log, height.saturating_sub(lines.len())));
                (lines, "tab: next step   esc: back to the plan".into())
            }
            Pane::File(file) => {
                if self.file_cache.as_ref().is_none_or(|(w, _)| *w != width) {
                    self.file_cache = Some((width, file_lines(file, width.saturating_sub(4).min(100))));
                }
                let (name, room) = (file.name.clone(), height.saturating_sub(2));
                self.mark_changes(room);
                self.fresh.take_if(|(at, _)| at.elapsed() > FRESH);
                let body = &self.file_cache.as_ref().unwrap().1;
                let shown = self.beside.view(body, room);
                let top = self.beside.top.unwrap_or(self.beside.limit).min(self.beside.limit);
                let percent = (top * 100).checked_div(self.beside.limit).unwrap_or(100);
                let note = match &self.fresh {
                    Some((at, _)) => run(format!("updated {}s ago", at.elapsed().as_secs()), theme().good),
                    None => run(format!("{percent}%"), theme().dim),
                };
                let mut lines = vec![ends(vec![run("  ", BOLD), run(name, theme().dim)], note, width), Line::default()];
                for (i, mut l) in shown.into_iter().enumerate() {
                    let new = self.fresh.as_ref().is_some_and(|(_, lines)| lines.contains(&(top + i)));
                    l.spans.insert(0, Span::styled(if new { "▌ " } else { "  " }, theme().good));
                    lines.push(l);
                }
                (lines, "page up/down: scroll   esc: close".into())
            }
        };
        f.render_widget(Paragraph::new(lines), Rect { height: height as u16, ..area });
        let last = Rect { y: area.y + height as u16, height: area.height.min(1), ..area };
        f.render_widget(Line::styled(cut(&hint, width), theme().dim), last);
    }
}

/// Text on the left, shortened if needed, and a note on the right.
fn ends(left: Vec<Run>, right: Run, width: usize) -> Line<'static> {
    let mut room = width.saturating_sub(right.0.width() + usize::from(!right.0.is_empty()));
    let mut spans = Vec::new();
    for (text, style) in left {
        let text = cut(&text, room);
        room -= text.width();
        spans.push(Span::styled(text, style));
    }
    if !right.0.is_empty() {
        spans.push(Span::raw(" ".repeat(room + 1)));
        spans.push(Span::styled(cut(&right.0, width), right.1));
    }
    Line::from(spans)
}

/// What the keys 1, 2 and 3 answer.
const ANSWERS: [&str; 3] = ["yes", "always", "no"];

/// The answers to a request: side by side, or one per line if that is too wide.
fn choices(key: &str, width: usize) -> Vec<Line<'static>> {
    let bold = theme().ask.add_modifier(Modifier::BOLD);
    let texts = [("1", " yes".into()), ("2", format!(" always allow {key}")), ("3", " no (or n and why)".into())];
    let all = texts.map(|(k, text)| vec![run(k, bold), run(text, Style::new())]);
    let none = run("", Style::new());
    let joined = all.join(&run("   ", Style::new()));
    if joined.iter().map(|(text, _)| text.width()).sum::<usize>() <= width {
        return wrap(&joined, width, &none, &none);
    }
    all.iter().flat_map(|c| wrap(c, width, &none, &run("  ", Style::new()))).collect()
}

fn diff_style(line: &str) -> Option<Style> {
    match line.as_bytes().first() {
        Some(b'+') => Some(theme().good),
        Some(b'-') => Some(theme().bad),
        Some(b'@') => Some(theme().dim),
        _ => None,
    }
}

fn entry_lines(e: &Entry, width: usize) -> Vec<Line<'static>> {
    let plain = |style: Style, first: &str, rest: &str| {
        wrap(&[run(e.text.trim_end(), style)], width, &run(first, style), &run(rest, style))
    };
    match e.kind {
        Kind::You => {
            wrap(&[run(e.text.trim_end(), BOLD)], width, &run("› ", theme().accent), &run("  ", theme().accent))
        }
        Kind::Reply => markdown(&e.text, width, true),
        Kind::Info => plain(theme().dim, "", ""),
        Kind::Notice => plain(theme().notice, "· ", "  "),
        Kind::Error => plain(theme().bad, "error: ", "  "),
        Kind::Diff => {
            let line =
                |l: &str| Line::styled(cut(&l.replace('\t', "    "), width), diff_style(l).unwrap_or(theme().dim));
            e.text.lines().map(line).collect()
        }
    }
}

fn file_lines(file: &Opened, width: usize) -> Vec<Line<'static>> {
    if file.is_markdown() {
        return markdown(&file.text, width, false);
    }
    let language = file.name.rsplit_once('.').map_or(String::new(), |(_, ext)| ext.to_lowercase());
    let digits = file.text.lines().count().to_string().len();
    let mut out = Vec::new();
    for (i, l) in file.text.lines().enumerate() {
        let (first, rest) = (format!("{:>digits$}  ", i + 1), " ".repeat(digits + 2));
        out.extend(wrap(&highlight(l, &language), width, &run(first, theme().dim), &run(rest, theme().dim)));
    }
    out
}

/// How long a step took, and in how many rounds if it needed several.
fn time(s: &StepView) -> String {
    let Some(d) = s.took.or(s.started.filter(|_| s.status == Status::Active).map(|t| t.elapsed())) else {
        return String::new();
    };
    let time = match d.as_secs() {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m {:02}s", s / 60, s % 60),
        s => format!("{}h {:02}m", s / 3600, s / 60 % 60),
    };
    if s.round > 1 { format!("round {} · {time}", s.round) } else { time }
}

/// The mark of a step, and one line about it.
fn state(s: &StepView, view: &View, waiting: &[String]) -> (Run, Run) {
    match s.status {
        Status::Active if waiting.contains(&s.key) => (run("? ", theme().ask), run("waiting for you", theme().ask)),
        Status::Active => (run("● ", theme().accent), run(view.doing.get(&s.key).unwrap_or(&s.title), Style::new())),
        Status::Done if s.unverified => {
            (run("~ ", theme().notice), run(format!("not checked: {}", s.result), theme().notice))
        }
        Status::Done => {
            (run("✓ ", theme().good), run(if s.result.is_empty() { &s.title } else { &s.result }, theme().dim))
        }
        Status::Failed => (run("✗ ", theme().bad), run(&s.result, theme().bad)),
        Status::Pending if s.after.is_empty() => (run("○ ", theme().dim), run("ready", theme().dim)),
        Status::Pending => (run("○ ", theme().dim), run(format!("after {}", s.after.join(", ")), theme().dim)),
    }
}

fn progress(view: &View) -> String {
    let done = view.steps.iter().filter(|s| s.status == Status::Done).count();
    format!("  {done} of {} done", view.steps.len())
}

/// The plan as a list that gets denser until it fits.
fn plan_lines(view: &View, waiting: &[String], width: usize, height: usize) -> Vec<Line<'static>> {
    let mut head = vec![Line::from(vec![Span::styled("Plan", BOLD), Span::raw(progress(view))])];
    if let Some(doing) = view.doing.get("manager") {
        head.push(ends(vec![run(format!("manager: {doing}…"), theme().dim)], run("", theme().dim), width));
    }
    let (done, open): (Vec<_>, Vec<_>) = view.steps.iter().partition(|s| s.status == Status::Done);
    let room = height.saturating_sub(head.len());
    let fold = view.steps.len() * 2 > room && done.len() > 1;
    let steps = if fold { open } else { view.steps.iter().collect() };
    let rest = room.saturating_sub(usize::from(fold) + 1);
    let (details, space) = (steps.len() * 2 <= rest, steps.len() * 3 <= rest);
    if fold {
        head.push(Line::from(vec![
            Span::styled("✓ ", theme().good),
            Span::styled(format!("{} steps done", done.len()), theme().dim),
        ]));
    }
    for s in steps {
        let (mark, about) = state(s, view, waiting);
        if space {
            head.push(Line::default());
        }
        let name = run(&s.key, if s.status == Status::Pending { theme().dim } else { BOLD });
        if details {
            head.push(ends(vec![mark, name], run(time(s), theme().dim), width));
            head.push(ends(vec![run("  ", theme().dim), about], run("", theme().dim), width));
        } else {
            head.push(ends(vec![mark, name, run("  ", theme().dim), about], run(time(s), theme().dim), width));
        }
    }
    if head.len() > height && height > 0 {
        let more = head.len() - height + 1;
        head.truncate(height - 1);
        head.push(Line::styled(format!("… {more} more"), theme().dim));
    }
    head
}

/// The plan in one line, for narrow windows.
fn folded_plan(view: &View, waiting: &[String], width: usize) -> Line<'static> {
    let mut left = vec![run("Plan", BOLD), run(progress(view), Style::new())];
    for s in view.steps.iter().filter(|s| matches!(s.status, Status::Active | Status::Failed)) {
        left.extend([run("  ", theme().dim), state(s, view, waiting).0, run(&s.key, Style::new())]);
    }
    // What happens is more important than how to see more.
    let hint = "ctrl-p: show";
    let fits = left.iter().map(|(text, _)| text.width()).sum::<usize>() + hint.width() < width;
    ends(left, run(if fits { hint } else { "" }, theme().dim), width)
}

fn step_head(s: &StepView, view: &View, waiting: &[String], width: usize) -> Vec<Line<'static>> {
    let (mark, about) = state(s, view, waiting);
    let mut out = vec![ends(vec![mark, run(&s.key, BOLD)], run(time(s), theme().dim), width)];
    out.extend(wrap(&[run(&s.title, theme().dim)], width, &run("", theme().dim), &run("", theme().dim)));
    if !s.check.is_empty() {
        out.push(ends(vec![run(format!("check: {}", s.check), theme().dim)], run("", theme().dim), width));
    }
    if s.status != Status::Done && about.0 != s.title {
        out.push(ends(vec![about], run("", theme().dim), width));
    }
    out.push(Line::styled("─".repeat(width), theme().line));
    out
}

/// Put the latest reply on the clipboard.
fn copy_reply(screen: &Screen) {
    let reply = screen.view().and_then(|v| v.chat.iter().rev().find(|e| e.kind == Kind::Reply).map(|e| e.text.clone()));
    let Some(text) = reply else { return };
    let tools: [(&str, &[&str]); 3] = [("pbcopy", &[]), ("wl-copy", &[]), ("xclip", &["-selection", "clipboard"])];
    let copied = tools.iter().any(|(name, args)| {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut c = Command::new(name);
        c.args(*args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null());
        c.spawn().is_ok_and(|mut child| {
            let sent = child.stdin.take().is_some_and(|mut i| i.write_all(text.as_bytes()).is_ok());
            sent && child.wait().is_ok_and(|s| s.success())
        })
    });
    screen.info(if copied { "copied the last reply" } else { "no clipboard program found" });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Plan, Step};
    use ratatui::backend::TestBackend;

    fn text(w: &mut Window, screen: &Screen, width: u16, height: u16) -> String {
        w.refresh(screen);
        let mut term = Terminal::new(TestBackend::new(width, height)).unwrap();
        term.draw(|f| w.draw(f, screen)).unwrap();
        let b = term.backend().buffer().clone();
        let row = |y| (0..width).map(|x| b[(x, y)].symbol()).collect::<String>().trim_end().to_string();
        (0..height).map(row).collect::<Vec<_>>().join("\n")
    }

    fn step(key: &str, deps: &[&str]) -> Step {
        let depends_on = deps.iter().map(|d| d.to_string()).collect();
        Step { key: key.into(), title: format!("do {key}"), depends_on, read_only: true, ..Default::default() }
    }

    fn working() -> (Screen, Window) {
        let screen = Screen::window();
        let mut plan = Plan::default();
        plan.add(vec![
            step("look", &[]),
            step("fix", &["look"]),
            step("docs", &["look"]),
            step("test", &["fix", "docs"]),
        ])
        .unwrap();
        plan.start_next(4);
        screen.plan(&plan, true);
        plan.finish("look", true, "it is in src/a.rs").unwrap();
        plan.start_next(4);
        screen.plan(&plan, false);
        screen.you("fix the bug");
        screen.update(|v| {
            v.chat.push(Entry { kind: Kind::Reply, text: "I am **on it**.".into() });
            v.doing.insert("fix".into(), "editing src/a.rs".into());
            v.logs.insert("fix".into(), vec![Entry { kind: Kind::Diff, text: "-old\n+new".into() }]);
        });
        (screen, Window::new(".".into(), Input::default()))
    }

    fn press(w: &mut Window, screen: &Screen, code: KeyCode) -> Option<Command> {
        w.on(Event::Key(KeyEvent::from(code)), screen)
    }

    #[test]
    fn shows_the_plan_beside_the_chat() {
        let (screen, mut w) = working();
        let t = text(&mut w, &screen, 120, 24);
        for part in [
            "› fix the bug",
            "I am on it.",
            "Plan  1 of 4 done",
            "✓ look",
            "it is in src/a.rs",
            "● fix",
            "editing src/a.rs",
            "after fix, docs",
        ] {
            assert!(t.contains(part), "{part}\n{t}");
        }
        let narrow = text(&mut w, &screen, 60, 24);
        assert!(narrow.contains("Plan  1 of 4 done  ● fix  ● docs") && !narrow.contains("editing"), "{narrow}");
        w.on(Event::Key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL)), &screen);
        assert!(text(&mut w, &screen, 60, 24).contains("editing src/a.rs"));
    }

    #[test]
    fn tab_goes_through_the_steps() {
        let (screen, mut w) = working();
        text(&mut w, &screen, 120, 24);
        press(&mut w, &screen, KeyCode::Tab);
        let t = text(&mut w, &screen, 120, 24);
        assert!(t.contains("do fix") && t.contains("+new") && t.contains("I am on it."), "{t}");
        press(&mut w, &screen, KeyCode::Tab);
        assert!(text(&mut w, &screen, 120, 24).contains("do docs"));
        press(&mut w, &screen, KeyCode::Esc);
        assert!(text(&mut w, &screen, 120, 24).contains("Plan  1 of 4"));
    }

    #[tokio::test]
    async fn requests_stand_out_and_are_never_cut_silently() {
        let (screen, mut w) = working();
        let screen = Arc::new(screen);
        let what: String = (0..40).map(|i| format!("+line {i}\n")).collect();
        let ask = screen.clone();
        tokio::spawn(async move { ask.ask("fix", "edit", &what).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        let t = text(&mut w, &screen, 120, 24);
        for part in
            ["fix needs your OK", "+line 0", "more lines: page up/down", "2 always allow edit", "waiting for you"]
        {
            assert!(t.contains(part), "{part}\n{t}");
        }
        let t = text(&mut w, &screen, 30, 24);
        for part in ["fix needs your OK", "+line 0", "more lines: page up/down", "2 always allow edit"] {
            assert!(t.contains(part), "{part}\n{t}");
        }
        press(&mut w, &screen, KeyCode::Tab);
        assert!(text(&mut w, &screen, 120, 24).matches("waiting for you").count() == 1, "also inside the step");
        for _ in 0..12 {
            press(&mut w, &screen, KeyCode::PageDown);
            text(&mut w, &screen, 120, 24);
        }
        assert!(text(&mut w, &screen, 120, 24).contains("+line 39"));
    }

    #[test]
    fn opens_and_follows_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("README.md");
        std::fs::write(&path, "# Hello\n\nSome `code`.\n").unwrap();
        std::fs::write(dir.path().join("a.rs"), "").unwrap();
        let screen = Screen::window();
        let mut w = Window::new(dir.path().into(), Input::default());
        w.input.insert("/open read");
        assert!(text(&mut w, &screen, 120, 20).contains("README.md"));
        press(&mut w, &screen, KeyCode::Tab);
        assert_eq!(w.input.text(), "/open README.md");
        screen.update(|v| v.open = Opened::load(path.clone(), "README.md".into()).ok());
        let t = text(&mut w, &screen, 120, 20);
        assert!(t.contains("Hello") && !t.contains("# Hello") && t.contains("Some code."), "{t}");
        std::fs::write(&path, "changed").unwrap();
        let later = std::time::SystemTime::now() + Duration::from_secs(5);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(later).unwrap();
        let t = text(&mut w, &screen, 120, 20);
        assert!(t.contains("▌ changed") && t.contains("updated 0s ago"), "{t}");
        press(&mut w, &screen, KeyCode::Esc);
        assert!(!text(&mut w, &screen, 120, 20).contains("changed"));
    }

    #[test]
    fn a_change_in_a_long_file_comes_into_view() {
        let dir = tempfile::tempdir().unwrap();
        let body = |n: usize| (0..n).map(|i| format!("- item {i}.\n")).collect::<String>();
        std::fs::write(dir.path().join("a.md"), body(100)).unwrap();
        let screen = Screen::window();
        screen.update(|v| v.changed = Some("a.md".into()));
        let mut w = Window::new(dir.path().into(), Input::default());
        w.on(Event::Key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL)), &screen);
        assert!(text(&mut w, &screen, 120, 20).contains("item 0."));
        let Pane::File(f) = &mut w.pane else { panic!() };
        f.modified = None;
        std::fs::write(dir.path().join("a.md"), body(101)).unwrap();
        let t = text(&mut w, &screen, 120, 20);
        assert!(t.contains("▌ • item 100.") && !t.contains("▌ • item 99."), "{t}");
    }

    #[test]
    fn scrolling_stays_put_and_returns_to_the_end() {
        let (screen, mut w) = working();
        (0..50).for_each(|i| screen.info(&format!("line {i}.")));
        assert!(text(&mut w, &screen, 60, 20).contains("line 49."));
        press(&mut w, &screen, KeyCode::PageUp);
        let before = text(&mut w, &screen, 60, 20);
        assert!(!before.contains("line 49.") && before.contains("more below"));
        screen.info("another");
        assert_eq!(text(&mut w, &screen, 60, 20), before);
        w.input.insert("hi");
        assert!(matches!(press(&mut w, &screen, KeyCode::Enter), Some(Command::Line(l)) if l == "hi"));
        assert!(text(&mut w, &screen, 60, 20).contains("another"));
    }

    #[tokio::test]
    async fn one_key_answers_a_request_but_not_while_writing() {
        let (screen, mut w) = working();
        let screen = Arc::new(screen);
        press(&mut w, &screen, KeyCode::Char('1'));
        assert!(!w.input.is_empty(), "nobody asks, so it is text");
        for (key, expected) in [('1', "Yes"), ('2', "Always"), ('3', "No(\"\")")] {
            w.input = Input::default();
            let ask = screen.clone();
            let answer = tokio::spawn(async move { ask.ask("fix", "edit", "edit a.rs").await });
            tokio::time::sleep(Duration::from_millis(20)).await;
            press(&mut w, &screen, KeyCode::Char(key));
            assert!(screen.asking().is_some(), "it had only just appeared");
            tokio::time::sleep(Duration::from_millis(750)).await;
            w.input.insert("chat ");
            press(&mut w, &screen, KeyCode::Char(key));
            assert!(screen.asking().is_some(), "a message is being written");
            w.input = Input::default();
            press(&mut w, &screen, KeyCode::Char(key));
            assert_eq!(format!("{:?}", answer.await.unwrap()), expected);
        }
    }

    #[test]
    fn choices_stay_whole_when_narrow() {
        let lines = |width| choices("bash:cargo", width).iter().map(|l| l.to_string()).collect::<Vec<_>>();
        assert_eq!(lines(80), ["1 yes   2 always allow bash:cargo   3 no (or n and why)"]);
        assert_eq!(lines(30), ["1 yes", "2 always allow bash:cargo", "3 no (or n and why)"]);
        assert_eq!(lines(20), ["1 yes", "2 always allow", "  bash:cargo", "3 no (or n and why)"]);
    }

    #[test]
    fn any_size_works() {
        let (screen, mut w) = working();
        w.input.insert("some\nlonger text to type");
        for width in [1, 2, 5, 20, 99, 100, 101, 300] {
            for height in [1, 2, 3, 6, 12, 60] {
                for pane in 0..3 {
                    match pane {
                        0 => w.show(Pane::Plan),
                        1 => w.show(Pane::Step("fix".into())),
                        _ => w.show(Pane::File(Opened {
                            path: "x".into(),
                            name: "x.md".into(),
                            text: "| a |\n|---|\n| b |".into(),
                            modified: None,
                        })),
                    }
                    text(&mut w, &screen, width, height);
                }
            }
        }
    }

    #[test]
    fn long_plans_get_denser() {
        let mut view = View::default();
        let s = |i: usize, status| StepView {
            key: format!("s{i}"),
            title: "t".into(),
            status,
            result: "r".into(),
            check: String::new(),
            round: 1,
            unverified: false,
            after: vec![],
            started: None,
            took: None,
        };
        view.steps = (0..20).map(|i| s(i, if i < 12 { Status::Done } else { Status::Pending })).collect();
        let lines = |h| plan_lines(&view, &[], 40, h).iter().map(|l| l.to_string()).collect::<Vec<_>>();
        assert_eq!(lines(70).iter().filter(|l| l.starts_with('✓')).count(), 12);
        let folded = lines(20);
        assert!(
            folded.contains(&"✓ 12 steps done".into())
                && folded.iter().any(|l| l.contains("s19"))
                && folded.len() <= 20,
            "{folded:?}"
        );
        assert!(lines(6).len() == 6 && lines(6)[5].contains("more"));
    }

    #[test]
    fn finds_files_by_part_of_their_name() {
        let files: Vec<String> = ["docs/DESIGN.md", "src/design.rs", "a/design.md", "x.rs"].map(String::from).into();
        assert_eq!(matching(&files, "design.md"), ["a/design.md", "docs/DESIGN.md"]);
        assert_eq!(matching(&files, "./src/de"), ["src/design.rs"]);
    }
}
