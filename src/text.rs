//! Styled text for the window: wrapping, and Markdown.
use crate::theme::{BOLD, theme};
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// A piece of text in one style.
pub type Run = (String, Style);

pub fn run(text: impl Into<String>, style: Style) -> Run {
    (text.into(), style)
}

fn line(chars: &[(char, Style)]) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    for &(c, style) in chars {
        match spans.last_mut() {
            Some(s) if s.style == style => s.content.to_mut().push(c),
            _ => spans.push(Span::styled(c.to_string(), style)),
        }
    }
    Line::from(spans)
}

/// Shorten to `width` columns.
pub fn cut(s: &str, width: usize) -> String {
    if s.width() <= width {
        return s.into();
    }
    let (mut out, mut used) = (String::new(), 1);
    for c in s.chars() {
        used += c.width().unwrap_or(0);
        if used > width {
            break;
        }
        out.push(c);
    }
    // Characters that are drawn as one, such as some emoji, can be wider or
    // narrower together than on their own. The whole is what counts.
    while !out.is_empty() && out.width() >= width {
        out.pop();
    }
    if width == 0 { out } else { out + "…" }
}

/// Break text into lines of at most `width` columns, between words if
/// possible. The first line starts with `first` and the others with `rest`.
pub fn wrap(runs: &[Run], width: usize, first: &Run, rest: &Run) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let mut current: Vec<(char, Style)> = first.0.chars().map(|c| (c, first.1)).collect();
    let (mut start, mut used) = (current.len(), first.0.width());
    // Where the line can be broken: after the latest space.
    let mut gap = None;
    let chars = runs.iter().flat_map(|(t, s)| t.chars().map(move |c| (c, *s)));
    for (c, style) in chars
        .flat_map(|(c, s)| std::iter::repeat_n((if c == '\t' { ' ' } else { c }, s), if c == '\t' { 4 } else { 1 }))
    {
        let w = c.width().unwrap_or(0);
        let full = used + w > width && current.len() > start;
        if c == '\n' || full {
            let mut next: Vec<(char, Style)> = rest.0.chars().map(|c| (c, rest.1)).collect();
            start = next.len();
            if full
                && c != ' '
                && c != '\n'
                && let Some(g) = gap
            {
                next.extend(current.drain(g..));
            }
            while full && current.last().is_some_and(|(c, _)| *c == ' ') {
                current.pop();
            }
            out.push(line(&current));
            current = next;
            used = current.iter().map(|(c, _)| c.width().unwrap_or(0)).sum();
            gap = None;
            if c == '\n' || c == ' ' {
                continue;
            }
        }
        current.push((c, style));
        used += w;
        if c == ' ' {
            gap = Some(current.len());
        }
    }
    out.push(line(&current));
    out
}

/// Shorten a line to `width` columns.
fn clip(l: Line<'static>, width: usize) -> Line<'static> {
    if l.width() <= width {
        return l;
    }
    let mut room = width;
    let mut spans = Vec::new();
    for s in l.spans {
        let whole = s.width() < room;
        // One column is left for the mark that something is missing.
        let text = if whole { s.content.to_string() } else { cut(&format!("{}  ", s.content), room) };
        room -= text.width();
        spans.push(Span::styled(text, s.style));
        if !whole {
            break;
        }
    }
    Line::from(spans)
}

const KEYWORDS: &str = " and as async await bool break case catch class const continue def default do done echo elif else \
    enum esac except export extends extern false fi final finally fn for from func function if impl implements import in \
    int interface is lambda let loop match mod mut new nil none not null or package pass private protected pub public \
    raise return self static str string struct super switch then this throw trait true try type typeof union unsafe use \
    var void where while with yield select insert update delete create table join on group order by ";

/// What starts a comment, or None for text that is not code.
fn comment_mark(language: &str) -> Option<&'static str> {
    Some(match language {
        "py" | "python" | "sh" | "bash" | "zsh" | "shell" | "toml" | "yaml" | "yml" | "rb" | "ruby" | "r" => "#",
        "sql" | "lua" | "hs" | "haskell" => "--",
        "rs" | "rust" | "js" | "javascript" | "jsx" | "ts" | "typescript" | "tsx" | "go" | "c" | "h" | "cpp"
        | "java" | "kt" | "kotlin" | "swift" | "cs" | "php" | "json" | "jsonc" | "scala" | "dart" | "zig" => "//",
        _ => return None,
    })
}

/// Color one line of code. Simple rules that suit most languages; what spans
/// several lines, such as a block comment, is not recognized.
pub fn highlight(code: &str, language: &str) -> Vec<Run> {
    let t = theme();
    let language = language.to_lowercase();
    let Some(comment) = comment_mark(&language) else { return vec![run(code, t.code)] };
    let (mut out, mut rest) = (Vec::new(), code);
    let mut before = ' ';
    while let Some(c) = rest.chars().next() {
        let word = |c: char| c.is_alphanumeric() || c == '_';
        let (len, style) = if rest.starts_with(comment) && before.is_whitespace() {
            (rest.len(), t.dim)
        } else if matches!(c, '"' | '\'' | '`') {
            let mut escaped = false;
            let end = rest.char_indices().skip(1).find(|(_, e)| {
                let closes = *e == c && !escaped;
                escaped = *e == '\\' && !escaped;
                closes
            });
            match end {
                // In Rust, a lone quote starts a lifetime.
                Some((i, _)) if !(c == '\'' && matches!(language.as_str(), "rs" | "rust") && i > 4) => {
                    (i + 1, t.string)
                }
                _ => (1, Style::new()),
            }
        } else if word(c) {
            let len = rest.find(|c| !word(c)).unwrap_or(rest.len());
            let text = &rest[..len];
            let known =
                KEYWORDS.contains(&format!(" {} ", if language == "sql" { text.to_lowercase() } else { text.into() }));
            let number = c.is_ascii_digit();
            (
                len,
                if number {
                    t.number
                } else if known {
                    t.keyword
                } else {
                    Style::new()
                },
            )
        } else {
            (c.len_utf8(), Style::new())
        };
        out.push(run(&rest[..len], style));
        before = rest[..len].chars().last().unwrap_or(' ');
        rest = &rest[len..];
    }
    out
}

type Cell = Vec<Run>;

struct Markdown {
    out: Vec<Line<'static>>,
    width: usize,
    /// Text of the current block.
    runs: Vec<Run>,
    styles: Vec<Style>,
    /// Next number of each open list; None for bullets.
    lists: Vec<Option<u64>>,
    /// Width of the marker of each open list item.
    indents: Vec<usize>,
    marker: Option<String>,
    quotes: usize,
    code: bool,
    language: String,
    /// Whether single line breaks count.
    breaks: bool,
    link: Option<String>,
    rows: Vec<Vec<Cell>>,
    /// In the title of the document, which gets a line below.
    title: bool,
    /// An empty line belongs before the next block.
    gap: bool,
}

/// Render Markdown. `breaks` keeps single line breaks, which chat messages rely
/// on and which files only use to limit their line length.
pub fn markdown(text: &str, width: usize, breaks: bool) -> Vec<Line<'static>> {
    let options = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_YAML_STYLE_METADATA_BLOCKS;
    let mut m = Markdown {
        out: vec![],
        width: width.max(10),
        runs: vec![],
        styles: vec![Style::new()],
        lists: vec![],
        indents: vec![],
        marker: None,
        quotes: 0,
        code: false,
        language: String::new(),
        breaks,
        link: None,
        rows: vec![],
        gap: false,
        title: false,
    };
    for event in Parser::new_ext(text, options) {
        m.event(event);
    }
    m.block();
    m.out
}

impl Markdown {
    fn style(&self) -> Style {
        *self.styles.last().unwrap()
    }

    fn push(&mut self, style: Style) {
        self.styles.push(self.style().patch(style));
    }

    fn pop(&mut self) {
        if self.styles.len() > 1 {
            self.styles.pop();
        }
    }

    fn text(&mut self, text: &str) {
        self.runs.push((text.into(), self.style()));
    }

    fn separate(&mut self) {
        if std::mem::take(&mut self.gap) && !self.out.is_empty() {
            self.out.push(Line::default());
        }
    }

    /// What the lines of the current block start with.
    fn prefixes(&mut self) -> (Run, Run) {
        let quote = "┃ ".repeat(self.quotes);
        let rest = quote.clone() + &" ".repeat(self.indents.iter().sum());
        let first = match self.marker.take() {
            Some(m) => quote + &" ".repeat(self.indents.iter().rev().skip(1).sum()) + &m,
            None => rest.clone(),
        };
        {
            let style = if self.quotes > 0 { theme().line } else { theme().accent };
            ((first, style), (rest, theme().line))
        }
    }

    /// Finish the current block of text.
    fn block(&mut self) {
        let mut runs = std::mem::take(&mut self.runs);
        if self.code
            && let Some((last, _)) = runs.last_mut()
        {
            last.truncate(last.trim_end_matches('\n').len());
        }
        if runs.is_empty() && self.marker.is_none() {
            return;
        }
        self.separate();
        let (first, rest) = self.prefixes();
        if self.code {
            return self.code_block(&runs, &first, &rest);
        }
        self.out.extend(wrap(&runs, self.width, &first, &rest));
    }

    /// Code stands on a panel of its own.
    fn code_block(&mut self, runs: &[Run], first: &Run, rest: &Run) {
        let panel = theme().panel;
        let none = run("", Style::new());
        let inner = self.width.saturating_sub(rest.0.width() + 4).max(4);
        let code: String = runs.iter().map(|(t, _)| t.as_str()).collect();
        let mut body = Vec::new();
        for l in code.lines() {
            let l = highlight(l, &self.language);
            // Wrapping would scramble the diagrams and tables found in files.
            if self.breaks {
                body.extend(wrap(&l, inner, &none, &none));
            } else {
                body.extend(wrap(&l, usize::MAX, &none, &none).into_iter().map(|l| clip(l, inner)));
            }
        }
        // Short commands do not need the space.
        if body.len() > 2 {
            body.insert(0, Line::default());
            body.push(Line::default());
        }
        for (i, l) in body.into_iter().enumerate() {
            let pad = inner.saturating_sub(l.width()) + 2;
            let (start, style) = if i == 0 { first } else { rest };
            let mut spans = vec![Span::styled(start.clone(), *style), Span::styled("  ", panel)];
            spans.extend(l.spans.into_iter().map(|s| s.patch_style(panel)));
            spans.push(Span::styled(" ".repeat(pad), panel));
            self.out.push(Line::from(spans));
        }
    }

    fn event(&mut self, event: Event) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(t) => self.text(&t),
            Event::Code(t) => self.runs.push((t.to_string(), self.style().patch(theme().code).patch(theme().panel))),
            Event::SoftBreak => self.text(if self.breaks { "\n" } else { " " }),
            Event::HardBreak => self.text("\n"),
            Event::Html(t) | Event::InlineHtml(t) => self.runs.push((t.to_string(), theme().dim)),
            Event::Rule => {
                self.gap = true;
                self.separate();
                self.out.push(Line::styled("─".repeat(self.width), theme().line));
                self.gap = true;
            }
            Event::TaskListMarker(done) => {
                self.marker = Some(if done { "✓ " } else { "○ " }.into());
            }
            _ => {}
        }
    }

    fn start(&mut self, tag: Tag) {
        match tag {
            Tag::Heading { level, .. } => {
                self.block();
                let level = level as usize;
                self.title = level == 1;
                if level <= 2 && !self.breaks && !self.out.is_empty() {
                    self.separate();
                    self.gap = true;
                }
                self.push(match level {
                    1 | 2 => BOLD.patch(theme().accent),
                    3 => BOLD,
                    _ => BOLD.patch(theme().dim),
                });
            }
            Tag::BlockQuote(_) => {
                self.block();
                self.quotes += 1;
                self.push(theme().dim);
            }
            Tag::CodeBlock(kind) => {
                self.block();
                self.gap |= self.lists.is_empty();
                self.language = match kind {
                    CodeBlockKind::Fenced(info) => info.split([' ', ',']).next().unwrap_or("").into(),
                    CodeBlockKind::Indented => String::new(),
                };
                self.code = true;
                self.push(Style::new());
            }
            Tag::MetadataBlock(_) => {
                self.code = true;
                self.language = "yaml".into();
                self.push(Style::new());
            }
            Tag::List(first) => {
                self.block();
                self.lists.push(first);
            }
            Tag::Item => {
                let marker = match self.lists.last_mut() {
                    Some(Some(n)) => {
                        *n += 1;
                        format!("{}. ", *n - 1)
                    }
                    _ if self.indents.len() % 2 == 1 => "◦ ".into(),
                    _ => "• ".into(),
                };
                self.indents.push(marker.width());
                self.marker = Some(marker);
            }
            Tag::Emphasis => self.push(Style::new().add_modifier(Modifier::ITALIC)),
            Tag::Strong => self.push(BOLD),
            Tag::Strikethrough => self.push(Style::new().add_modifier(Modifier::CROSSED_OUT)),
            Tag::Link { dest_url, .. } => {
                self.link = Some(dest_url.to_string());
                self.push(theme().accent.add_modifier(Modifier::UNDERLINED));
            }
            Tag::Image { .. } => self.text("[image] "),
            Tag::Table(_) => self.block(),
            Tag::TableHead | Tag::TableRow => self.rows.push(vec![]),
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph | TagEnd::HtmlBlock => {
                self.block();
                self.gap = self.lists.is_empty();
            }
            TagEnd::Heading(_) => {
                self.block();
                self.pop();
                if std::mem::take(&mut self.title) {
                    self.out.push(Line::styled("─".repeat(self.width), theme().line));
                }
                self.gap = true;
            }
            TagEnd::CodeBlock | TagEnd::MetadataBlock(_) => {
                self.block();
                self.code = false;
                self.pop();
                self.gap = self.lists.is_empty();
            }
            TagEnd::BlockQuote(_) => {
                self.block();
                self.pop();
                self.quotes = self.quotes.saturating_sub(1);
                self.gap = true;
            }
            TagEnd::Item => {
                self.block();
                self.indents.pop();
            }
            TagEnd::List(_) => {
                self.lists.pop();
                self.gap = self.lists.is_empty();
            }
            TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => self.pop(),
            TagEnd::Link => {
                self.pop();
                let shown = self.runs.last().map(|(t, _)| t.clone()).unwrap_or_default();
                if let Some(url) = self.link.take().filter(|u| u.starts_with("http") && *u != shown) {
                    self.runs.push((format!(" ({url})"), theme().dim));
                }
            }
            TagEnd::TableCell => {
                let cell = std::mem::take(&mut self.runs);
                if let Some(row) = self.rows.last_mut() {
                    row.push(cell);
                }
            }
            TagEnd::Table => self.table(),
            _ => {}
        }
    }

    fn table(&mut self) {
        self.separate();
        let rows = std::mem::take(&mut self.rows);
        let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
        let natural = |cell: &Cell| cell.iter().map(|(t, _)| t.width()).sum::<usize>();
        let mut widths: Vec<usize> =
            (0..columns).map(|i| rows.iter().filter_map(|r| r.get(i)).map(natural).max().unwrap_or(0).max(1)).collect();
        let full = widths.clone();
        let longest_word = |cell: &Cell| {
            let text: String = cell.iter().map(|(t, _)| t.as_str()).collect();
            text.split_whitespace().map(|w| w.width()).max().unwrap_or(0)
        };
        let words: Vec<usize> =
            (0..columns).map(|i| rows.iter().filter_map(|r| r.get(i)).map(longest_word).max().unwrap_or(0)).collect();
        // Take space until the table fits, from columns with little text too, or
        // the ones with long text get very tall. Words are only broken if they must be.
        let room = self.width.saturating_sub(2 * columns.saturating_sub(1)).max(columns * 4);
        while widths.iter().sum::<usize>() > room {
            let spare =
                (0..columns).filter(|i| widths[*i] > words[*i]).max_by_key(|i| widths[*i].pow(2) * 100 / full[*i]);
            let i = spare.unwrap_or_else(|| (0..columns).max_by_key(|i| widths[*i]).unwrap());
            widths[i] -= 1;
        }
        let none = run("", Style::new());
        // Rows are set apart if some take several lines, and then all of them.
        let tall = rows.iter().skip(1).any(|r| r.iter().zip(&widths).any(|(c, w)| natural(c) > *w));
        for (r, row) in rows.iter().enumerate() {
            let cells: Vec<_> =
                (0..columns).map(|i| wrap(row.get(i).map_or(&[][..], |c| c), widths[i], &none, &none)).collect();
            for n in 0..cells.iter().map(Vec::len).max().unwrap_or(0) {
                let mut spans = Vec::new();
                for (cell, width) in cells.iter().zip(&widths) {
                    let part = cell.get(n).cloned().unwrap_or_default();
                    let pad = width.saturating_sub(part.width()) + 2;
                    let bold = |s: Span<'static>| if r == 0 { s.patch_style(BOLD) } else { s };
                    spans.extend(part.spans.into_iter().map(bold));
                    spans.push(Span::raw(" ".repeat(pad)));
                }
                spans.pop();
                self.out.push(Line::from(spans));
            }
            if r == 0 || (tall && r + 1 < rows.len()) {
                let total = widths.iter().sum::<usize>() + 2 * (columns - 1);
                self.out.push(Line::styled("─".repeat(total), theme().line));
            }
        }
        self.gap = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[Line]) -> Vec<String> {
        lines.iter().map(|l| l.to_string().trim_end().to_string()).collect()
    }

    fn wrapped(s: &str, width: usize) -> Vec<String> {
        plain(&wrap(&[run(s, BOLD)], width, &run("> ", theme().dim), &run("  ", theme().dim)))
    }

    #[test]
    fn cut_text_is_never_too_wide() {
        for s in [
            "a\nb\nc\nd",
            "☁\u{fe0f}☁\u{fe0f}☁\u{fe0f}",
            "👩‍💻👩‍💻👩‍💻",
            "漢字漢字",
            "e\u{301}e\u{301}e\u{301}",
            "plain text",
        ] {
            for width in 0..12 {
                let short = cut(s, width);
                assert!(short.width() <= width, "{s:?} cut to {width}: {short:?}");
            }
        }
    }

    #[test]
    fn wraps_between_words() {
        assert_eq!(wrapped("one two three", 9), ["> one two", "  three"]);
        assert_eq!(wrapped("a\n\nb", 9), ["> a", "", "  b"]);
        assert_eq!(wrapped("abcdefghij", 6), ["> abcd", "  efgh", "  ij"]);
        assert_eq!(wrapped("日本語日本", 6), ["> 日本", "  語日", "  本"], "wide characters");
        assert_eq!(wrapped("", 6), [">"]);
        assert_eq!(wrapped("abc", 1).len(), 3, "too narrow, but it ends");
        assert_eq!((cut("hello", 4), cut("日本語", 4), cut("ok", 2)), ("hel…".into(), "日…".into(), "ok".into()));
    }

    #[test]
    fn renders_markdown() {
        let text = "# Title\nsome *long*\ntext\n\n- one\n  - two\n1. `x`\n\n> quoted\n\n```rust\nlet a;\n\nlet b;\n```\n[site](http://a.b) end";
        let expected = [
            "Title",
            &*"─".repeat(40),
            "",
            "some long text",
            "",
            "• one",
            "  ◦ two",
            "",
            "1. x",
            "",
            "┃ quoted",
            "",
            "",
            "  let a;",
            "",
            "  let b;",
            "",
            "",
            "site (http://a.b) end",
        ];
        assert_eq!(plain(&markdown(text, 40, false)), expected);
        assert_eq!(plain(&markdown("a\nb", 40, true)), ["a", "b"]);
        let diagram = "```\n+-- a long box --+\n|\n```";
        assert_eq!(plain(&markdown(diagram, 12, false)), ["  +-- a l…", "  |"]);
    }

    #[test]
    fn tables_fit_the_width() {
        let text = "| a | b |\n|---|---|\n| x | one two three four |\n| y | z |";
        let wide = plain(&markdown(text, 40, false));
        assert_eq!(wide, ["a  b", "─".repeat(21).as_str(), "x  one two three four", "y  z"]);
        let narrow = markdown(text, 14, false);
        assert!(narrow.iter().all(|l| l.width() <= 14), "{:?}", plain(&narrow));
    }

    #[test]
    fn columns_with_long_text_get_more_space() {
        let text =
            format!("| a | b |\n|---|---|\n| one, two, three, four, five, six | {} |\n| x | y |", "word ".repeat(17));
        let lines = plain(&markdown(&text, 64, false));
        assert!(lines[0].find('b').unwrap() < 28, "{lines:#?}");
        assert!(lines.iter().all(|l| l.width() <= 64), "{lines:#?}");
    }

    #[test]
    fn colors_code() {
        let t = theme();
        let styles = |code, language| {
            let part = |(text, style): Run| (!text.trim().is_empty()).then_some((text, style));
            highlight(code, language).into_iter().filter_map(part).collect::<Vec<_>>()
        };
        let s = |text: &str, style| (text.to_string(), style);
        assert_eq!(styles("let 12 // é", "rust"), [s("let", t.keyword), s("12", t.number), s("// é", t.dim)]);
        assert_eq!(styles(r#""a\"b" x"#, "py")[0], s(r#""a\"b""#, t.string));
        assert_eq!(styles("&'a str", "rust")[1], s("'", Style::new()), "a lifetime");
        assert_eq!(styles("http://x", "js").len(), 5, "not a comment");
        assert_eq!(styles("if x", ""), [s("if x", t.code)], "not code");
    }
}
