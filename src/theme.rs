//! Colors. With 24-bit color, a soft palette for a dark or a light background;
//! otherwise the terminal's own colors.
use ratatui::style::{Color, Modifier, Style};
use std::sync::OnceLock;

pub struct Theme {
    /// Less important text.
    pub dim: Style,
    /// Lines between things.
    pub line: Style,
    pub accent: Style,
    pub good: Style,
    pub bad: Style,
    /// Something needs the user.
    pub ask: Style,
    pub notice: Style,
    pub code: Style,
    /// The background of code.
    pub panel: Style,
    pub string: Style,
    pub keyword: Style,
    pub number: Style,
}

pub const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);

const fn fg(color: Color) -> Style {
    Style::new().fg(color)
}

const fn rgb(hex: u32) -> Color {
    Color::Rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

const DARK: Theme = Theme {
    dim: fg(rgb(0x8a8c99)),
    line: fg(rgb(0x41434f)),
    accent: fg(rgb(0x8fb4f5)),
    good: fg(rgb(0x8ccf9f)),
    bad: fg(rgb(0xf2938c)),
    ask: fg(rgb(0xf0a3c8)),
    notice: fg(rgb(0xd9c48f)),
    code: fg(rgb(0xb5d8cd)),
    panel: Style::new().bg(rgb(0x272932)),
    string: fg(rgb(0xa9d39b)),
    keyword: fg(rgb(0xbcaef2)),
    number: fg(rgb(0xe8b98f)),
};

const LIGHT: Theme = Theme {
    dim: fg(rgb(0x696b76)),
    line: fg(rgb(0xcfd0d8)),
    accent: fg(rgb(0x2f5fd0)),
    good: fg(rgb(0x2c7a45)),
    bad: fg(rgb(0xb93a32)),
    ask: fg(rgb(0xa8327a)),
    notice: fg(rgb(0x7d6210)),
    code: fg(rgb(0x1f6a5c)),
    panel: Style::new().bg(rgb(0xeff0f4)),
    string: fg(rgb(0x3b7a2a)),
    keyword: fg(rgb(0x6b46c1)),
    number: fg(rgb(0xa85a12)),
};

const TERMINAL: Theme = Theme {
    dim: Style::new().add_modifier(Modifier::DIM),
    line: Style::new().add_modifier(Modifier::DIM),
    accent: fg(Color::LightBlue),
    good: fg(Color::Green),
    bad: fg(Color::Red),
    ask: fg(Color::LightMagenta),
    notice: fg(Color::Yellow),
    code: fg(Color::Cyan),
    panel: Style::new(),
    string: fg(Color::Green),
    keyword: fg(Color::LightMagenta),
    number: fg(Color::Yellow),
};

const NONE: Theme = Theme {
    accent: Style::new(),
    good: Style::new(),
    bad: Style::new(),
    ask: Style::new(),
    notice: Style::new(),
    code: Style::new(),
    string: Style::new(),
    keyword: Style::new(),
    number: Style::new(),
    ..TERMINAL
};

fn choose(var: impl Fn(&str) -> Option<String>) -> &'static Theme {
    if var("NO_COLOR").is_some_and(|v| !v.is_empty()) {
        return &NONE;
    }
    if !var("COLORTERM").is_some_and(|v| v == "truecolor" || v == "24bit") {
        return &TERMINAL;
    }
    // Some terminals tell their colors as "text;background".
    let background = var("COLORFGBG").and_then(|v| v.rsplit(';').next()?.parse::<u8>().ok());
    if matches!(background, Some(7 | 9..=15)) { &LIGHT } else { &DARK }
}

pub fn theme() -> &'static Theme {
    static THEME: OnceLock<&Theme> = OnceLock::new();
    THEME.get_or_init(|| choose(|name| std::env::var(name).ok()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_terminal() {
        let pick = |vars: &[(&str, &str)]| {
            let find = |name: &str| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
            choose(find).accent
        };
        let full = ("COLORTERM", "truecolor");
        assert_eq!(pick(&[]), TERMINAL.accent);
        assert_eq!(pick(&[full]), DARK.accent);
        assert_eq!(pick(&[full, ("COLORFGBG", "15;0")]), DARK.accent);
        assert_eq!(pick(&[full, ("COLORFGBG", "0;default;15")]), LIGHT.accent);
        assert_eq!(pick(&[full, ("NO_COLOR", "1")]), Style::new());
    }
}
