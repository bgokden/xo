//! Searching the web and reading pages, without an account or a key.
use super::{Access, Ctx, Scratch, Tool, clip_head, floor, opt_str, req_str};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::{StatusCode, Url, redirect};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;
use tokio::process::Command;

const MAX_BYTES: usize = 5_000_000;
const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_REDIRECTS: usize = 5;

/// Addresses that may be opened without asking, because the user gave them
/// or a search found them.
/// One that a model wrote itself could carry project contents to its host.
#[derive(Default)]
pub struct Links(Mutex<HashSet<Url>>);

impl Links {
    /// Remember every address in `text`.
    pub fn add_from(&self, text: &str) {
        let ends = |c: char| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '`');
        for word in text.split(ends) {
            let Some(start) = word.find("http://").or_else(|| word.find("https://")) else { continue };
            // Punctuation around an address is rarely part of it, but may be.
            let whole = &word[start..];
            let bare = whole.trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']', '\'', '*']);
            self.0.lock().unwrap().extend([whole, bare].iter().filter_map(|u| parse(u).ok()));
        }
    }

    pub(super) fn any(&self, matches: impl Fn(&Url) -> bool) -> bool {
        self.0.lock().unwrap().iter().any(matches)
    }
}

/// The fragment never reaches the server, so it is dropped.
pub(super) fn parse(url: &str) -> Result<Url> {
    let mut url = Url::parse(url.trim()).context("`url` must be a full address, such as https://example.com/page")?;
    if !matches!(url.scheme(), "http" | "https") {
        bail!("only http and https addresses can be opened");
    }
    url.set_fragment(None);
    Ok(url)
}

/// Whether a redirect stays on the site that was approved.
fn same_site(a: &Url, b: &Url) -> bool {
    let host = |u: &Url| u.host_str().map(|h| h.trim_start_matches("www.").to_string());
    // An upgrade to https is fine, a downgrade is not.
    host(a) == host(b) && a.port() == b.port() && (a.scheme() == b.scheme() || b.scheme() == "https")
}

fn client() -> Result<reqwest::Client> {
    let policy = redirect::Policy::custom(|next| {
        let stays = next.previous().last().is_some_and(|from| same_site(from, next.url()));
        if stays && next.previous().len() <= MAX_REDIRECTS { next.follow() } else { next.stop() }
    });
    let agent = concat!("xo/", env!("CARGO_PKG_VERSION"));
    Ok(reqwest::Client::builder().redirect(policy).timeout(TIMEOUT).user_agent(agent).build()?)
}

async fn download(resp: reqwest::Response) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(&chunk?);
        if body.len() > MAX_BYTES {
            bail!("the page is larger than {} MB", MAX_BYTES / 1_000_000);
        }
    }
    Ok(body)
}

/// HTML as text. On a thread of its own, because large pages are slow and a
/// panic in the parser ends there.
async fn plain(html: Vec<u8>) -> Result<String> {
    tokio::task::spawn_blocking(move || html2text::from_read(&html[..], 100)).await?.context("unreadable HTML")
}

/// Pages with less text than this, in bytes, are tried again in a browser.
const NEARLY_EMPTY: usize = 200;

/// An installed browser that can run without a window.
fn browser() -> Option<PathBuf> {
    let apps = ["Google Chrome", "Chromium", "Brave Browser", "Microsoft Edge"];
    let apps = apps.iter().map(|a| PathBuf::from(format!("/Applications/{a}.app/Contents/MacOS/{a}")));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let names = ["google-chrome", "chromium", "chromium-browser"];
    let commands = std::env::split_paths(&path).flat_map(|d| names.map(|n| d.join(n))).collect::<Vec<_>>();
    apps.chain(commands).find(|p| p.is_file())
}

/// Run the page's scripts and return the resulting HTML. The browser gets an
/// empty profile, so it has none of the user's logins or history.
async fn render(browser: &PathBuf, url: &Url) -> Result<Vec<u8>> {
    let id = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
    let profile = Scratch(std::env::temp_dir().join(format!("xo-browser-{}-{id}", std::process::id())));
    let mut cmd = Command::new(browser);
    cmd.args(["--headless=new", "--disable-gpu", "--no-first-run", "--virtual-time-budget=5000", "--dump-dom"])
        .arg(format!("--user-data-dir={}", profile.0.display()))
        .arg(url.as_str())
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    crate::config::hide_keys(&mut cmd);
    let out = tokio::time::timeout(TIMEOUT, cmd.output()).await.context("the page took too long to load")??;
    Ok(out.stdout)
}

/// Keenable answers without a key, up to an hourly limit per IP address.
const SEARCH_URL: &str = "https://api.keenable.ai/v1/search/public";
/// Bytes of each excerpt to keep. Whole ones add up to thousands of tokens,
/// and the agent can open the pages that matter.
const MAX_EXCERPT: usize = 500;

pub struct WebSearch;

struct Hit {
    title: String,
    url: Url,
    excerpt: String,
}

fn parse_hits(reply: &Value) -> Vec<Hit> {
    let line = |v: &Value| v.as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    let results = reply["results"].as_array().into_iter().flatten();
    let hit = |r: &Value| {
        let mut excerpt = line(&r["snippet"]);
        if excerpt.len() > MAX_EXCERPT {
            excerpt.truncate(floor(&excerpt, MAX_EXCERPT));
            excerpt.push('…');
        }
        Some(Hit { title: line(&r["title"]), url: parse(r["url"].as_str()?).ok()?, excerpt })
    };
    results.filter_map(hit).collect()
}

/// What to tell the agent when a search is refused.
fn refusal(status: StatusCode, retry_after: Option<&str>) -> String {
    match (status, retry_after) {
        (StatusCode::TOO_MANY_REQUESTS, Some(s)) => {
            format!("the search limit is used up for the next {s} seconds; go on without searching")
        }
        (StatusCode::TOO_MANY_REQUESTS, None) => "the search limit is used up; go on without searching".into(),
        _ => format!("the search service answered {status}; go on without searching"),
    }
}

#[async_trait]
impl Tool for WebSearch {
    fn name(&self) -> &'static str {
        "web_search"
    }
    fn description(&self) -> &'static str {
        "Search the web. Returns titles, addresses and short excerpts; open the useful ones with web_fetch. \
         The query is public, so leave out private code and names."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "query": {"type": "string"},
                "site": {"type": "string", "description": "Only results from this site, e.g. github.com for code examples"},
            }),
            &["query"],
        )
    }
    fn read_only(&self) -> bool {
        true
    }
    fn access(&self, args: &Value, _: &Ctx) -> Result<Access> {
        let query = req_str(args, "query")?.trim();
        if query.is_empty() || query.len() > 500 {
            bail!("`query` must have 1 to 500 characters");
        }
        Ok(Access::Ask { key: "web_search".into(), preview: format!("search the web (keenable.ai) for: {query}") })
    }

    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let query = req_str(args, "query")?.trim();
        let mut body = json!({"query": query});
        if let Some(site) = opt_str(args, "site") {
            body["site"] = json!(site);
        }
        // The service requires the name of the application.
        let req = client()?.post(SEARCH_URL).header("X-Keenable-Title", "xo").json(&body);
        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            bail!(refusal(status, resp.headers().get("retry-after").and_then(|v| v.to_str().ok())));
        }
        let hits = parse_hits(&serde_json::from_slice(&download(resp).await?)?);
        if hits.is_empty() {
            return Ok("No results.".into());
        }
        let list: Vec<_> = hits.iter().map(|h| format!("{}\n{}\n{}", h.title, h.url, h.excerpt)).collect();
        ctx.links.0.lock().unwrap().extend(hits.into_iter().map(|h| h.url));
        Ok(clip_head(&list.join("\n\n"), ctx.max_output))
    }
}

pub struct WebFetch;

#[async_trait]
impl Tool for WebFetch {
    fn name(&self) -> &'static str {
        "web_fetch"
    }
    fn description(&self) -> &'static str {
        "Open a web page and return it as plain text. Of a long page, you get the parts that fit your question."
    }
    fn params(&self) -> (Value, &'static [&'static str]) {
        (
            json!({
                "url": {"type": "string", "description": "Full address, starting with https://"},
                "question": {"type": "string", "description": "What you want to know from the page"},
            }),
            &["url"],
        )
    }
    fn read_only(&self) -> bool {
        true
    }
    fn access(&self, args: &Value, ctx: &Ctx) -> Result<Access> {
        let url = parse(req_str(args, "url")?)?;
        if ctx.links.any(|l| *l == url) {
            return Ok(Access::Free);
        }
        let host = url.host_str().unwrap_or_default();
        Ok(Access::Ask { key: format!("web_fetch:{host}"), preview: format!("open {url}") })
    }

    async fn run(&self, args: &Value, ctx: &Ctx) -> Result<String> {
        let url = parse(req_str(args, "url")?)?;
        let resp = client()?.get(url).send().await?;
        let status = resp.status();
        if status.is_redirection() {
            let to = resp.headers().get("location").and_then(|l| l.to_str().ok()).unwrap_or("nowhere");
            let to = resp.url().join(to).map_or(to.to_string(), |u| u.to_string());
            return Ok(format!("The page redirects to another site: {to}\nOpen that address if you need it."));
        }
        if !status.is_success() {
            bail!("{} answered {status}", resp.url());
        }
        let kind = resp.headers().get("content-type").and_then(|t| t.to_str().ok()).unwrap_or("text/plain");
        let kind = kind.to_lowercase();
        if !["text/", "json", "xml", "javascript", "yaml", "toml"].iter().any(|t| kind.contains(t)) {
            bail!("this is {kind}, not a text page");
        }
        let url = resp.url().clone();
        let body = download(resp).await?;
        let text = if kind.contains("html") {
            let scripted = body.windows(7).any(|w| w.eq_ignore_ascii_case(b"<script"));
            let text = plain(body).await?;
            // Some pages are empty until their scripts have run.
            match browser().filter(|_| scripted && text.trim().len() < NEARLY_EMPTY) {
                // The browser may fail or see even less; then the first text stands.
                Some(b) => match render(&b, &url).await {
                    Ok(html) => plain(html).await.ok().filter(|t| t.trim().len() > text.trim().len()).unwrap_or(text),
                    Err(_) => text,
                },
                None => text,
            }
        } else {
            String::from_utf8_lossy(&body).into_owned()
        };
        let text = text.trim();
        if text.is_empty() {
            return Ok(
                "The page has no text. If it needs JavaScript, installing Chrome or Chromium lets xo read it.".into()
            );
        }
        if text.len() <= ctx.max_output {
            return Ok(text.into());
        }
        let file = ctx.spill(text)?;
        let note = format!("\n[the full page is in {}; use grep or read on it]", file.display());
        let room = ctx.max_output.saturating_sub(note.len() + 80);
        let Some(question) = opt_str(args, "question").filter(|q| !q.trim().is_empty()) else {
            return Ok(clip_head(text, room) + &note);
        };
        let (text, question) = (text.to_string(), question.to_string());
        let parts = tokio::task::spawn_blocking(move || fitting(&text, &question, room)).await?;
        Ok(format!("[Only the parts of this long page that fit your question]\n{parts}{note}"))
    }
}

/// Bytes of a part of a page. The model that compares them reads about twice as much at once.
const PART: usize = 600;
/// Parts that are compared by meaning. Of longer pages, those that share the most words with the question.
const MAX_PARTS: usize = 400;

/// The start of `text` and the parts closest to `question`, in their order, at most `max` bytes.
fn fitting(text: &str, question: &str, max: usize) -> String {
    const GAP: &str = "\n[...]\n";
    let parts = crate::memory::pieces(text, PART);
    let mut places: Vec<usize> = (0..parts.len()).collect();
    if parts.len() > MAX_PARTS {
        let words: Vec<_> = question.split_whitespace().filter(|w| w.len() > 3).map(str::to_lowercase).collect();
        let shared = |i: &usize| {
            let part = parts[*i].to_lowercase();
            words.iter().filter(|w| part.contains(*w)).count()
        };
        places.sort_by_cached_key(|i| std::cmp::Reverse(shared(i)));
        places.truncate(MAX_PARTS);
    }
    let texts: Vec<_> = places.iter().map(|i| parts[*i]).collect();
    let closest = crate::embed::closest(question, &texts, texts.len());
    let (mut chosen, mut room) = (std::collections::BTreeSet::new(), max);
    // The start says what the page is.
    for i in std::iter::once(0).chain(closest.into_iter().map(|(i, _)| places[i])) {
        let size = parts[i].len() + GAP.len();
        if chosen.contains(&i) {
            continue;
        }
        if size > room {
            break;
        }
        room -= size;
        chosen.insert(i);
    }
    let mut out = String::new();
    let mut next = 0;
    for i in chosen {
        if i > next {
            out += GAP;
        }
        out += parts[i];
        next = i + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::test_ctx;
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Serve the given raw responses, one per connection.
    async fn serve(responses: Vec<String>) -> String {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", server.local_addr().unwrap());
        tokio::spawn(async move {
            for r in responses {
                let (mut s, _) = server.accept().await.unwrap();
                let _ = s.read(&mut [0; 4096]).await;
                s.write_all(r.as_bytes()).await.unwrap();
            }
        });
        address
    }

    fn page(kind: &str, body: &str) -> String {
        let len = body.len();
        format!("HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{body}")
    }

    fn redirect(to: &str) -> String {
        format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    }

    #[test]
    fn only_addresses_from_the_user_are_free() {
        let (_d, ctx) = test_ctx();
        ctx.links.add_from("see (https://a.example/docs#intro), and `http://localhost:3000/x?y=1`.");
        let ask = |u: &str| match WebFetch.access(&json!({"url": u}), &ctx).unwrap() {
            Access::Free => None,
            Access::Ask { key, .. } => Some(key),
        };
        assert_eq!(ask("https://a.example/docs"), None);
        assert_eq!(ask("http://localhost:3000/x?y=1"), None);
        assert_eq!(ask("https://a.example/docs?q=secret").as_deref(), Some("web_fetch:a.example"));
        assert_eq!(ask("https://b.example/").as_deref(), Some("web_fetch:b.example"));
        assert!(WebFetch.access(&json!({"url": "file:///etc/passwd"}), &ctx).is_err());
    }

    #[test]
    fn reads_search_results() {
        let long = "é ".repeat(1000);
        let hits = parse_hits(&json!({"results": [
            {"title": "A", "url": "https://a.example/x?y=1", "snippet": "two\n lines"},
            {"title": "no address"},
            {"url": "javascript:alert(1)"},
            {"title": "B", "url": "https://b.example/", "snippet": long},
        ]}));
        assert_eq!(hits.len(), 2);
        assert_eq!((hits[0].url.as_str(), hits[0].excerpt.as_str()), ("https://a.example/x?y=1", "two lines"));
        assert!(hits[1].excerpt.len() <= MAX_EXCERPT + '…'.len_utf8());
        assert!(parse_hits(&json!({"error": "x"})).is_empty());
        assert!(refusal(StatusCode::TOO_MANY_REQUESTS, Some("90")).contains("90 seconds"));
    }

    // These use the internet and an installed browser: `cargo test -- --ignored`.

    #[tokio::test]
    #[ignore]
    async fn searches_for_real() {
        let (_d, ctx) = test_ctx();
        let found = WebSearch.run(&json!({"query": "tokio rust releases", "site": "github.com"}), &ctx).await.unwrap();
        println!("{} bytes\n{found}", found.len());
        let first = found.lines().nth(1).unwrap();
        assert!(first.starts_with("https://github.com/"));
        assert!(matches!(WebFetch.access(&json!({"url": first}), &ctx).unwrap(), Access::Free));
    }

    #[tokio::test]
    #[ignore]
    async fn reads_a_real_page() {
        let (_d, ctx) = test_ctx();
        let url = "https://doc.rust-lang.org/book/ch01-01-installation.html";
        let text = WebFetch.run(&json!({"url": url}), &ctx).await.unwrap();
        assert!(text.contains("rustup"), "{text}");
    }

    #[tokio::test]
    #[ignore]
    async fn runs_scripts_in_a_browser() {
        let (_d, ctx) = test_ctx();
        let script = "<body><script>document.body.innerText = 'made by ' + 'a script'</script>";
        let url = serve(vec![page("text/html", script); 3]).await;
        let text = WebFetch.run(&json!({"url": url}), &ctx).await.unwrap();
        assert!(text.contains("made by a script"), "{text}");
    }

    #[tokio::test]
    async fn returns_text_without_markup() {
        let (_d, ctx) = test_ctx();
        let html = "<html><head><style>x{}</style><script>evil()</script></head><body><h1>Hi</h1><p>a &amp; b</p>";
        // Enough text not to be tried again in a browser.
        let html = format!("{html}<p>{}</p>", "word ".repeat(50));
        let url = serve(vec![redirect("/next"), page("text/html; charset=utf-8", &html)]).await;
        let text = WebFetch.run(&json!({"url": url}), &ctx).await.unwrap();
        assert!(text.contains("Hi") && text.contains("a & b"), "{text}");
        assert!(!text.contains("evil") && !text.contains('<'), "{text}");
    }

    #[tokio::test]
    async fn leaves_the_site_only_with_a_new_call() {
        let (_d, ctx) = test_ctx();
        let url = serve(vec![redirect("https://other.example/x")]).await;
        let text = WebFetch.run(&json!({"url": url}), &ctx).await.unwrap();
        assert!(text.contains("redirects to another site: https://other.example/x"));
        let url = serve(vec![page("image/png", "x")]).await;
        assert!(WebFetch.run(&json!({"url": url}), &ctx).await.is_err());
    }

    #[test]
    fn long_pages_are_reduced_to_what_fits() {
        let filler =
            |n: usize| format!("Paragraph {n} is about the weather in the mountains and the snow there.\n").repeat(9);
        let mut paragraphs: Vec<_> = (0..500).map(filler).collect();
        paragraphs[0] = "The manual of the coffee machine.\n".into();
        paragraphs[300] = "To clean the milk system, press both buttons for five seconds.\n".into();
        for n in [320, 500] {
            let text = fitting(&paragraphs[..n].concat(), "how do I clean the machine?", 3000);
            assert!(text.contains("press both buttons") && text.starts_with("The manual"), "{text}");
            assert!(text.len() <= 3000 && text.contains("[...]"), "{}", text.len());
        }
    }

    #[tokio::test]
    async fn long_pages_are_saved_in_full() {
        let (d, mut ctx) = test_ctx();
        ctx.spill = d.path().join("spill");
        let body = "word ".repeat(10_000);
        let url = serve(vec![page("text/plain", &body)]).await;
        let text = WebFetch.run(&json!({"url": url, "question": "what is it?"}), &ctx).await.unwrap();
        assert!(text.len() <= ctx.max_output, "{}", text.len());
        let file = std::fs::read_dir(&ctx.spill).unwrap().next().unwrap().unwrap().path();
        assert!(text.contains(file.to_str().unwrap()));
        assert_eq!(std::fs::read_to_string(file).unwrap(), body.trim());
    }
}
