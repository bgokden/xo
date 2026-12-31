# xo: your second-in-command for code

**xo** is a coding agent optimized for open-weight models, with deterministic orchestration and independent verification.

You give the orders; it organizes the work, checks it and reports back. One worker does most jobs. Others join only when parts of the work can be done at the same time, and you can keep talking while they work.

It is one Rust binary, with [Ollama](https://ollama.com) by default. Big open-weight models work the same way, on your own server or a hosted one, and so does any other model behind an OpenAI-compatible server.

```sh
brew install bgokden/tap/xo     # macOS and Linux; builds in a few minutes
ollama pull qwen3:8b

xo                              # interactive, in the current directory
xo "why does the build fail?"   # start with a prompt
xo -p "summarize src/" > out    # one-shot; only the answer goes to stdout
git diff | xo -p "review this"
xo -c                           # continue the last session here
```

Without Homebrew, install it with Rust: `cargo install --git https://github.com/bgokden/xo --locked`.

Without a configured model, xo picks the largest installed one that supports tools and fits in half of your RAM. The roles need a capable model. On small tasks (fixing a bug, adding a function, renaming across files), the local `qwen2.5:7b` got 9 of 18 right with an early version, and the hosted GPT-6 Luna 18 of 18. Larger local models have not been tested yet.

## How it works

**Optimized for open-weight models.** Smaller models lose track, forget instructions and sometimes report work that they have not done. Short instructions, few tools and a rolling summary leave room for your code in a small context. Decisions are short questions with a fixed set of answers, and your own words reach every worker unchanged.

**Deterministic orchestration.** Models propose the steps and write the code. The rules around them are ordinary code: which steps can run at the same time, who may change a file, how often something is tried, and when a step counts as done. Earlier states are kept for `/undo`.

**Independent verification.** xo lists the changed files and the commands from what really happened, not from a worker's report, and runs the checks of a plan itself. Then an agent that did not do the work compares the changes with your request. This catches a lot, but not everything, so look at the changes yourself too.

[docs/DESIGN.md](docs/DESIGN.md) has the details.

## Limits

xo is an early version. Before you rely on it:

- **An approved command runs with all your rights.** Approving `python3 build.py` with "always" allows that script with any arguments, also after it has changed. With `--auto`, it tries the sandbox first and leaves it only if it is blocked there.
- **The sandbox needs macOS, or bubblewrap on Linux** (`/usr/bin/bwrap`, and a system that lets users create namespaces). Without it, or in a project without `.git`, commands ask first, and `--auto` does not change that. Windows is not supported.
- **Hosted models see your files.** With a hosted backend, the conversation goes there, including the contents of files that were read.
- **More agents are not always better.** In our last comparison, on six small tasks with GPT-6 Luna, one agent on its own (`--solo`) got 16 of 18 runs right, and the team 14 of 18. That is too few runs to rank them, but it shows no benefit on small tasks.
- **The name is taken elsewhere.** The JavaScript linter `xo` installs a command with the same name. If you have it, the first one in your `PATH` runs.

## While it works

The chat is on the left, the plan on the right. Workers report in the plan, not in the chat.

| Key | |
| --- | --- |
| Tab, Shift-Tab | Look inside the steps: what a worker read, changed and ran |
| Esc | Back to the plan |
| Ctrl-O | Watch the file that an agent changed last |
| Ctrl-P | Show or hide the plan. Below 100 columns it is one line until you do |
| Page Up, Page Down, mouse wheel | Scroll |
| Alt-Enter | Start a new line |
| Ctrl-Y | Copy the last reply. To select text with the mouse, hold Option (macOS) or Shift |

`/open readme` shows a file beside the chat, with Markdown rendered. Part of the name is enough, and Tab completes it. While an agent changes the file, the new lines are marked and come into view.

Colors are chosen for a dark or a light background if the terminal supports 24-bit color (`COLORTERM`), and are the terminal's own otherwise. `NO_COLOR` turns them off.

```text
› add rate limiting to the API          just talk; ask how it is going, change your mind
› /plan move the config to TOML         plan first, start nothing until /go
› /plan   /go   /stop   /drop           show, start, stop or discard the plan
› /undo   /redo                         take back what the last request changed, or bring it back
› /find why did we choose rustls        earlier sessions in which something like that was said
› /resume 2                             continue one of them
› /notes                                what xo remembers about this project
```

When a step needs permission, it says what it wants to do. Press `1` for yes, `2` for always (for the action shown) or `3` for no; no Enter needed. To say why not, type `n <what to do instead>`. Anything else you type is still chat, and once you have started a message, digits are part of it. `/help` lists all commands.

## Tools

| Tool | What it does | Asks first |
| --- | --- | --- |
| `read` `ls` `find` `grep` | Look around; `find` and `grep` run in-process and respect `.gitignore` | Outside the project only |
| `git` | status, diff, log, show, blame | No (read-only) |
| `web_search` | Searches with [Keenable](https://keenable.ai); no key or account. It logs queries with your IP address | Yes |
| `web_fetch` | Opens a page as plain text; of a long one, the parts that fit the question. Uses an installed Chrome or Chromium if the page needs JavaScript | Unless you or a search gave the address |
| `git_clone` | Downloads a public repository to learn from, into `~/.local/share/xo/repos`. Nothing in it runs; copies are deleted after a week | Unless you or a search gave the address |
| `write` `edit` | Change files, with a diff preview | Yes |
| `bash` | Every other command line program, such as `cargo`, `brew` or `gh` | Yes |

Without a terminal, anything that needs approval is refused unless it is in `auto_approve` or you pass `--yolo`. An approved command runs with your full permissions.

`--auto`, or `/auto` while it runs, asks much less. Files in the project change without asking, and commands run in a sandbox: they can only change the project and temporary files, cannot use the internet, and cannot read most of your home folder. If a command fails because of that, such as `npm install`, xo asks whether to run it again without the sandbox. They can still delete files in the project; `/undo` brings those back, except files that git ignores and files over 10 MB. Where there is no sandbox (see the limits above), commands still ask.

## Configuration

`~/.config/xo/config.toml`. Everything is optional; these are the defaults:

```toml
backend = "ollama"
# model = "qwen2.5:14b"
num_ctx = 32768          # context size requested from local models
hosted_ctx = 128000      # upper limit for hosted models
think = true             # for models that support it
max_steps = 60           # model calls per turn of the interface agent and manager
# max_workers = 4        # steps at once; default 1 for a local server, 4 for hosted
auto_approve = []        # e.g. ["edit", "write", "bash:cargo", "bash:brew info"]
disabled_tools = []
notes = true             # remember decisions between sessions

[memory]                 # see "Memory" in docs/DESIGN.md
window = 12000           # tokens of recent conversation kept word for word
keep_last = 4            # messages always kept, even if larger than the window
summary = 2000           # tokens for the running summary
```

`/memory` shows these limits; `/memory window 8000` changes one for the session.

### Other backends

Any OpenAI-compatible server, or another Ollama, is a config entry. Keys come from the environment.

```toml
[backends.lmstudio]
kind = "openai"
url = "http://localhost:1234/v1"

[backends.openrouter]
kind = "openai"
url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[backends.openai]
kind = "openai"
url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
extra = { reasoning_effort = "none" }   # added to every request; GPT-6 needs this one to use tools
```

Use one with `xo -b openrouter -m <model>`. OpenAI has been tested with GPT-5.4 nano and GPT-6 Luna, other hosted services not yet.

### Checks

Steps can have a check, a command that has to succeed before the step counts as done. If it fails, a new worker gets the output and tries again, up to three rounds. You do not have to set anything up; just say it: "fix the parser and keep going until `cargo test` passes".

JSON and TOML files are checked after every change. For other files, give a command that fails when the file is broken:

```toml
[check]
py = "python3 -m py_compile {file}"
sh = "bash -n {file}"
```

These commands run without asking, for up to 10 seconds. Use ones that look at a single file and are fast.

### Models for each role

```toml
[models]
main      = ["openrouter/<strong>", "ollama/qwen2.5:14b"]   # tried in order
interface = "openrouter/<fast>"
light     = "ollama/qwen2.5:14b"                            # small steps, first
reviewer  = "openrouter/<strong>"                           # compares finished work with your words
```

The other roles are `manager`, `worker` and `summary`. Without an entry, `light` and `reviewer` use `worker`, and the others use `main`. xo asks before it falls back to a hosted service you did not put first. See [the design](docs/DESIGN.md#models).

## Instructions

`AGENTS.md` (or `CLAUDE.md`) is read from `~/.config/xo` and from each directory between the repository root and the current one.

## Development

```sh
cargo test && cargo clippy --all-targets && cargo fmt --check
```

[docs/DESIGN.md](docs/DESIGN.md) explains the architecture and the reasons behind it. The first build downloads the 91 MB model for search by meaning into `target/`; to build without internet, set `XO_MODEL_DIR` to a folder that has it. `Formula/xo.rb` is a template for a Homebrew tap; after pushing a `vX.Y.Z` tag, `scripts/release-formula OWNER X.Y.Z` prints the finished formula.

## License

[MIT](LICENSE). The built program also contains a language model under the Apache License 2.0, see [NOTICE.md](NOTICE.md).
