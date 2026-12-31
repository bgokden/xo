# Design

xo is a small team in one process. You talk to an **interface agent**, which passes work to a **manager**, which keeps a plan that **workers** carry out. All of them run the same loop: send the conversation to a model, run the tools it asks for, append the results, repeat until it stops asking. They differ only in their instructions and tools.

## Modules

| Module | Responsibility |
| --- | --- |
| `main` | Command line, wiring, one-shot runs |
| `repl` | Reading input, slash commands |
| `ui` | What agents show and ask; prints lines when there is no window |
| `window` | The full-screen interface: drawing, keys, scrolling |
| `text`, `theme`, `input` | Wrapping, Markdown and code; colors; the line being typed and its history |
| `team` | Interface agent, manager and scheduling. In `team/`: how a step is worked on (`work`), the second look and notes (`review`), and the tools they use to talk to each other (`talk`) |
| `plan` | The graph of steps and which may run together; no I/O |
| `history` | The project before and after each request, to show changes and undo them |
| `embed` | How similar two texts are, with a built-in model |
| `notes` | Decisions, wishes and findings that outlast a session |
| `recall` | Finding what was said earlier |
| `snapshot` | What the files looked like at one moment, to notice changes |
| `mail` | Messages between agents, and knowing when everyone is idle |
| `agent` | The loop, permissions, recovery |
| `memory` | Rolling summary and window; no I/O |
| `models`, `target` | Which model does which job, on which backend |
| `provider/` | Wire protocols, behind the `Provider` trait |
| `tools/` | Built-in tools, behind the `Tool` trait |
| `session`, `prompt`, `config`, `types` | Transcripts, instructions, settings, shared types |

Tests run the whole team against scripted models, without a network or a terminal.

## Team

```text
you ⇄ interface agent ──request──→ manager ──edits──→ plan ──starts──→ workers
              ↑                    ↑     │                               │
              └──result, question──│─────┘                               │
                                   └──failed, finished, question─────────┘
```

| | Does | Cannot |
| --- | --- | --- |
| Interface agent | Talks to you, clarifies, answers quick questions, passes work on | Change files or the plan |
| Manager | Plans, revises, handles failures, checks the outcome | Change files, or talk to you directly |
| Worker | One step, in a fresh context | Change the plan |

**The team grows with the work.** A new request goes to one worker, with your exact words and no plan. That is all most requests need. More workers come when there is a reason:

| The one worker | What happens |
| --- | --- |
| Finishes | Its report goes to the interface agent. The manager is never called |
| Finds several large parts that can be done at the same time | It changes nothing, starts its report with `SPLIT` and lists them. The manager plans from that, and one worker starts for each step that is ready, up to `max_workers` |
| Fails, asks something, or you change your mind meanwhile | The manager takes over, and is told the request first |

`/plan` skips this and has the manager plan at once. The worker decides about splitting because it is the first one to see the code. The reason is a measurement with 6 small tasks, 3 tries each. Averages per task:

| | One agent (`--solo`) | One worker first | Always a plan |
| --- | --- | --- | --- |
| GPT-6 Luna, no reasoning | 6 s, 8,600 tokens | 8 s, 15,400 tokens | 12 s, 19,400 tokens |
| GPT-5.4 nano | 6 s, 9,300 tokens | not measured | 21 s, 43,200 tokens |

Every Luna run was correct. With nano, planning overwrote a file of the user in 1 of 18 runs. Splitting has not paid off yet. On a job in 28 separate files, with four workers because the user asked for them, GPT-6 Luna took 161 s and 686,000 tokens. One agent took 56 s and 220,000 (3 runs each, all correct). On its own, it never chose to split.

 A request that one worker handles has no `check`. The questions about tests below still apply, and there is a second look.

**A second look.** A worker that misunderstood something writes tests with the same misunderstanding, sees them pass and reports success. So when a request has been handled and files have changed, one more request, with an empty memory, compares the changes with your exact words. It answers with a list of real mistakes, as structured output. If there are any, they are worked on once: what is right gets fixed, and the report explains what is not.

- The changes come from the hidden git repository described under *Undo*, so the reviewer also sees changes made by commands, and it works in projects without git.
- It has no tools, so that the model can think. GPT-6 accepts tools only with `reasoning_effort = "none"`, and `xo` leaves that field out here. On two known mistakes, GPT-6 Luna found 9 of 10 this way. As an agent with tools and without reasoning, it found 1 of 6.
- It can have a model of its own, `reviewer`. If that cannot be reached, the worker's model does it.
- There is one look, not a loop. The reviewer can be wrong too, and two models could argue forever.
- With one worker, that worker makes the corrections, since it knows the code. In a plan, the look comes before the last step counts as done, covers all changes since the request, and adds a step `corrections`. Checks that passed before then run again.

**You can always talk.** Each agent is its own task and they only exchange messages. A message that arrives while an agent works is read before its next model call.

**Your words survive.** The interface agent passes on its interpretation, but your exact words are attached by code, not by the model, and are shown to each worker as context. They are saved with the plan, so a plan that is resumed later has them too. Ctrl-C takes back what was not passed on yet.

**Nothing gets lost between agents.** A small model may write "I will tell the manager" and stop. So when a turn ends and the user's message was not passed on, the interface agent has to choose, as structured output, between `pass_on`, `wait_for_user` and `answered`; code then does it. In the same way, a manager that leaves a request without a plan chooses between `make_plan`, `wait_for_user` and `nothing_to_do`. This costs one short request, and only when the tool was not called. Without a usable answer the work goes ahead. `xo -p` fails if a request was left open.

**Models decide, code executes.** Starting steps, limits, file ownership and knowing when work is finished are plain code. The manager is only called when there is something to decide: a message, a failed step, a question from a worker, or no step left running. A step that succeeds while others run costs no manager call.

**Approvals bypass the models.** A worker's request goes to you as it is, and only your answer counts. One is shown at a time, while other workers carry on. The keys `1` (yes), `2` (always) and `3` (no) answer it at once if the prompt is empty. Digits, because a message often begins with y, n or a. Typing `y`, `a`, `n` or `n <reason>` and Enter works too; anything else is chat. An answer within 0.7 seconds of a request appearing is ignored, since it was probably meant for something else.

**A worker's word is not enough.** Code looks at what its tools did:

| The worker reports success, but | What happens |
| --- | --- |
| It changed files and its last command failed | It is sent back, up to twice; then the step fails |
| All its edits failed and nothing changed | It is sent back, up to twice; then the step fails |
| A file it changed is broken | It is sent back, up to twice; then the step fails |
| It changed files and ran nothing afterwards | It is reminded once to check them |
| It changed nothing and its last command failed | It is asked once whether that was the point, as when confirming a bug |

**A step can have a check**, a command that decides whether it is done. Then the questions about tests above are not needed, and the step is a loop:

```text
worker ──report──→ check ──passed──→ done
  ↑                  │
  └──failed: output──┘   at most 3 rounds, then the manager decides
```

- xo runs the check, not the worker, so a report cannot claim that it passed. It needs approval like any other command.
- Every round has a new worker with an empty memory. It gets the output of the check and the last report. After the first round, a small step no longer goes to the `light` model.
- It ends early when the check fails the same way twice (apart from numbers, which are often times), when the check itself cannot run, or when the worker says it failed. The manager then gets the output and can change the step or its check.
- If the user does not approve the check, the step counts as done but **not checked**. The plan, the manager and the end of `xo -p` all say so.
- The plan stays a graph without cycles: the loop is inside a step. There is one setting per step, the command, and nothing else to manage. Going back to an earlier step is left to the manager, because it means that the plan was wrong.

A check is only as good as its command. One that always succeeds proves nothing.

**A check that passed can be out of date.** When it passes, xo remembers the size and time of every file that git does not ignore (`snapshot`). Once all steps are done, it compares them with the files as they are now. If anything is different, whoever changed it, the check runs again before the user is told that the work is done:

- If it passes, no model is asked anything. Several steps with the same check run it once.
- If it fails, a worker gets the output and the names of the files that changed. It repairs accidents. A change that was made on purpose is not undone; the manager decides.
- A check may change files itself. So each one runs again at most once until a worker has done something new.
- Files you change *while* a check runs are not noticed. No other step can do that, because a step with a check runs alone.

**What happened meanwhile counts too.** Before a step counts as done, `xo` compares it with two things, at most twice:

- **New words of the user.** They go to the running worker, which corrects its own part. The manager gets them too and plans the rest.
- **Files that the worker has read and that have changed since.** It reads them again and corrects its work. A step with a shell runs alone, so there the changes are most likely its own and are ignored. `write` refuses to replace such a file in any case, and `edit` only applies where the old text still is.

**Running out of steps is worse than failing.** Such an attempt is slow and expensive, and the next one builds on what it left half done. In a test with a hard bug, up to ten in a row ended with less working than before, at ten times the price of a single agent. So the worker first writes down what it tried and learned. After the second such attempt in a row, `xo` puts the files back to how the last successful step left them, or to how they were before the request, and the next attempt starts from there with these reports. After the third, you decide. If other steps are running, the files stay as they are.

**Describing work is not doing it.** Small models sometimes end with "the following changes are required". If a worker that may change files changed none, xo asks it one short question with a fixed choice: is something still to do? If so, it is sent back, at most twice, and then the step fails. Nobody is asked when the hidden history shows that its commands changed something. A check does not replace this, because tests that passed before also pass when nothing was done.

**Failed attempts are limited** to 10 for each request: rounds, failed steps and failed repairs together, however often the manager changes the plan. Then nothing new starts, and you decide: `/go` or a new message continues with a fresh limit.

Code adds to the report which files the worker changed, which commands really ran and whether they succeeded, and the output of a failed last command. So a claim such as "all tests pass" can be compared with the record. The manager and the interface agent are told to mention no other tests. Files changed through `bash` are only noticed when one worker does the whole request.

**Workers forget.** Each step starts with an empty memory, so that requests stay small and steps do not confuse each other. A worker gets the user's words, its task and the reports of the steps it depends on. When a failed step is tried again, it also gets the report of the failed attempt.

Letting a worker keep its memory and go on with a related step was built, measured and removed. With GPT-6 Luna, always planning, averages per run:

| | Memory kept | New worker |
| --- | --- | --- |
| Chain of four steps, 5 runs each | 135 s, $0.039 | 109 s, $0.031 |
| Four workers, 3 runs each | 137 s, $0.098 | 154 s, $0.058 |

All results were correct. Workers read almost as many files again (34 instead of 36 in a chain), while each request grew by a third. The report of a step already says what the next one needs. The costs do not count discounts for cached input, and the runs varied a lot. A model that makes better use of its memory would be a reason to try again.

**Questions** go from a worker to the manager, which answers or asks you. Only that worker waits, and another step may take its place meanwhile.

**Nothing is left behind.** Models forget things, so code looks for loose ends when the manager's turn is over:

| Loose end | What happens |
| --- | --- |
| A worker waits for an answer | The manager has to answer or leave it to you, as structured output. Without a usable answer, the worker is told to use its own judgment |
| A failed step holds everything up | The manager has to change the plan or tell you. If it does neither, code tells you |
| A change to the plan ignores a failed step, or adds the same task twice | It is sent back, like any other invalid plan |
| Nobody uses the result of an investigation, and you did not ask for it | It is sent back in the review. This is an opinion, so it cannot block the plan |
| A step is stopped while it asks for approval | Its request disappears and the next one is shown |
| A step waited for a file, and others changed files meanwhile | It gets their names when it continues |
| Several steps ask for the same permission | "Always" answers all of them |

**Stopping is dropping.** An agent's run can be cancelled at any point. The next run first gives every unanswered tool call an "interrupted" result, because backends reject a history without one.

**One agent instead of a team:** `xo -p --solo` runs the same loop with all tools and no plan, checks or locks. It exists to measure whether the team is worth its extra requests, and is not meant for daily use.

There is no background service: closing the terminal ends the work, and `xo -c` with `/go` resumes unfinished steps.


## Window

The chat is on the left. On the right is the plan, one of its steps, or a file. Agents never draw: they change a `View`, and `window` draws it, at most about 30 times a second. So `xo -p` and the tests need no terminal, and the window can be tested as text.

- **Workers do not write in the chat.** What they do goes to the log of their step (Tab), and the plan shows the current action. Only the interface agent, the user's decisions and problems that need attention appear in the chat.
- **The plan is a list, not a drawing of the graph.** Each waiting step names the unfinished steps it needs. A drawing stops being readable around 12 to 20 steps, where a list still works. When space runs out the list folds finished steps, then uses one line per step.
- **Requests for approval** sit above the prompt. A long one can be scrolled and says how many lines are hidden. One key answers it, but only while the prompt is empty, so a message being written cannot approve something by accident, and a request that has only just appeared ignores its first answer.
- **Below 100 columns** there is one column, and the plan folds into one line (Ctrl-P shows it). Text wraps to any width, hints give way to content, and the answers to a request get a line each. It stays usable down to about 22 columns.
- **`/open` shows a file**, with Markdown rendered. Ctrl-O shows the file that an agent changed last. When the file changes, the rendered lines are compared with the ones before, new ones are marked for ten seconds, and the first comes into view. Code blocks in files are cut at the edge instead of wrapped, because wrapping scrambles diagrams.
- **Code is colored by simple rules** (words, strings, numbers, comments), one line at a time. A real highlighter would add megabytes of grammars; the price is that comments over several lines are not recognized.
- A full-screen program has no terminal scrollback. The chat scrolls by itself, and leaving prints it to the normal screen.

## Plan

A graph of steps, a simplified agentplan without projects, claims or leases.

| Field | Purpose |
| --- | --- |
| `key`, `task` | What to do. The task must stand alone |
| `after` | Steps whose results this one needs. Results are passed on word for word |
| `read_only` | Only investigates |
| `files` | The paths it will change. It can get more while it runs |
| `check` | A command that has to succeed. Such a step runs alone, like any step that runs commands |
| `size` | `small`, `medium` or `large`: 15, 30 or 60 model calls |

A step starts as soon as its own dependencies are done; there are no waves. What it may touch decides what can run beside it:

| Step | Tools | Runs beside |
| --- | --- | --- |
| `read_only` | Read-only | Anything |
| With `files` | Also `write` and `edit` | Steps that change other paths |
| Neither | All, including `bash` | Read-only steps |

A shell command can touch any file, and tests should not see half-finished edits, so a step with `bash` never runs beside another change. A step that has to wait also holds back later changes; otherwise it might wait forever. A typical plan is parallel investigation, parallel edits, then one step that builds and tests.

**Files are locked for writing.** The plan is the lock table: a running step holds its `files`, and one with `bash` holds everything. When a worker changes a file outside its list:

- If no running step has that file, it is added to the list. No model is asked.
- If another step has it, the change is refused. The worker does what it can without it and reports. Its step then goes back to waiting, with the file on its list, and continues when the file is free. It gives up its other files meanwhile. So no step ever waits while it holds something, and two steps cannot block each other.

There are no read locks. Workers read far more files than they change, so read locks would leave little that can run in parallel. Instead, `write` refuses to replace a file that the worker has not read completely, or that changed since it did. What counts are the lines it was shown, so a long file that was cut off does not pass. `edit` does not need this, because it only applies where the old text still is.

Small files with one purpose make all this work better: fewer steps want the same file, and reading one costs less. The instructions for planning and for workers ask for them in new code, but not for splitting existing files.

Investigation can still read a file while another step changes it. Git worktrees would isolate steps fully, at the price of merging their results.

### Writing a plan

An ordinary tool call was too fragile for this: models left out a wrapper or a field and did not recover. So the `plan` tool has no arguments that matter. When the manager calls it, xo makes a separate request:

1. **Draft.** The model writes the steps as structured output. The backend enforces the shape while the model writes. If a backend rejects schemas, the shape is described in words instead.
2. **Validate.** Code checks unknown dependencies, cycles, duplicate keys and changes to steps that run or are done.
3. **Review.** For a new request, the model lists each part of the user's exact words and the step that covers it. Structure alone does not show that something was forgotten.
4. **Repeat.** Any problem goes back to the model, up to three drafts. A draft that is valid but fails the review is used in the end, since the review is only an opinion. If none is valid, the plan stays as it was and the manager gets the error.

Drafts are not stored in the conversation. After a successful change the manager's turn ends, because there is nothing to do until a step reports. Any tool can use this mechanism (`form`, `review` and `verdict` in `Tool`).

`files` is dropped from a step when no other change could run beside it. There it would gain nothing, and a wrong guess would keep the worker from the file that needs fixing.

### Changing a plan

Changes to the plan are all or nothing; cycles and unknown dependencies are rejected. Removing a step stops it if it runs, and passes its dependencies on to the steps that needed it. After three failures a step may not be tried again under the same key.

The plan is never folded into the summary. The interface agent and the manager see its current state at the end of every request, where models pay the most attention and where a change does not invalidate the cached prompt before it.

`max_workers` limits running steps: by default one with a local server and four with hosted ones. Ollama handles one request at a time unless `OLLAMA_NUM_PARALLEL` is raised: three requests took 32.9 s in sequence and 32.5 s at once on an M5. With a single local server, the interface agent also has to wait its turn.

## Memory

There is no "context is full, compact everything" event. The context is always the same shape:

```text
system prompt + tools │ rolling summary │ window: recent messages, verbatim │ plan
```

When the window grows past its token limit, its **oldest** messages are folded into the summary:

```text
messages 1 2 3        →  S(1,2) · 3
then     4 5          →  S'(S,3,4) · 5
```

Each fold sends only the old summary and the messages leaving the window, so its cost does not grow with the length of the session.

### Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `window` | 12000 tokens | Fold when recent messages exceed this |
| `keep_last` | 4 messages | Never fold these, even if they exceed `window` |
| `summary` | 2000 tokens | Size limit of the summary |

These are upper bounds. For a model with a small context, the window is at most half, and the summary an eighth, of what remains after the system prompt and tool definitions. A setting that is too large is therefore harmless.

### Rules

- **Fold down to half the window**, not just below the limit. Folding a little at every step would mean a summary call each time, and would change the start of the prompt each time, forcing the server to process it again instead of reusing its cache.
- **Skip folds that gain little.** If the messages that could leave hold less than a quarter of the window, they stay for now.
- **A tool result stays with its call.** Backends reject orphans, and models are confused by them. The newest exchange also always stays, because the model may not have read it yet.
- **The current request is kept word for word** (up to 4000 bytes) when a long tool loop pushes it out of the window. Small models lose the goal otherwise.
- **Each agent has its own memory**, and a worker's is discarded after its step.

### Nothing is too large

A message that does not fit must never end a turn. The defences, in order:

1. **Tool results** are limited to a third of the window each, and calls made in the same reply share a budget of two thirds. The result says what was cut and how to get the rest.
2. **Prompts** larger than half the window (a pasted log, a piped file) are saved to `~/.local/share/xo/spill/`. The model sees the start, the end and the path, and can use `read` or `grep` on the file without approval. These files are deleted after 30 days.
3. **Instruction files** share a quarter of the context. The most specific file gets space first.
4. **Material to summarize** that exceeds one request is folded in several passes.
5. **If summarizing fails**, a plain outline (first line of each message and its tool calls) takes the summary's place.
6. **`memory::fit`** checks every request just before it is sent. It cuts the middle out of the largest texts and then drops the oldest messages until the request leaves a quarter of the free context for the reply. It changes only what is sent, not what is stored.
7. **If the backend still says the request is too long**, it is retried at half the size, up to four times. If the request cannot get any smaller, the next model gets its turn at once.

**Replies have an end too.** A small model can repeat itself for ever: one wrote 9,645 tokens in 14 minutes before it was stopped from outside. With Ollama, a reply gets at most a quarter of the context, and with every backend it ends when its last 3,000 bytes are only repetitions. Ollama shows a tool call only when it is complete, so xo also asks for `logprobs`, which arrive token by token, and finds loops inside a call too. The model is then asked for smaller steps, up to twice. The start of the cut reply is kept, so the loop does not fill the memory.

Token counts are estimated as bytes / 3.5. After each reply the estimate is compared with the backend's real count and scaled up if it was too low, but never down. This matters most with Ollama, which can drop the start of an oversized prompt without reporting an error.

Some errors do still reach the user: no backend can be reached, or the model does not exist. Those need a person.

### Trade-offs

A fold blocks the turn for one model call; running it in the background while the user reads is a possible improvement. Summaries lose detail, so exact text may have to be read again. The full transcript stays on disk, though the model is not told about it.

## Sessions

One append-only JSONL file per session with the conversation you see, in `~/.local/share/xo/sessions/<project>/`, readable only by the user. A folder of the same name holds the manager's transcript, one per step, and the plan. Records are `message`, `fold {count, summary}` or `plan`. Loading replays them, so a fold never deletes history, and a line torn by a crash is skipped. Two projects can have the same folder name, such as `a-b` and `a/b`; the file `project` says whose folder it is, and the second project gets another name. `xo -c` continues the session that was used last.

## Models

Each role has an ordered list of `backend/model` entries, on any mix of backends:

| Role | Used for | Without a list |
| --- | --- | --- |
| `main` | Every role without its own list | `backend` and `model`, or an installed one |
| `interface` | Talking to you; should be fast | `main` |
| `manager` | Planning; should be strong | `main` |
| `worker` | Steps | `main` |
| `light` | Small steps, before `worker` | `worker` |
| `reviewer` | The second look; a stronger model than `worker` makes sense, since it is one request | `worker` |
| `summary` | Folding old messages | The agent's own model |

- **Fallback.** If a backend fails, the next entry is tried; each once per run, so this ends. The following run starts at the top again. With nothing left, temporary errors (rate limits, overload, a lost connection) are retried three times with growing pauses.
- **Light models hand over.** Small steps go to `light` first. After three failed tool calls in a row, the same call three times, or an empty reply, `worker` continues with the same context. This evidence is better than guessing from the request, so there is no classifier; the manager's `size` is the only guess.
- **Consent.** Using a hosted backend sends it the conversation, including file contents. The first entry of each list is your deliberate choice and is used directly. xo asks once per session before falling back to any other hosted backend (`send:<backend>`). Servers on this machine or a private network count as local; Ollama's `-cloud` models do not.
- **Laziness.** Backends are contacted when first needed, so one that is down does not stop the others.

## Undo

`/undo` gives the files that a request changed the contents they had before it, and `/redo` takes that back. The states are saved in a hidden git repository in xo's own folder for the project, `~/.local/share/xo/sessions/<project>/files.git`: once before the work on a request starts and once when nobody works on it any more. A state is a git tree without a commit, so files that stay the same take no more space.

- **It covers changes by any means,** also by commands. It works for projects without git, and the user's own repository is never touched.
- **Only files that changed during the request are restored.** If you changed one of them afterwards, `/undo` stops and names it; `/undo anyway` overwrites it. What you change while the work is going on cannot be told apart.
- **Failed work is not undone by itself,** because it is often nearly right and the next attempt builds on it. The only exception is after two attempts in a row that ran out of steps (see "Team"). This also puts back what you changed in these files in the meantime.
- **Nothing is overwritten that `/redo` could not bring back,** such as a file that has grown too large to save. `/undo` stops and names it, unless you add `anyway`. A file that was saved before is followed when git ignores it later.
- **States are kept for two weeks,** also when another xo works on the same project.
- **Not saved:** files that git ignores, files over 10 MB, and what exceeds 1 GB in total. Databases, other folders and commits cannot be undone either.
- **A symbolic link is saved as a link.** What it leads to is not saved, and never changed by `/undo`.
- **What was there before is never deleted.** If a request makes git ignore less, or makes a large file small, files appear that no earlier state has. `/undo` only deletes files that would have been saved if they had existed, and names the others.
- It reaches back to the start of the session. States older than two weeks are deleted.
- The repository contains copies of the project's files, so only the user can open it. Settings and attributes that would run programs or change line ends are turned off.
- Without `git`, everything else still works, but there is no `/undo` and no second look.

## Search by meaning

A small model for comparing texts is built into the program (`src/embed.rs`, all-MiniLM-L6-v2, 23 MB). It turns a text into a vector; texts with a similar meaning have similar vectors. It works without a server, and the vectors are not saved, because calculating them again is quick. The model is not in git: `build.rs` downloads the published files once, at a fixed version, checks them and packs them into the program.

It is used for notes, for what was said earlier and for long web pages. A hit has to pass two limits:

- **An absolute one,** 0.25 for notes and 0.35 for messages, because every query has a best hit, also when nothing fits.
- **A relative one,** 60% of the best hit, because once something fits well, much weaker hits only add noise.

Tried on 40 notes about xo with questions in other words, the right note was among the first three for 27 and among the first six for 35. Mixing in search by words with reciprocal rank fusion made it worse (15 among the first three). Larger relatives of the model were not clearly better. It works best in English, and it does not tell opposites apart, so it never decides whether something is right or safe.

## Notes

What is worth knowing in later sessions is kept in `notes.jsonl` in xo's own folder for the project: decisions with their reasons, lasting wishes, and what was tried and failed. `notes = false` turns this off.

- **Rules of the user.** After each message, the model gets one short question of its own: does it state something that still counts after this task? In three tasks, a 14B model never thought of calling `remember` by itself, but it found 15 of 15 rules this way, with one false alarm in 15 other messages; a 7B model found 14, also with one. The note is a part of the message, word for word, and anything else is dropped, because the models invented reasons when they could write the note themselves. A model that calls `remember` first is not asked.
- **Changing your mind.** If there are earlier rules, another question asks which of them the message takes back. They are replaced even if the message is a task, such as "change the parser so that it accepts tabs", because an outdated rule would make agents undo the change. The new note is then the user's words for it, or the message itself. In 16 such messages, a 14B model found all 16 and a 7B model 8, and neither took back a rule in 24 other messages. The 7B model named a wrong rule in two of its misses; the notice shows what was replaced, and `/notes forget` brings it back. This is a question of its own, because a 7B model missed new rules when it was asked for both at once.
- **Details of a task are not rules.** "Add an export command. It must never overwrite a file" sounds like one, and the models noted nearly every such sentence. So if there is more in the message than the rule, a second short question asks whether the sentence is about the thing asked for or about more than that. On 20 new messages, that lowered the wrong notes from 10 of 10 to 1 (7B) and 0 (14B), and kept 10 and 8 of 10 real rules. You see what was not noted, and sending it on its own keeps it.
- **Findings.** The second look, which compares the changes with the user's words anyway, may add up to two notes. They never count as the user's words, whatever the model says.
- **You see each note** and what it replaces. `/notes forget 3` deletes one, and what it had replaced is back.
- **What the user said is always shown,** up to eight notes. A rule such as "no new packages" does not resemble the request "fetch a URL", so no search would find it.
- **What xo found out is searched,** and at most four notes are shown. An agent that opens a file also gets the notes about that file.
- **The user's word counts more.** xo's own findings cannot replace it.
- **Notes can be wrong later.** A note keeps a hash of the files it is about and says so when they have changed.
- **Links are saved but not followed.** A note can name the notes that are its reason. In a test with 187 short notes, a 14B model found 45 of 80 true links but picked 181, and a second check still left about half of them wrong. A wrong reason is worse than none. With correct links, following them found the original reason for 23 of 25 questions instead of 6, so this is worth another try once there are real notes.

## Earlier conversations

Transcripts keep every message, also after it was folded into the summary.

- When you say something, up to three older messages of the conversation that fit it are shown to the interface agent again.
- `/find` searches all sessions about the project and `/resume` continues one. The interface agent has `search_history` for the same.
- Only what you and xo said is searched, not the output of tools, and at most the latest 1,500 messages.

## Permissions

A tool call is either free or asks with a *key*, such as `write` or `bash:cargo test`. "Always" approves that key for the session; `auto_approve` does so permanently. `bash` in `auto_approve` covers every `bash:…` key.

- A `bash` key is the program name only for a simple command. With any shell syntax (`&&`, `$()`, redirects) it is the exact command, so approving `cargo` does not approve `cargo test && rm -rf ~`. For `git`, `cargo`, `npm`, `brew` and similar programs the key includes the subcommand, so approving `cargo test` does not approve `cargo publish`; for `npm run test` it includes the script. For `python3`, `node` and other interpreters it includes the script or module, and `find` is approved word for word if it deletes or runs something. Programs that run others, such as `sudo`, `env`, `ssh` and `sh`, are approved word for word, and so is anything run in a container and `make` or `gradle` with more than one word. For `npx`, `uv run`, `timeout 60` and the like, the program they start decides. In `auto_approve`, `bash:cargo` still covers all of its subcommands, because you wrote it on purpose.
- Paths are resolved through symlinks before the check. Reads and writes outside the project use separate `outside:…` keys, as do writes inside `.git`, where hooks could run code.
- `git` takes structured arguments because git has flags that write files or run programs.
- Control characters are removed from everything printed, so output cannot disguise what a prompt is asking.
- Configuration is per user only. A cloned repository cannot approve its own commands or change the backend.

- An address can carry project contents to its host. `web_fetch` therefore opens only addresses that you or a search supplied without asking; any other asks per host. A redirect to another site is reported, not followed. Search queries leave the machine too, so `web_search` asks once.

- Programs started for a model do not get the variables named in `api_key_env`. This keeps keys out of test output and logs. It is not a wall: without a sandbox, a command could still find a key elsewhere, such as in a file.

Without `--auto`, there is no sandbox and approval is the only barrier.

**`--auto` asks only about what could do harm outside the project.** `write` and `edit` are free inside it, except in `.git`. A command that is not approved yet runs in macOS's own sandbox (`sandbox-exec`, rules in `src/tools/sandbox.sb`):

| | Allowed |
| --- | --- |
| Change files | The project and temporary folders, but no `.git` in them and no file named `HEAD` |
| Read files | Everything outside the home folder; inside it, the project, common toolchains and the folders in `PATH` |
| Network | This machine only, since tests start servers. A proxy running on it would be a way out |
| System services | Only a few harmless ones, so a command cannot have another program do the work |

- What a command leaves running in the background, such as a server, stays in the sandbox. With bubblewrap it ends with the command, otherwise with xo. The agent is told. Only a program that detaches itself completely, as some build daemons do, goes on.
- `.git` is closed in temporary folders too, and the project folder cannot be moved, because a repository could be changed elsewhere and moved back. A file named `HEAD` can make a repository out of a folder without `.git`. So tests that create repositories ask on macOS.
- If a command fails and its output looks like the sandbox was the reason, you are asked whether to run it again without. If you say no, it counts as a command that failed, because the sandbox may have had nothing to do with it. The model has no say in this. It starts over, so a command that does half its work first does that half twice.
- A command you approved with "always" tries the sandbox too, because approval is no reason to give up its protection. If the sandbox blocks it, it runs again without, and you are told instead of asked. For the rest of the session, it then runs without the sandbox at once.
- Variables with names like `API_KEY` or `TOKEN` are removed, because output goes to the model. Caches of Go, npm, Python and others are moved to the temporary folder.
- It protects what is outside the project. Inside it, there is `/undo`.
- On Linux, bubblewrap gives a command its own view of the file system: everything read-only, an empty home folder with only the toolchains, an empty `/run` without the sockets of services, and no network but its own. `/tmp` is a separate folder that is kept between commands, so files there are not the ones other programs see. Every `.git` in the project is read-only, also those of folders below it. A project without `.git` asks, because a command could create one with hooks that run later. Bubblewrap cannot forbid a name, so xo compares the repositories before and after each command. A new one is disarmed by renaming its `.git` (or `HEAD`), and you are asked whether to run the command again without the sandbox. Nothing is deleted, because you could have made one at the same moment.
- Repositories without `.git` in their name, such as test fixtures, are read-only on both systems. A project with more than a million files asks, because it would take too long to look for them. So does one where a folder of yours cannot be read, because a command could open it and nobody knows what is in it.
- Apple calls `sandbox-exec` deprecated, but Codex relies on it too. Without it, and when the project contains the home folder, commands ask as usual.
- No model judges whether an action is safe, because hardly any questions remain. In three jobs with GPT-6 Luna (81 changes and commands), `xo` would have asked 27 times without `--auto`, even if every answer had been "always". With it, there was one question, about a cache that has since been moved. None of the jobs needed the internet.

## Web

`web_search` uses Keenable's public endpoint, a plain HTTP request that needs no key. The limit was 1,000 requests per hour and IP address when tested, and may change; when it is used up, the agent is told how long to wait and goes on without searching. Keenable logs each query with the IP address and the name `xo`. Excerpts are cut to 500 bytes, because whole ones came to about 4,000 tokens per search.

Alternatives that were tried: DuckDuckGo's HTML page refused after about five requests in a few minutes. Exa and Parallel also work without a key and found equally good results, but only through MCP, and Parallel refused one of 14 searches within a few minutes. Services with a key, such as OpenCode's, can be added when someone needs them.

`web_fetch` converts HTML to text itself. Of a page that is too long, the agent gets the start and the parts closest to its question, and the whole text is saved in a file that it can read. If a page with scripts has almost no text, it is loaded again in an installed Chrome, Chromium, Brave or Edge without a window, with an empty profile and so without your logins. Long pages are saved in full for `read` and `grep`.

`git_clone` downloads the newest state of a repository, or of a branch or tag, for `find`, `grep` and `read`, so that several agents can study real code at once. It accepts only https, ignores the user's git settings and credentials, skips submodules and removes `.git`. Repositories go to a directory of xo's own, up to 500 MB each; a copy is reused for a day and deleted after a week. The agent is shown the license.

## Helping small models

- Arguments may arrive as strings (`"limit": "20"`), and `edit` ignores trailing whitespace if there is no exact match.
- Tool calls printed as text are recognized, but only in `<tool_call>` tags, when they are the entire reply, or as a line such as `tell_manager fix the bug` for tools that take a single text. They need the same approval as any other call.
- After `write` and `edit`, JSON and TOML files are parsed and other files are checked with the user's `[check]` command for that extension. The change is kept, but its result says what is wrong. Only damage done by the change counts: a file that was not valid before, such as JSON with comments, is left alone. Checks see one file; what needs the whole project is left to its build and tests.
- `edit` returns the changed lines and those around them, so that a leftover line is noticed.
- `edit` reads `\n` written as two characters as a line break if only that finds the text, and adds to the end of the file when there is no old text.
- Errors say what to do next: a wrong file name is answered with the names that exist, and a `find` without results points to `grep`. A repeated call gets a warning, then ends the turn.

## Extending

**A tool:** implement `Tool` and list it in `tools::all`. `access` validates arguments and decides on approval; `run` does the work. Every tool definition is sent with every request, so each one has to earn its tokens. Prefer a plain command through `bash`; a built-in tool is justified when it runs in-process (`read`, `edit`, `grep`), or is safe enough to skip approval where the raw command is not (`git`). That leaves eleven: pi's four (`read`, `write`, `edit`, `bash`) and four read-only ones (`ls`, `find`, `grep`, `git`) that never ask inside the project, and `web_search`, `web_fetch` and `git_clone`. The web tools exist because `bash` is exclusive: with `curl`, research could not run in parallel, and the interface agent and manager could not look anything up. There is no tool for Homebrew because `brew` exists. The tools agents use to reach each other (`tell_manager`, `plan` and so on) are in `team/talk.rs`, and each agent only gets its own.

**A server** that speaks a known protocol needs only a `[backends.<name>]` entry. **A new protocol** implements `Provider` and adds a `config::Kind`.

Planned backends:

| Backend | Expected work |
| --- | --- |
| OpenRouter | Config only (`kind = "openai"`); needs testing |
| Ollama Cloud | Config only (`kind = "ollama"` with `api_key_env`); needs testing |
| OpenCode Go | Check which protocol each of its models uses; may need a new `Kind` |

**No MCP for now.** This is about simplicity, not a decision against it. Every tool definition takes up context, which small models have little of, and command line tools already reach most of the same services through `bash`. MCP can be added when someone needs it.
