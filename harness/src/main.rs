//! n2b: say what you want, get it done in the shell.
//!
//!   n2b [--dir <folder with model.n2b, tiktoken.bpe, tiktoken.json, docs.tsv>] [--yes] [request...]
//!
//! With a request on the command line it handles that one request; otherwise it opens a prompt.

mod docs;
mod model;
mod repair;
mod shell;
mod tok;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

const MAX_STEPS: usize = 4;
const MAX_NEW: usize = 96;
const DIM: &str = "\x1b[2m";
const BOLD: &str = "\x1b[1m";
const YELLOW: &str = "\x1b[33m";
const RESET: &str = "\x1b[0m";

struct Engine {
    model: model::Model,
    tok: tok::Tok,
    docs: Option<docs::Docs>,
    verbose: bool,
    home: PathBuf,
}

enum Outcome {
    Command { cmd: String, changes: bool, util_note: Option<String> },
    Nothing(String),
}

impl Engine {
    fn load(dir: &Path, verbose: bool) -> Result<Engine, String> {
        let tok = tok::Tok::load(dir)?;
        let model = model::Model::load(&dir.join("model.n2b"))?;
        if model.vocab != tok.n_vocab() {
            return Err(format!("model vocabulary {} does not match tokenizer {}", model.vocab, tok.n_vocab()));
        }
        let docs = docs::Docs::load(&dir.join("docs.tsv")).ok();
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/".into()));
        Ok(Engine { model, tok, docs, verbose, home })
    }

    /// One request: let the model act, answer its tool calls, return the final command.
    fn handle(&self, request: &str, sh: &shell::Shell, ask: &mut dyn FnMut(&str) -> Option<String>) -> Outcome {
        let t = &self.tok;
        let (look, man, askt, run, chg, end) = (t.id("<|look|>"), t.id("<|man|>"), t.id("<|ask|>"), t.id("<|run|>"), t.id("<|chg|>"), t.id("<|end|>"));
        let mut ctx = vec![t.id("<|q|>")];
        ctx.extend(t.encode(request));
        let mut note = None;
        for _ in 0..MAX_STEPS {
            if ctx.len() + 8 >= self.model.max_len {
                break;
            }
            let out = self.model.generate(&ctx, end, MAX_NEW);
            let Some(&kind) = out.first() else { break };
            let body: Vec<u32> = out[1..].iter().copied().filter(|&i| i != end).collect();
            let mut arg = t.decode(&body).trim().to_string();
            if kind == run || kind == chg || kind == look {
                // "did you mean": a path part that does not exist but has exactly one near match on disk is corrected,
                // and the model continues from the corrected line
                let fixed = repair::repair(&arg, sh.cwd(), request, &self.home);
                if fixed != arg {
                    if self.verbose {
                        eprintln!("{DIM}  corrected: {arg}  ->  {fixed}{RESET}");
                    }
                    arg = fixed;
                    ctx.push(kind);
                    ctx.extend(t.encode(&arg));
                    ctx.push(end);
                } else {
                    ctx.extend(&out);
                }
            } else {
                ctx.extend(&out);
            }
            if kind == run || kind == chg {
                return Outcome::Command { cmd: arg, changes: kind == chg, util_note: note };
            } else if kind == look {
                let obs = sh.probe(&arg).unwrap_or_else(|| "error".to_string());
                if self.verbose {
                    eprintln!("{DIM}  looked: {arg}{RESET}");
                }
                ctx.push(t.id("<|obs|>"));
                ctx.extend(t.encode(&obs));
            } else if kind == man {
                let page = self.docs.as_ref().map(|d| d.lookup(&arg, request)).unwrap_or_else(|| "no entry".to_string());
                if self.verbose {
                    eprintln!("{DIM}  read the notes for: {arg}{RESET}");
                }
                note = page.lines().next().map(|l| l.to_string());
                ctx.push(t.id("<|obs|>"));
                ctx.extend(t.encode(&page));
            } else if kind == askt {
                match ask(&arg) {
                    Some(answer) => {
                        ctx.push(t.id("<|a|>"));
                        ctx.extend(t.encode(&answer));
                    }
                    None => return Outcome::Nothing("cancelled".into()),
                }
            } else {
                break;
            }
        }
        Outcome::Nothing("I could not work out a command for that. Try saying it another way.".into())
    }

    fn describe(&self, cmd: &str) -> Option<String> {
        let first = shell::first_words(cmd).into_iter().find(|w| w != "sudo")?;
        self.docs.as_ref().and_then(|d| d.describe(&first))
    }
}

fn find_dir(explicit: Option<String>) -> PathBuf {
    if let Some(d) = explicit {
        return PathBuf::from(d);
    }
    if let Ok(d) = std::env::var("N2B_DIR") {
        return PathBuf::from(d);
    }
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())).unwrap_or_default();
    if exe_dir.join("model.n2b").exists() {
        return exe_dir;
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(home).join(".local/share/n2b")
}

fn read_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    std::io::stdout().flush().ok();
    let mut s = String::new();
    match std::io::stdin().lock().read_line(&mut s) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(s.trim_end_matches(['\n', '\r']).to_string()),
    }
}

/// Run one request end to end. Returns false if the user asked to leave.
fn serve(engine: &Engine, sh: &mut shell::Shell, request: &str, assume_yes: bool) {
    let mut ask = |q: &str| read_line(&format!("{YELLOW}?{RESET} {q}\n  > "));
    match engine.handle(request, sh, &mut ask) {
        Outcome::Nothing(msg) => println!("{DIM}{msg}{RESET}"),
        Outcome::Command { cmd, changes, util_note } => {
            let risky = shell::looks_risky(&cmd);
            let mut cmd = cmd;
            if (changes || risky) && !assume_yes {
                println!("{BOLD}$ {cmd}{RESET}");
                if let Some(d) = util_note.or_else(|| engine.describe(&cmd)) {
                    println!("{DIM}  {d}{RESET}");
                }
                let hint = if risky { "This can delete or overwrite things. Type y to run it" } else { "This changes things. Enter to run" };
                loop {
                    let Some(ans) = read_line(&format!("{YELLOW}  {hint}, n to cancel, e to edit: {RESET}")) else { return };
                    match ans.trim() {
                        "y" | "Y" | "yes" => break,
                        "" if !risky => break,
                        "n" | "N" | "no" => {
                            println!("{DIM}  cancelled{RESET}");
                            return;
                        }
                        "e" | "E" => {
                            if let Some(new) = read_line("  $ ") {
                                if !new.trim().is_empty() {
                                    cmd = new;
                                }
                            }
                            println!("{BOLD}$ {cmd}{RESET}");
                        }
                        _ => {}
                    }
                }
            } else {
                println!("{DIM}$ {cmd}{RESET}");
            }
            let code = sh.run(&cmd);
            if code != 0 {
                println!("{DIM}  (finished with code {code}){RESET}");
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // developer checks (used by the parity tests)
    if args.len() == 2 && args[0] == "tok-check" {
        let t = tok::Tok::load(Path::new(&args[1])).expect("tokenizer");
        for line in std::io::stdin().lock().lines() {
            let line = line.unwrap();
            let ids = t.encode(&line);
            assert_eq!(t.decode(&ids), line, "round trip");
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        }
        return;
    }
    if args.len() == 2 && args[0] == "docs-check" {
        let d = docs::Docs::load(Path::new(&args[1])).expect("docs");
        for line in std::io::stdin().lock().lines() {
            let line = line.unwrap();
            let (arg, request) = line.split_once('\t').unwrap_or(("", &line));
            println!("{}", d.lookup(arg, request).replace('\n', "\u{1f}"));
        }
        return;
    }
    if args.len() == 3 && args[0] == "gen-check" {
        let m = model::Model::load(Path::new(&args[1])).expect("model");
        let end: u32 = args[2].parse().unwrap();
        for line in std::io::stdin().lock().lines() {
            let ctx: Vec<u32> = line.unwrap().split_whitespace().map(|t| t.parse().unwrap()).collect();
            let cache = m.encode(&ctx);
            let lg = m.logits(&cache);
            let out = m.generate(&ctx, end, 24);
            println!("{:.5} {:.5} | {}", lg[0], lg[lg.len() / 2], out.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        }
        return;
    }

    let (mut dir, mut assume_yes, mut verbose, mut dry, mut words) = (None, false, false, false, Vec::new());
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--dir" => dir = it.next(),
            "--yes" => assume_yes = true,
            "--verbose" | "-v" => verbose = true,
            "--print" => dry = true, // print the command instead of running it
            "--help" | "-h" => {
                println!("n2b [--dir DIR] [--yes] [--verbose] [--print] [request...]\n\nSay what you want done. Commands that only look at things run straight away;\ncommands that change things are shown first and wait for you.\nInside the prompt: !command runs a raw shell command, exit leaves.");
                return;
            }
            _ => words.push(a),
        }
    }
    let dir = find_dir(dir);
    let engine = match Engine::load(&dir, verbose) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("n2b: cannot load from {}: {e}", dir.display());
            std::process::exit(2);
        }
    };
    let mut sh = shell::Shell::new();
    if !words.is_empty() {
        let request = words.join(" ");
        if dry {
            let mut ask = |_: &str| None;
            match engine.handle(&request, &sh, &mut ask) {
                Outcome::Command { cmd, changes, .. } => println!("{}\t{cmd}", if changes { "chg" } else { "run" }),
                Outcome::Nothing(m) => println!("none\t{m}"),
            }
        } else {
            serve(&engine, &mut sh, &request, assume_yes);
        }
        return;
    }
    println!("{DIM}n2b: say what you want done. !command runs a shell command as typed, exit leaves.{RESET}");
    let mut rl = rustyline::DefaultEditor::new().expect("terminal");
    loop {
        let prompt = format!("{BOLD}{}{RESET} > ", sh.short_cwd());
        let line = match rl.readline(&prompt) {
            Ok(l) => l,
            Err(_) => break,
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(line);
        match line {
            "exit" | "quit" | "bye" => break,
            _ if line.starts_with('!') => {
                sh.run(line[1..].trim());
            }
            _ => serve(&engine, &mut sh, line, assume_yes),
        }
    }
}
