//! Path repair ("did you mean"), applied to every probe and command before it runs.
//! Same rules and same test cases as n2b/eval/repair.py (see the explanation there).

use std::path::{Path, PathBuf};

const PATH_UTILS: &[&str] = &[
    "ls", "cd", "cat", "head", "tail", "less", "more", "rm", "rmdir", "cp", "mv", "du", "wc", "stat", "file", "tree", "unzip", "tar", "zip", "gzip",
    "gunzip", "chmod", "chown", "chgrp", "nano", "vim", "vi", "code", "xdg-open", "open", "sort", "uniq", "md5sum", "sha256sum", "diff", "cmp", "touch",
    "mkdir", "ln", "rsync", "scp", "bash", "sh", "python", "python3", "source",
];
const PATTERN_FIRST: &[&str] = &["grep", "egrep", "fgrep", "zgrep", "sed", "awk", "echo", "printf"];
const DEST_LAST: &[&str] = &["cp", "mv", "ln", "rsync", "scp"];
const CREATE: &[&str] = &["mkdir", "touch"];
const OPS: &[&str] = &["&&", "||", "|", ";", "&"];
const FIND_VALUE: &[&str] = &["-name", "-iname", "-path", "-regex", "-newer", "-user", "-group", "-type", "-size", "-mtime", "-exec"];

/// Shell words of a command line; operators made of ( ) ; < > | & come out as words of their own. None: unbalanced quotes.
fn lex(cmd: &str) -> Option<Vec<String>> {
    let (mut out, mut cur, mut has) = (Vec::new(), String::new(), false);
    let mut it = cmd.chars().peekable();
    let punct = |c: char| "();<>|&".contains(c);
    while let Some(c) = it.next() {
        match c {
            '\'' => {
                has = true;
                loop {
                    match it.next()? {
                        '\'' => break,
                        x => cur.push(x),
                    }
                }
            }
            '"' => {
                has = true;
                loop {
                    match it.next()? {
                        '"' => break,
                        '\\' => {
                            let n = it.next()?;
                            if !"\"\\$`".contains(n) {
                                cur.push('\\');
                            }
                            cur.push(n);
                        }
                        x => cur.push(x),
                    }
                }
            }
            '\\' => {
                has = true;
                cur.push(it.next()?);
            }
            c if c.is_whitespace() => {
                if has {
                    out.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            c if punct(c) => {
                if has {
                    out.push(std::mem::take(&mut cur));
                    has = false;
                }
                let mut op = c.to_string();
                while let Some(&n) = it.peek() {
                    if punct(n) {
                        op.push(n);
                        it.next();
                    } else {
                        break;
                    }
                }
                out.push(op);
            }
            c => {
                has = true;
                cur.push(c);
            }
        }
    }
    if has {
        out.push(cur);
    }
    Some(out)
}

/// Edit distance (insert, delete, substitute, swap of neighbours), cut off above `cap`.
fn dist(a: &str, b: &str, cap: usize) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a.len().abs_diff(b.len()) > cap {
        return cap + 1;
    }
    let mut prev2: Vec<usize> = Vec::new();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![0; b.len() + 1];
        cur[0] = i;
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + (a[i - 1] != b[j - 1]) as usize);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                cur[j] = cur[j].min(prev2[j - 2] + 1);
            }
        }
        if *cur.iter().min().unwrap() > cap {
            return cap + 1;
        }
        prev2 = std::mem::replace(&mut prev, cur);
    }
    prev[b.len()]
}

fn word_char(c: char, with_dot: bool) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-' || (with_dot && c == '.')
}

/// Positions where `needle` stands in `text` as a name of its own.
fn standalone(text: &str, needle: &str) -> Vec<usize> {
    let mut out = Vec::new();
    if needle.is_empty() {
        return out;
    }
    let mut from = 0;
    while let Some(p) = text[from..].find(needle) {
        let (s, e) = (from + p, from + p + needle.len());
        let before = text[..s].chars().next_back().is_some_and(|c| word_char(c, true));
        let after = text[e..].chars().next().is_some_and(|c| word_char(c, false));
        if !before && !after {
            out.push(s);
        }
        from = s + needle.chars().next().map_or(1, |c| c.len_utf8());
    }
    out
}

fn ext(name: &str) -> String {
    if has_ext(name) { name[name.rfind('.').unwrap()..].to_lowercase() } else { String::new() }
}

fn resolve(tok: &str, root: &Path, home: &Path) -> PathBuf {
    if tok == "~" {
        home.to_path_buf()
    } else if let Some(t) = tok.strip_prefix("~/") {
        home.join(t)
    } else if tok.starts_with('/') {
        PathBuf::from(tok)
    } else {
        root.join(tok)
    }
}

fn fix_part(part: &str, folder: &Path, request: &str, used: &[String], last: bool) -> Option<String> {
    let names: Vec<String> = std::fs::read_dir(folder).ok()?.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let low = part.to_lowercase();
    let same: Vec<&String> = names.iter().filter(|n| n.to_lowercase() == low).collect();
    if same.len() == 1 {
        return Some(same[0].clone());
    }
    if !same.is_empty() || !standalone(request, part).is_empty() {
        return None; // ambiguous, or exactly what the user wrote
    }
    if part.chars().count() >= 6 {
        let cap = if part.chars().count() < 9 { 1 } else { 2 };
        let near: Vec<&String> = names.iter().filter(|n| dist(&low, &n.to_lowercase(), cap) <= cap).collect();
        if near.len() == 1 {
            return Some(near[0].clone());
        }
    }
    if last && ext(part).is_empty() {
        return None; // may be a new folder
    }
    // the user's own word wins: the only name of this folder that the request says, with the same extension, not used elsewhere in the command
    let e = ext(part);
    let said: Vec<&String> =
        names.iter().filter(|n| n.chars().count() >= 4 && !used.contains(n) && ext(n) == e && !standalone(request, n).is_empty()).collect();
    if said.len() == 1 { Some(said[0].clone()) } else { None }
}

fn fix_path(tok: &str, root: &Path, home: &Path, request: &str, final_ok: bool, used: &[String], out: &mut Vec<(String, String)>) {
    if tok.chars().any(|c| "*?[]{}$`".contains(c)) {
        return;
    }
    let mut parts: Vec<&str> = tok.split('/').collect();
    let mut cur: PathBuf = if tok.starts_with('/') {
        parts.remove(0);
        PathBuf::from("/")
    } else if parts[0] == "~" {
        parts.remove(0);
        home.to_path_buf()
    } else {
        root.to_path_buf()
    };
    let parts: Vec<&str> = parts.into_iter().filter(|p| !p.is_empty()).collect();
    for (i, p) in parts.iter().enumerate() {
        if *p == "." || *p == ".." {
            cur.push(p);
            continue;
        }
        if cur.join(p).symlink_metadata().is_ok() {
            cur.push(p);
            continue;
        }
        let last = i == parts.len() - 1;
        if last && !final_ok {
            break;
        }
        match fix_part(p, &cur, request, used, last) {
            Some(fixed) => {
                cur.push(&fixed);
                out.push((p.to_string(), fixed));
            }
            None => break,
        }
    }
}

fn is_assignment(w: &str) -> bool {
    match w.find('=') {
        Some(p) if p > 0 => {
            let name = &w[..p];
            name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !name.chars().next().unwrap().is_ascii_digit()
        }
        _ => false,
    }
}

fn has_ext(w: &str) -> bool {
    match w.rfind('.') {
        Some(p) => {
            let e = &w[p + 1..];
            (1..=5).contains(&e.len()) && e.chars().all(|c| c.is_ascii_alphanumeric())
        }
        None => false,
    }
}

fn flush(seg: &mut Vec<String>, cwd: &mut PathBuf, home: &Path, request: &str, cmd: &str, used: &[String], fixes: &mut Vec<(String, String)>) {
    let words: Vec<&String> = seg.iter().filter(|w| !["sudo", "time", "nice", "nohup"].contains(&w.as_str())).collect();
    if words.is_empty() {
        seg.clear();
        return;
    }
    let util = words[0].rsplit('/').next().unwrap_or("").to_string();
    let rest = &words[1..];
    let args: Vec<usize> = (0..rest.len()).filter(|&n| !rest[n].starts_with('-')).collect();
    let (mut redirect_next, mut find_value) = (false, false);
    // a name with spaces, written without quotes: neither word exists alone, the joined path does
    let plain = |w: &str| !(w.starts_with('-') || [">", ">>", "<", "2>", "&>"].contains(&w));
    let mut n = 0;
    while n < rest.len() {
        for k in [3usize, 2] {
            if n + k > rest.len() {
                continue;
            }
            let ws = &rest[n..n + k];
            let joined = ws.iter().map(|w| w.as_str()).collect::<Vec<_>>().join(" ");
            if ws.iter().all(|w| plain(w.as_str()))
                && cmd.contains(&joined)
                && !joined.chars().any(|c| "\"$`\\!*?'".contains(c))
                && !ws.iter().any(|w| resolve(w.as_str(), cwd, home).symlink_metadata().is_ok())
                && resolve(&joined, cwd, home).symlink_metadata().is_ok()
            {
                fixes.push((joined.clone(), format!("\"{joined}\"")));
                n += k - 1;
                break;
            }
        }
        n += 1;
    }
    for (n, w) in rest.iter().enumerate() {
        if [">", ">>", "<", "2>", "&>"].contains(&w.as_str()) {
            redirect_next = w.as_str() != "<";
            continue;
        }
        if redirect_next {
            redirect_next = false;
            continue;
        }
        if w.starts_with('-') {
            find_value = util == "find" && FIND_VALUE.contains(&w.as_str());
            continue;
        }
        if find_value {
            find_value = false;
            continue;
        }
        if is_assignment(w) {
            continue; // HOME=code/tmp: a setting, not a path argument
        }
        let pos = args.iter().position(|&m| m == n).unwrap_or(0);
        if PATTERN_FIRST.contains(&util.as_str()) && pos == 0 {
            continue;
        }
        if !(w.contains('/') || has_ext(w) || PATH_UTILS.contains(&util.as_str())) {
            continue;
        }
        let creates = CREATE.contains(&util.as_str())
            || (DEST_LAST.contains(&util.as_str()) && args.len() > 1 && pos == args.len() - 1)
            || (util == "zip" && pos == 0)
            || (util == "tar" && pos == 0 && rest.first().is_some_and(|o| o.contains('c')));
        fix_path(w, cwd, home, request, !creates, used, fixes);
    }
    if util == "cd" && !args.is_empty() {
        let mut target = rest[args[0]].to_string();
        let mut f = Vec::new();
        fix_path(&target, cwd, home, request, true, used, &mut f);
        for (a, b) in f {
            target = target.replacen(&a, &b, 1);
        }
        let next = if target == "~" {
            home.to_path_buf()
        } else if let Some(t) = target.strip_prefix("~/") {
            home.join(t)
        } else if target.starts_with('/') {
            PathBuf::from(&target)
        } else {
            cwd.join(&target)
        };
        if next.is_dir() {
            *cwd = next;
        }
    }
    seg.clear();
}

/// A name copied together with the space that stood in front of it: find . -name ' notes.txt'
fn trim_name_values(cmd: &str) -> String {
    let mut out = cmd.to_string();
    for flag in ["-name ", "-iname "] {
        let mut from = 0;
        while let Some(p) = out[from..].find(flag) {
            let q = from + p + flag.len();
            from = q;
            let Some(quote) = out[q..].chars().next().filter(|c| *c == '\'' || *c == '"') else { continue };
            let Some(len) = out[q + 1..].find(quote) else { continue };
            let inner = out[q + 1..q + 1 + len].to_string();
            if inner.trim() != inner {
                out.replace_range(q + 1..q + 1 + len, inner.trim());
            }
        }
    }
    out
}

/// `cmd` with misspelt or wrongly-cased existing path parts corrected; unchanged if nothing is certain.
pub fn repair(cmd: &str, root: &Path, request: &str, home: &Path) -> String {
    let Some(toks) = lex(cmd) else { return cmd.to_string() };
    let (mut fixes, mut seg, mut cwd) = (Vec::new(), Vec::new(), root.to_path_buf());
    let used: Vec<String> = toks.iter().flat_map(|t| t.split('/')).map(|p| p.to_string()).collect();
    for t in toks {
        if OPS.contains(&t.as_str()) {
            flush(&mut seg, &mut cwd, home, request, cmd, &used, &mut fixes);
        } else {
            seg.push(t);
        }
    }
    flush(&mut seg, &mut cwd, home, request, cmd, &used, &mut fixes);
    let mut out = trim_name_values(cmd);
    let mut done: Vec<String> = Vec::new();
    for (wrong, right) in fixes {
        if wrong == right || done.contains(&wrong) {
            continue;
        }
        let mut at = standalone(&out, &wrong);
        at.reverse();
        for p in at {
            out.replace_range(p..p + wrong.len(), &right);
        }
        done.push(wrong);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_cases_as_python() {
        let home = std::env::temp_dir().join(format!("n2b-repair-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        for d in ["Downloads", "server-logs", "Destruct Undoes", "dev/digits", "docs"] {
            std::fs::create_dir_all(home.join(d)).unwrap();
        }
        for f in ["Downloads/woodiest.old", "server-logs/anxiety-skimpy.log", "server-logs/pedagogy-2024.log", "ThievesPivoted.pdf", "report.txt",
                  "docs/notes.txt", "Destruct Undoes/beat.c", "dev/digits/systems.c", "dev/bind_exposed.csv", "dev/tally.csv"] {
            std::fs::write(home.join(f), "x\n").unwrap();
        }
        let cases = [
            ("delete woodiest.old from my downloads", "rm downloads/woodiest.old", "rm Downloads/woodiest.old"),
            ("count ERROR in anxiety-skimpy.log in server-logs", "grep -c ERROR server-logs/angiety-skimpy.log", "grep -c ERROR server-logs/anxiety-skimpy.log"),
            ("combine the two logs into all.log", "cat server-logs/angiety-skimpy.log server-logs/pedagogy-2024.log > all.log",
             "cat server-logs/anxiety-skimpy.log server-logs/pedagogy-2024.log > all.log"),
            ("send ThievesPivoted.pdf to sam", "scp hievesPivoted.pdf sam@backup.local:~", "scp ThievesPivoted.pdf sam@backup.local:~"),
            ("what is in downloads", "ls -p downloads", "ls -p Downloads"),
            ("copy report.txt to report2.txt", "cp report.txt report2.txt", "cp report.txt report2.txt"),
            ("make a folder called downloads2", "mkdir downloads2", "mkdir downloads2"),
            ("save the listing as Report.txt", "ls > Report.txt", "ls > Report.txt"),
            ("make a folder docs/notes2.txt", "mkdir docs/notes2.txt", "mkdir docs/notes2.txt"),
            ("find the word downloads in report.txt", "grep downloads report.txt", "grep downloads report.txt"),
            ("find files named Report.txt", "find . -name Report.txt", "find . -name Report.txt"),
            ("go to downloads and remove woodiest.old", "cd downloads && rm woodiest.old", "cd Downloads && rm woodiest.old"),
            ("where is neonates.pdf", "find . -path '*/.*' -prune -o -name ' neonates.pdf' -print", "find . -path '*/.*' -prune -o -name 'neonates.pdf' -print"),
            ("where is my file", "find . -name '*.pdf' -print", "find . -name '*.pdf' -print"),
            ("show the first 3 lines of bind_exposed.csv in dev", "head -n 3 dev/bind_inodeed.csv", "head -n 3 dev/bind_exposed.csv"),
            ("show bind_exposed.csv and tally.csv in dev", "cat dev/bind_exposed.csv dev/bind_rally.csv", "cat dev/bind_exposed.csv dev/tally.csv"),
            ("show notes.txt in docs", "cat dcos-old/notes.txt", "cat docs/notes.txt"),
            ("sort bind_exposed.csv in dev", "sort dev/bind_exposed.csv -o dev/sorted.csv", "sort dev/bind_exposed.csv -o dev/sorted.csv"),
            ("save the first line of bind_exposed.csv as first.csv", "head -n 1 dev/bind_exposed.csv | tee dev/first.csv", "head -n 1 dev/bind_exposed.csv | tee dev/first.csv"),
            ("clone the repo into docs", "git clone https://x.test/r.git docs/repo", "git clone https://x.test/r.git docs/repo"),
            ("run bash with HOME changed to dev/digits", "env HOME=dev/digits bash -c 'echo $HOME'", "env HOME=dev/digits bash -c 'echo $HOME'"),
            ("show beat.c in the Destruct Undoes folder", "cat Destruct Undoes/beat.c", "cat \"Destruct Undoes/beat.c\""),
            ("what is in Destruct Undoes", "ls -l Destruct Undoes", "ls -l \"Destruct Undoes\""),
            ("show report.txt and notes.txt", "cat report.txt docs/notes.txt", "cat report.txt docs/notes.txt"),
            ("show nothing.txt", "cat nothing.txt", "cat nothing.txt"),
            ("compare beat.c with systems.c", "diff \"Destruct Undoes/beat.c\" dev/digits/sytems.c", "diff \"Destruct Undoes/beat.c\" dev/digits/systems.c"),
        ];
        for (request, cmd, want) in cases {
            assert_eq!(repair(cmd, &home, request, &home), want, "request: {request}");
        }
        let _ = std::fs::remove_dir_all(&home);
    }
}
