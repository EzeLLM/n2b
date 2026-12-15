//! Running commands for the user: a working directory and environment that persist from one
//! command to the next, read-only probes for the model's `look` tool, and a last-line safety check
//! that does not depend on the model.

use std::path::PathBuf;
use std::process::{Command, Stdio};

const MAX_OBS_CHARS: usize = 600;
const MAX_OBS_LINES: usize = 30;

const PROBE_OK: &[&str] = &[
    "ls", "find", "file", "stat", "wc", "head", "tail", "cat", "du", "df", "git", "which", "pwd", "tree", "grep", "basename",
    "dirname", "readlink", "sort",
];
const GIT_READ: &[&str] = &["status", "log", "branch", "diff", "remote", "show", "tag"];

/// What the model is shown of a tool result (same rule as `protocol.clip_obs` in Python).
pub fn clip(text: &str) -> String {
    let joined = text.trim_matches('\n').lines().take(MAX_OBS_LINES).collect::<Vec<_>>().join("\n");
    joined.chars().take(MAX_OBS_CHARS).collect()
}

/// First word of every pipeline / list segment.
pub fn first_words(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seg = String::new();
    let flush = |seg: &mut String, out: &mut Vec<String>| {
        let mut words = seg.split_whitespace().skip_while(|w| w.contains('=') && !w.starts_with('-') || ["time", "nohup", "!", "(", "{"].contains(w));
        if let Some(w) = words.next() {
            out.push(w.trim_start_matches('(').to_string());
        }
        seg.clear();
    };
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '|' || c == ';' || c == '&' || c == '\n' || c == '`' || (c == '$' && chars.get(i + 1) == Some(&'(')) {
            flush(&mut seg, &mut out);
            if c == '$' {
                i += 1;
            }
        } else {
            seg.push(c);
        }
        i += 1;
    }
    flush(&mut seg, &mut out);
    out
}

/// Commands that can destroy data or the session, whatever the model said about them.
pub fn looks_risky(cmd: &str) -> bool {
    let words = first_words(cmd);
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    // a command word is risky as the first word of a segment, or when handed to a wrapper such as sudo or xargs
    // /bin/rm is rm
    let base = |x: &str| x.rsplit('/').next().unwrap_or(x).to_string();
    let wrapped = |w: &str| toks.windows(2).any(|p| ["sudo", "xargs", "-exec", "-execdir", "-ok", "env", "nice", "nohup", "time", "-r", "-0"].contains(&p[0]) && base(p[1]) == w);
    let has = |w: &str| words.iter().any(|x| base(x) == w) || wrapped(w);
    if has("rm") || has("unlink") || has("dd") || has("shred") || has("mkfs") || has("truncate") || has("shutdown") || has("reboot") || has("userdel") || has("kill") || has("killall") || has("pkill") {
        return true;
    }
    if words.iter().any(|w| w.starts_with("mkfs")) || toks.contains(&"-delete") {
        return true;
    }
    if has("git") && (toks.contains(&"reset") && toks.contains(&"--hard") || toks.contains(&"clean") || toks.contains(&"rm") || toks.contains(&"restore") || toks.contains(&"-D") || toks.contains(&"--force") || toks.windows(2).any(|w| w[0] == "push" && w[1] == "-f")) {
        return true;
    }
    if (has("chmod") || has("chown")) && toks.iter().any(|t| *t == "-R" || *t == "--recursive") {
        return true;
    }
    if toks.iter().any(|t| ["remove", "purge", "autoremove", "uninstall"].contains(t)) {
        return true;
    }
    // a single > (not >>) overwrites its target
    let b = cmd.as_bytes();
    (0..b.len()).any(|i| b[i] == b'>' && b.get(i + 1) != Some(&b'>') && (i == 0 || b[i - 1] != b'>') && b.get(i + 1) != Some(&b'&') && !(i > 0 && b[i - 1] == b'&'))
        && !cmd.contains("> /dev/null")
        && !cmd.contains(">/dev/null")
}

fn probe_allowed(cmd: &str) -> bool {
    if cmd.is_empty() || cmd.len() > 120 || cmd.contains('>') || cmd.contains("-delete") || cmd.contains("-exec") || cmd.contains('`') || cmd.contains("$(") {
        return false;
    }
    let words = first_words(cmd);
    if words.is_empty() || !words.iter().all(|w| PROBE_OK.contains(&w.as_str())) {
        return false;
    }
    if words.iter().any(|w| w == "git") && !cmd.split_whitespace().any(|t| GIT_READ.contains(&t)) {
        return false;
    }
    true
}

pub struct Shell {
    cwd: PathBuf,
    state: PathBuf, // holds the environment and directory left behind by the last command
}

impl Shell {
    pub fn new() -> Shell {
        let state = std::env::temp_dir().join(format!("n2b-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&state);
        Shell { cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")), state }
    }

    pub fn cwd(&self) -> &std::path::Path {
        &self.cwd
    }

    pub fn short_cwd(&self) -> String {
        let home = std::env::var("HOME").unwrap_or_default();
        let s = self.cwd.display().to_string();
        if !home.is_empty() && s.starts_with(&home) { format!("~{}", &s[home.len()..]) } else { s }
    }

    /// Run a command on the user's terminal. `cd` and exported variables carry over to the next command.
    pub fn run(&mut self, cmd: &str) -> i32 {
        let env_file = self.state.join("env");
        let cwd_file = self.state.join("cwd");
        let script = "[ -f \"$N2B_ENV\" ] && . \"$N2B_ENV\" 2>/dev/null; eval \"$N2B_CMD\"; __n2b_rc=$?; pwd > \"$N2B_CWD\"; export -p | grep -v ' N2B_' > \"$N2B_ENV\"; exit $__n2b_rc";
        let status = Command::new("bash")
            .arg("-c")
            .arg(script)
            .current_dir(&self.cwd)
            .env("N2B_CMD", cmd)
            .env("N2B_ENV", &env_file)
            .env("N2B_CWD", &cwd_file)
            .status();
        if let Ok(dir) = std::fs::read_to_string(&cwd_file) {
            let p = PathBuf::from(dir.trim_end());
            if p.is_dir() {
                self.cwd = p;
            }
        }
        match status {
            Ok(s) => s.code().unwrap_or(130),
            Err(e) => {
                eprintln!("n2b: could not start bash: {e}");
                127
            }
        }
    }

    /// The `look` tool: an allow-listed read-only command; returns its clipped output, or None.
    pub fn probe(&self, cmd: &str) -> Option<String> {
        if !probe_allowed(cmd) {
            return None;
        }
        // `timeout` keeps a probe on a huge or unreachable folder from hanging the prompt; plain bash if it is missing
        let run = |prog: &str, pre: &[&str]| Command::new(prog).args(pre).arg("-c").arg(cmd).current_dir(&self.cwd).stdin(Stdio::null()).stderr(Stdio::null()).output();
        let out = run("timeout", &["8", "bash"]).or_else(|_| run("bash", &[])).ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() {
            return None;
        }
        if text.trim().is_empty() {
            return Some("nothing found".to_string()); // same words as protocol.NOTHING in training
        }
        Some(clip(&text))
    }
}

impl Drop for Shell {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn risky() {
        for c in ["rm -rf x", "find . -name '*.tmp' -delete", "echo hi > notes.txt", "sudo apt remove vlc", "git reset --hard", "dd if=a of=b", "cat a | xargs rm", "sudo rm -rf /var/x", "find . -name x -exec rm {} +",
                  "find Documents/ -type f -exec /bin/rm {} \\;", "/bin/rm x", "git rm main.py", "git branch -D old", "git restore ."] {
            assert!(looks_risky(c), "{c}");
        }
        for c in ["ls -la", "echo hi >> notes.txt", "du -sh * | sort -h", "grep -r x . 2>/dev/null", "mkdir a && cd a && git init", "ls 2>&1 | head"] {
            assert!(!looks_risky(c), "{c}");
        }
    }

    #[test]
    fn probes() {
        for c in ["ls -p", "ls -p Downloads", "find . -iname '*.zip' -not -path '*/.*'", "git -C x status --short", "ls | head",
                  "find . -path '*/.*' -prune -o -name notes.txt -print"] {
            assert!(probe_allowed(c), "{c}");
        }
        for c in ["rm x", "ls > f", "find . -delete", "git commit -m x", "ls; rm x", "cat $(rm x)", "curl x"] {
            assert!(!probe_allowed(c), "{c}");
        }
    }

    #[test]
    fn cd_and_env_persist() {
        let mut sh = Shell::new();
        assert_eq!(sh.run("cd /tmp && export N2BTEST_VAR=hello"), 0);
        assert!(sh.cwd.ends_with("tmp"));
        assert_eq!(sh.run("[ \"$N2BTEST_VAR\" = hello ] && [ \"$PWD\" = /tmp ]"), 0);
        assert_eq!(sh.run("false"), 1);
    }
}
