//! The bundled manual behind the `man` tool. Mirrors n2b/data/docs.py exactly (integer scoring only).

use std::collections::{HashMap, HashSet};
use std::path::Path;

const MAX_OBS_CHARS: usize = 600;
const MAX_OBS_LINES: usize = 30;

struct Page {
    name: String,
    summary: String,
    examples: Vec<(String, String)>, // (description, command template)
}

pub struct Docs {
    keys: Vec<String>,
    pages: Vec<Page>,
    lower: HashMap<String, usize>,
    idf: HashMap<String, i64>,
    stop: HashSet<String>,
    post: HashMap<String, Vec<(u32, i64)>>, // term -> (example id, weight)
    ex: Vec<(u32, u32)>,                    // example id -> (page, example index)
    n_examples: usize,
}

fn stem(w: &str) -> String {
    let mut w = w.to_string();
    for suf in ["ing", "ed", "es", "s"] {
        if w.len() > suf.len() + 2 && w.ends_with(suf) {
            w.truncate(w.len() - suf.len());
            break;
        }
    }
    if w.len() > 4 && w.ends_with('e') {
        w.pop();
    }
    w
}

impl Docs {
    fn tokens(&self, text: &str) -> Vec<String> {
        let low = text.to_lowercase();
        let mut out = Vec::new();
        let mut cur = String::new();
        for c in low.chars().chain(std::iter::once(' ')) {
            if c.is_ascii_lowercase() || c.is_ascii_digit() {
                cur.push(c);
            } else if !cur.is_empty() {
                if !self.stop.contains(&cur) {
                    out.push(stem(&cur));
                }
                cur.clear();
            }
        }
        out
    }

    fn token_set(&self, text: &str) -> HashSet<String> {
        self.tokens(text).into_iter().collect()
    }

    pub fn load(path: &Path) -> Result<Docs, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut d = Docs { keys: vec![], pages: vec![], lower: HashMap::new(), idf: HashMap::new(), stop: HashSet::new(),
                           post: HashMap::new(), ex: vec![], n_examples: 4 };
        let (mut w_desc, mut w_sum, mut w_name) = (3i64, 1i64, 3i64);
        for line in text.split('\n') {
            if let Some(rest) = line.strip_prefix("H ") {
                let v: Vec<i64> = rest.split(' ').filter_map(|x| x.parse().ok()).collect();
                if v.len() == 4 {
                    (w_desc, w_sum, w_name, d.n_examples) = (v[0], v[1], v[2], v[3] as usize);
                }
            } else if let Some(rest) = line.strip_prefix("S ") {
                d.stop = rest.split(' ').map(|s| s.to_string()).collect();
            } else if let Some(rest) = line.strip_prefix("T ") {
                if let Some((t, v)) = rest.split_once(' ') {
                    d.idf.insert(t.to_string(), v.parse().map_err(|_| "bad idf")?);
                }
            } else if let Some(rest) = line.strip_prefix("P ") {
                let mut cells = rest.split('\t');
                let key = cells.next().unwrap_or("").to_string();
                let name = cells.next().unwrap_or("").to_string();
                let summary = cells.next().unwrap_or("").to_string();
                let examples = cells.filter_map(|c| c.split_once('\u{1f}')).map(|(a, b)| (a.to_string(), b.to_string())).collect();
                d.lower.insert(key.to_lowercase(), d.keys.len());
                d.keys.push(key);
                d.pages.push(Page { name, summary, examples });
            }
        }
        for pi in 0..d.pages.len() {
            let name_t = d.token_set(&d.keys[pi].replace('-', " "));
            let sum_t = d.token_set(&d.pages[pi].summary);
            for ei in 0..d.pages[pi].examples.len() {
                let eid = d.ex.len() as u32;
                d.ex.push((pi as u32, ei as u32));
                let desc_t = d.token_set(&d.pages[pi].examples[ei].0);
                let mut all: HashSet<&String> = desc_t.iter().collect();
                all.extend(name_t.iter());
                all.extend(sum_t.iter());
                for t in all {
                    let w = w_desc * desc_t.contains(t) as i64 + w_sum * sum_t.contains(t) as i64 + w_name * name_t.contains(t) as i64;
                    d.post.entry(t.clone()).or_default().push((eid, w));
                }
            }
        }
        Ok(d)
    }

    fn by_name(&self, arg: &str) -> Option<usize> {
        let key = arg.to_lowercase().split_whitespace().collect::<Vec<_>>().join("-");
        self.lower.get(&key).copied()
    }

    fn unique(tokens: Vec<String>) -> Vec<String> {
        let mut seen = HashSet::new();
        tokens.into_iter().filter(|t| seen.insert(t.clone())).collect()
    }

    fn search(&self, query: &str) -> Vec<(usize, usize)> {
        let mut score: HashMap<u32, i64> = HashMap::new();
        for t in Self::unique(self.tokens(query)) {
            if let (Some(&idf), Some(list)) = (self.idf.get(&t), self.post.get(&t)) {
                for &(eid, w) in list {
                    *score.entry(eid).or_insert(0) += idf * w;
                }
            }
        }
        let mut top: Vec<(i64, u32)> = score.into_iter().map(|(e, s)| (-s, e)).collect();
        top.sort();
        top.iter().take(self.n_examples).map(|&(_, e)| (self.ex[e as usize].0 as usize, self.ex[e as usize].1 as usize)).collect()
    }

    fn page_examples(&self, pi: usize, request: &str) -> Vec<(usize, usize)> {
        let qt = self.token_set(request);
        let mut scored: Vec<(i64, usize)> = self.pages[pi].examples.iter().enumerate().map(|(n, (d, _))| {
            let s: i64 = self.token_set(d).iter().filter(|t| qt.contains(*t)).map(|t| *self.idf.get(t).unwrap_or(&0)).sum();
            (-s, n)
        }).collect();
        scored.sort();
        scored.iter().take(self.n_examples).map(|&(_, n)| (pi, n)).collect()
    }

    /// What the model is shown for `<|man|> arg` during a request.
    pub fn lookup(&self, arg: &str, request: &str) -> String {
        let arg = arg.trim();
        let hits = match if arg.is_empty() { None } else { self.by_name(arg) } {
            Some(pi) => self.page_examples(pi, request),
            None => self.search(if arg.is_empty() { request } else { arg }),
        };
        if hits.is_empty() {
            return "no entry".to_string();
        }
        let mut lines = Vec::new();
        if hits.iter().all(|h| h.0 == hits[0].0) {
            let p = &self.pages[hits[0].0];
            lines.push(format!("{}: {}", p.name, p.summary.chars().take(120).collect::<String>()));
        }
        for &(pi, n) in &hits {
            let (d, c) = &self.pages[pi].examples[n];
            lines.push(format!("{d}: {c}"));
        }
        let joined = lines.join("\n");
        let joined = joined.trim_matches('\n').lines().take(MAX_OBS_LINES).collect::<Vec<_>>().join("\n");
        joined.chars().take(MAX_OBS_CHARS).collect()
    }

    /// "name: summary" of a tool, for explaining a command before it runs.
    pub fn describe(&self, tool: &str) -> Option<String> {
        self.by_name(tool).map(|pi| format!("{}: {}", self.pages[pi].name, self.pages[pi].summary))
    }
}
