//! Byte-pair tokenizer reading the WiseTok/tiktoken export (`tiktoken.bpe` + `tiktoken.json`).
//! Encoding matches tiktoken: split text with the pre-tokenizer regex, then inside each piece keep
//! merging the adjacent pair whose merged token has the lowest rank.

use base64::Engine;
use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;

pub struct Tok {
    ranks: HashMap<Vec<u8>, u32>,
    bytes: Vec<Vec<u8>>, // id -> token bytes (ordinary tokens only)
    pub special: HashMap<String, u32>,
    pattern: Regex,
}

impl Tok {
    pub fn load(dir: &Path) -> Result<Tok, String> {
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("tiktoken.json")).map_err(|e| format!("tiktoken.json: {e}"))?,
        )
        .map_err(|e| e.to_string())?;
        let pattern = Regex::new(meta["pattern"].as_str().ok_or("no pattern")?).map_err(|e| e.to_string())?;
        let mut special = HashMap::new();
        for (k, v) in meta["special_tokens"].as_object().ok_or("no special_tokens")? {
            special.insert(k.clone(), v.as_u64().ok_or("bad special id")? as u32);
        }
        let b64 = base64::engine::general_purpose::STANDARD;
        let mut ranks = HashMap::new();
        let mut bytes: Vec<Vec<u8>> = Vec::new();
        let text = std::fs::read_to_string(dir.join("tiktoken.bpe")).map_err(|e| format!("tiktoken.bpe: {e}"))?;
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let (Some(tok), Some(rank)) = (it.next(), it.next()) else { continue };
            let raw = b64.decode(tok).map_err(|e| e.to_string())?;
            let rank: u32 = rank.parse().map_err(|_| "bad rank")?;
            if bytes.len() <= rank as usize {
                bytes.resize(rank as usize + 1, Vec::new());
            }
            bytes[rank as usize] = raw.clone();
            ranks.insert(raw, rank);
        }
        Ok(Tok { ranks, bytes, special, pattern })
    }

    pub fn id(&self, special: &str) -> u32 {
        self.special[special]
    }

    pub fn n_vocab(&self) -> usize {
        self.bytes.len() + self.special.len()
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        let mut parts: Vec<Vec<u8>> = piece.iter().map(|b| vec![*b]).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                let mut cat = parts[i].clone();
                cat.extend_from_slice(&parts[i + 1]);
                if let Some(&r) = self.ranks.get(&cat) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let right = parts.remove(i + 1);
            parts[i].extend_from_slice(&right);
        }
        for p in parts {
            out.push(self.ranks[&p]);
        }
    }

    /// Encode ordinary text. Protocol tokens written inside it stay ordinary characters.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for m in self.pattern.find_iter(text) {
            if let Ok(m) = m {
                self.bpe(m.as_str().as_bytes(), &mut out);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf = Vec::new();
        for &i in ids {
            if let Some(b) = self.bytes.get(i as usize) {
                buf.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}
