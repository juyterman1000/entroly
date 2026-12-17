//! Context Receipts: deterministic multi-document context selection audit trail.
//!
//! The Python CLI is the control plane. This module is the native deterministic
//! engine for ingestion, lexical ranking, dependency scans, budget selection,
//! receipt hashes, and Markdown rendering.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

const SCHEMA_VERSION: &str = "context-receipt.v1";
const EXACT_CLOSED_SET_ROOT_LIMIT: usize = 14;
const SCORE_EPSILON: f64 = 1e-9;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocumentRecord {
    pub document_id: String,
    pub source_path: String,
    pub title: String,
    pub fingerprint: String,
    pub token_count: usize,
    pub byte_count: usize,
    pub chunk_ids: Vec<String>,
    #[serde(default)]
    pub source_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocumentChunk {
    pub chunk_id: String,
    pub document_id: String,
    pub source_path: String,
    pub title: String,
    pub section_heading: Option<String>,
    pub page_number: Option<usize>,
    pub chunk_index: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub token_count: usize,
    pub fingerprint: String,
    pub text: String,
    #[serde(default)]
    pub fragment_sha256: String,
    #[serde(default)]
    pub source_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextIndex {
    pub schema_version: String,
    pub documents: Vec<DocumentRecord>,
    pub chunks: Vec<DocumentChunk>,
    pub chunk_token_limit: usize,
    pub chunk_overlap: usize,
    pub source_fingerprints: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
struct RankedChunk {
    chunk_id: String,
    lexical_score: f64,
    semantic_score: f64,
    rerank_score: f64,
    final_score: f64,
    reasons: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DependencyLink {
    pub source_chunk_id: String,
    pub target_chunk_id: Option<String>,
    pub relation_type: String,
    pub evidence: String,
    pub source_document_id: String,
    pub target_document_id: Option<String>,
    pub resolved: bool,
    pub warning: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectedContextItem {
    pub chunk_id: String,
    pub source_path: String,
    pub section_heading: Option<String>,
    pub page_number: Option<usize>,
    pub byte_start: usize,
    pub byte_end: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub token_count: usize,
    pub score: f64,
    pub reasons: Vec<String>,
    pub dependencies_included: Vec<String>,
    pub dependencies_missing: Vec<String>,
    pub fingerprint: String,
    pub text: String,
    #[serde(default)]
    pub fragment_sha256: String,
    #[serde(default)]
    pub source_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OmittedContextItem {
    pub chunk_id: String,
    pub source_path: String,
    pub section_heading: Option<String>,
    pub page_number: Option<usize>,
    pub token_count: usize,
    pub score: f64,
    pub reasons: Vec<String>,
    pub omission_reason: String,
    pub fingerprint: String,
    pub text_preview: String,
    #[serde(default)]
    pub byte_start: usize,
    #[serde(default)]
    pub byte_end: usize,
    #[serde(default)]
    pub fragment_sha256: String,
    #[serde(default)]
    pub source_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompressionRatio {
    pub source_tokens: usize,
    pub selected_tokens: usize,
    /// Physical source tokens not included in the selected context.
    #[serde(default)]
    pub tokens_withheld: usize,
    /// Credited savings. Zero when retrieval found no evidence or selected nothing.
    pub tokens_saved: usize,
    #[serde(default = "default_true")]
    pub savings_eligible: bool,
    #[serde(default = "default_legacy_savings_status")]
    pub savings_status: String,
    #[serde(default = "default_savings_baseline")]
    pub savings_baseline: String,
    pub selected_to_source_ratio: f64,
    pub source_to_selected_ratio: f64,
    /// Credited reduction percentage, not merely withheld percentage.
    pub reduction_pct: f64,
    #[serde(default)]
    pub withheld_pct: f64,
}

fn default_true() -> bool {
    true
}

fn default_legacy_savings_status() -> String {
    "legacy_mechanical_reduction".to_string()
}

fn default_savings_baseline() -> String {
    "all_ingested_context".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextReceipt {
    pub receipt_id: String,
    pub schema_version: String,
    pub query: String,
    pub token_budget: usize,
    pub selected_context: Vec<SelectedContextItem>,
    pub omitted_context: Vec<OmittedContextItem>,
    pub dependency_links: Vec<DependencyLink>,
    pub ranking_reasons: BTreeMap<String, Vec<String>>,
    pub compression_ratio: CompressionRatio,
    pub source_fingerprints: Value,
    pub risk_summary: Value,
    pub warnings: Vec<String>,
    pub reproducibility_hash: String,
    pub outcome_links: Vec<Value>,
}

#[derive(Clone, Debug)]
struct Block {
    text: String,
    start: usize,
    end: usize,
    heading: Option<String>,
    page: Option<usize>,
}

#[derive(Clone, Debug)]
struct SelectionPlan {
    selected_ids: Vec<String>,
    selected_root_ids: Vec<String>,
    token_count: usize,
    objective_score: f64,
    optimizer: &'static str,
    exact: bool,
}

struct SelectionTables<'maps, 'chunks> {
    chunks: &'maps HashMap<String, &'chunks DocumentChunk>,
    token_sets: &'maps HashMap<String, HashSet<String>>,
    closure_cache: &'maps HashMap<String, (Vec<String>, Vec<String>)>,
    positive_scores: &'maps HashMap<String, f64>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect()
}

fn text_fingerprint(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    format!("sha256:{}", sha256_hex(normalized.as_bytes()))
}

fn byte_digest(bytes: &[u8]) -> String {
    format!("sha256:{}", sha256_hex(bytes))
}

fn stable_hash<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    serde_json::to_vec(value).map(|raw| sha256_hex(&raw))
}

fn token_re() -> Regex {
    Regex::new(r"[A-Za-z0-9][A-Za-z0-9_']*").unwrap()
}

/// Approximate how many model tokens `text` costs.
///
/// This counted word runs only -- `token_re()` over the text with `-` replaced
/// by a space -- which ignores every bracket, operator, quote, colon, newline
/// and indent. Those are roughly half the token stream in source code, so the
/// estimate ran far under the truth and never over it. Selection spends a
/// caller's budget in these units, so a receipt could report
/// `selected_tokens == token_budget` for text nearly twice the budget, and the
/// constraint it certified could not be violated.
///
/// Undercounting is the dangerous direction, so this takes the larger of two
/// cheap views and never the smaller:
///
/// * **structural** -- word runs, plus every non-space punctuation character,
///   plus newlines; tracks dense syntax such as JSON and YAML.
/// * **density** -- `ceil(chars / 4)`, the same fallback `entroly.tokens` uses
///   when no exact encoder is installed; tracks prose.
///
/// Measured against o200k over prose, Python, Rust, JSON and YAML, the worst
/// case moved from **0.32x** (a 3.1x undercount on JSON) to **1.07x**: it no
/// longer reads under the real count on any sample. `ceil(chars / 4)` alone was
/// not enough -- still 1.8x under on JSON -- so matching the Python fallback
/// exactly would have left the budget breakable.
///
/// Still an estimate. Callers needing the real number restate these counts with
/// the exact encoder; see `_restate_token_counts` in
/// `entroly/context_receipts/__init__.py`.
///
/// `tokenize()` below deliberately keeps using `token_re()`: it feeds lexical
/// scoring, not accounting, and changing what counts as a term changes ranking.
/// Single pass and no regex on purpose -- this runs per chunk, and `token_re()`
/// recompiles on every call.
/// Scripts written without word separators, where a character is roughly its
/// own token. Counting these as word runs collapsed a whole sentence to one
/// unit: measured 0.29x against o200k on Chinese and Japanese, a 3.4x
/// undercount as bad as the punctuation defect this estimator was written to
/// fix. The ranges cover kana, Hangul, CJK ideographs and fullwidth forms.
fn is_ideographic(ch: char) -> bool {
    matches!(ch as u32,
        0x3040..=0x30FF   // hiragana, katakana
        | 0x3400..=0x4DBF // CJK extension A
        | 0x4E00..=0x9FFF // CJK unified ideographs
        | 0xAC00..=0xD7AF // Hangul syllables
        | 0xF900..=0xFAFF // CJK compatibility ideographs
        | 0xFF00..=0xFFEF // fullwidth and halfwidth forms
    )
}

/// Cost of one completed word run.
///
/// An ASCII word is usually a single token. A non-ASCII one is not: subword
/// vocabularies split other alphabets far more aggressively, so a Cyrillic or
/// Greek word of eight letters is several tokens, not one. Halving its length
/// is what moved Cyrillic from 0.87x to 1.74x and French from 0.92x to 1.11x
/// without touching any ASCII case. Dividing by three instead left both under.
fn run_cost(len: usize, non_ascii: bool) -> usize {
    if len == 0 {
        // Closing a run that never opened must cost nothing, or every
        // delimiter in the text would invent a token.
        0
    } else if non_ascii {
        len.div_ceil(2).max(1)
    } else {
        1
    }
}

fn estimate_tokens(text: &str) -> usize {
    let mut units = 0usize;
    let mut chars = 0usize;
    let mut run_len = 0usize;
    let mut run_non_ascii = false;

    for ch in text.chars() {
        chars += 1;
        if is_ideographic(ch) {
            units += run_cost(run_len, run_non_ascii);
            run_len = 0;
            run_non_ascii = false;
            units += 1;
        } else if ch.is_alphanumeric() || (run_len > 0 && (ch == '_' || ch == '\'')) {
            run_len += 1;
            if !ch.is_ascii() {
                run_non_ascii = true;
            }
        } else {
            units += run_cost(run_len, run_non_ascii);
            run_len = 0;
            run_non_ascii = false;
            if !ch.is_whitespace() {
                // A non-ASCII symbol or emoji is rarely one token.
                units += if ch.is_ascii() { 1 } else { 2 };
            }
        }
        if ch == '\n' {
            units += 1;
        }
    }
    units += run_cost(run_len, run_non_ascii);

    let structural = units;
    let density = chars.div_ceil(4);
    structural.max(density).max(1)
}

fn tokenize(text: &str) -> Vec<String> {
    token_re()
        .find_iter(&text.replace('-', " "))
        .map(|m| m.as_str().to_ascii_lowercase())
        .filter(|t| t.len() > 1 && !is_stopword(t))
        .collect()
}

fn is_stopword(term: &str) -> bool {
    matches!(
        term,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "does"
            | "have"
            | "has"
            | "from"
            | "into"
            | "which"
            | "what"
            | "where"
            | "when"
            | "shall"
            | "will"
            | "of"
            | "a"
            | "an"
    )
}

fn title_for_path(source_path: &str) -> String {
    let name = source_path
        .rsplit(&['/', '\\'][..])
        .next()
        .unwrap_or(source_path);
    let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(name);
    stem.replace(['_', '-'], " ")
}

fn norm(value: &str) -> String {
    Regex::new(r"[^a-z0-9]+")
        .unwrap()
        .replace_all(&value.to_ascii_lowercase(), " ")
        .trim()
        .to_string()
}

fn clean_heading(line: &str) -> String {
    line.trim().trim_start_matches('#').trim().to_string()
}

fn is_heading(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with('#')
        || Regex::new(r"(?i)^(section|article|clause|exhibit|schedule|addendum)\s+[A-Za-z0-9.\-]+")
            .unwrap()
            .is_match(trimmed)
        || Regex::new(r"^\d+(\.\d+)*\s+\S+").unwrap().is_match(trimmed)
}

/// Headings are a *document* concept. `is_heading` treats any line starting with
/// '#' as a heading, which matches an ordinary Python, Ruby, shell, YAML or TOML
/// comment as well as a shebang, so applying it to source code forced a chunk
/// boundary at every comment line. Source files get no heading detection.
///
/// Mirrors `HEADING_AWARE_EXTENSIONS` in entroly/context_receipts/ingest.py; the
/// two backends must agree on chunk boundaries, so the lists must match.
fn heading_aware_path(source_path: &str) -> bool {
    let lower = source_path.to_ascii_lowercase();
    [".txt", ".md", ".markdown", ".rst"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn parse_page(line: &str) -> Option<usize> {
    Regex::new(r"(?i)\bpage\s+(\d+)\b")
        .unwrap()
        .captures(line)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<usize>().ok())
}

fn paragraph_blocks(text: &str, detect_headings: bool) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut current = String::new();
    let mut start: Option<usize> = None;
    let mut heading: Option<String> = None;
    let mut page: Option<usize> = None;
    let mut offset = 0usize;

    // Trim by *offset* against the original text, never by rebuilding the
    // string. A block must stay addressable as text[start..end] so a byte range
    // can recover it exactly; `current.trim().to_string()` discarded the first
    // line's indentation while `start` still pointed before it, which both
    // altered the text and skewed every offset derived from it.
    fn flush(
        blocks: &mut Vec<Block>,
        text: &str,
        current: &mut String,
        start: &mut Option<usize>,
        heading: Option<String>,
        page: Option<usize>,
    ) {
        if let Some(s) = *start {
            let lead = current.len() - current.trim_start().len();
            let trail = current.len() - current.trim_end().len();
            let block_start = s + lead;
            let block_end = s + current.len() - trail;
            if block_end > block_start {
                blocks.push(Block {
                    text: text[block_start..block_end].to_string(),
                    start: block_start,
                    end: block_end,
                    heading,
                    page,
                });
            }
        }
        current.clear();
        *start = None;
    }

    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        if let Some(p) = parse_page(trimmed) {
            page = Some(p);
        }
        if line.contains('\u{000C}') {
            page = Some(page.unwrap_or(0) + line.matches('\u{000C}').count());
        }
        if detect_headings && !trimmed.is_empty() && is_heading(trimmed) {
            flush(
                &mut blocks,
                text,
                &mut current,
                &mut start,
                heading.clone(),
                page,
            );
            heading = Some(clean_heading(trimmed));
        }
        if trimmed.is_empty() {
            flush(
                &mut blocks,
                text,
                &mut current,
                &mut start,
                heading.clone(),
                page,
            );
        } else {
            if start.is_none() {
                start = Some(offset);
            }
            current.push_str(line);
        }
        offset += line.len();
    }
    flush(&mut blocks, text, &mut current, &mut start, heading, page);
    blocks
}

fn split_large_block(block: &Block, chunk_tokens: usize, overlap_tokens: usize) -> Vec<Block> {
    // `replace('-', " ")` is length-preserving for ASCII '-', so offsets into
    // `replaced` are valid offsets into `block.text`.
    let replaced = block.text.replace('-', " ");
    let token_matches: Vec<_> = token_re().find_iter(&replaced).collect();
    if token_matches.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let step = chunk_tokens.saturating_sub(overlap_tokens).max(1);
    let mut token_start = 0usize;
    while token_start < token_matches.len() {
        let token_end = (token_start + chunk_tokens).min(token_matches.len());
        let local_start = token_matches[token_start].start();
        let local_end = token_matches[token_end - 1].end();
        // Token boundaries come from a regex over the same string, so they are
        // already char boundaries; slice defensively anyway so a future change
        // degrades instead of panicking across the PyO3 boundary.
        if !block.text.is_char_boundary(local_start) || !block.text.is_char_boundary(local_end) {
            break;
        }
        out.push(Block {
            text: block.text[local_start..local_end].to_string(),
            start: block.start + local_start,
            end: block.start + local_end,
            heading: block.heading.clone(),
            page: block.page,
        });
        if token_end >= token_matches.len() {
            break;
        }
        token_start += step;
    }
    out
}

fn chunk_document(
    source_path: &str,
    text: &str,
    document_id: &str,
    doc_fingerprint: &str,
    chunk_tokens: usize,
    overlap_tokens: usize,
) -> Vec<DocumentChunk> {
    let mut raw = Vec::<Block>::new();
    let mut pending = 0usize;
    let mut start: Option<usize> = None;
    let mut end = 0usize;
    let mut heading: Option<String> = None;
    let mut page: Option<usize> = None;
    let mut tokens = 0usize;

    fn flush(
        raw: &mut Vec<Block>,
        source_text: &str,
        pending: &mut usize,
        start: &mut Option<usize>,
        end: usize,
        heading: Option<String>,
        page: Option<usize>,
    ) {
        // Splice the original span rather than rejoining the blocks. Pushing a
        // blank line between blocks inserted bytes where the source had none,
        // putting text in the chunk that existed nowhere in the file and so
        // could never be recovered.
        if *pending > 0 {
            if let Some(s) = *start {
                if end > s {
                    raw.push(Block {
                        text: source_text[s..end].to_string(),
                        start: s,
                        end,
                        heading,
                        page,
                    });
                }
            }
        }
        *pending = 0;
        *start = None;
    }

    for block in paragraph_blocks(text, heading_aware_path(source_path)) {
        let btokens = estimate_tokens(&block.text);
        if btokens > chunk_tokens {
            flush(
                &mut raw,
                text,
                &mut pending,
                &mut start,
                end,
                heading.clone(),
                page,
            );
            tokens = 0;
            raw.extend(split_large_block(&block, chunk_tokens, overlap_tokens));
            continue;
        }
        if pending > 0 && tokens + btokens > chunk_tokens {
            flush(
                &mut raw,
                text,
                &mut pending,
                &mut start,
                end,
                heading.clone(),
                page,
            );
            tokens = 0;
        }
        if start.is_none() {
            start = Some(block.start);
            heading = block.heading.clone();
            page = block.page;
        }
        pending += 1;
        end = block.end;
        tokens += btokens;
    }
    flush(&mut raw, text, &mut pending, &mut start, end, heading, page);

    let mut out = Vec::new();
    let title = title_for_path(source_path);
    let source_sha256 = byte_digest(text.as_bytes());
    let mut running = 0usize;
    for (idx, block) in raw.into_iter().enumerate() {
        let count = estimate_tokens(&block.text);
        let chunk_fp = text_fingerprint(&format!(
            "{}\n{}:{}\n{}",
            doc_fingerprint, block.start, block.end, block.text
        ));
        let chunk_id_hash = stable_hash(&format!(
            "{}:{}:{}:{}",
            document_id, block.start, block.end, chunk_fp
        ))
        .unwrap_or_else(|_| sha256_hex(block.text.as_bytes()));
        out.push(DocumentChunk {
            chunk_id: format!("chk_{}", &chunk_id_hash[..12]),
            document_id: document_id.to_string(),
            source_path: source_path.to_string(),
            title: title.clone(),
            section_heading: block.heading,
            page_number: block.page,
            chunk_index: idx,
            byte_start: block.start,
            byte_end: block.end,
            token_start: running,
            token_end: running + count,
            token_count: count,
            fingerprint: chunk_fp,
            fragment_sha256: byte_digest(block.text.as_bytes()),
            source_sha256: source_sha256.clone(),
            text: block.text,
        });
        running += count;
    }
    out
}

pub fn ingest_documents(
    mut documents: Vec<(String, String)>,
    chunk_tokens: usize,
    overlap_tokens: usize,
) -> ContextIndex {
    documents.sort_by(|a, b| a.0.cmp(&b.0));
    let limit = chunk_tokens.max(40);
    let mut records = Vec::new();
    let mut chunks = Vec::new();
    let mut source_fingerprints = BTreeMap::new();

    for (source_path, text) in documents {
        let doc_fp = text_fingerprint(&text);
        let doc_hash = stable_hash(&format!("{}:{}", source_path, doc_fp))
            .unwrap_or_else(|_| sha256_hex(source_path.as_bytes()));
        let doc_id = format!("doc_{}", &doc_hash[..12]);
        let doc_chunks =
            chunk_document(&source_path, &text, &doc_id, &doc_fp, limit, overlap_tokens);
        source_fingerprints.insert(source_path.clone(), doc_fp.clone());
        records.push(DocumentRecord {
            document_id: doc_id,
            source_path: source_path.clone(),
            title: title_for_path(&source_path),
            fingerprint: doc_fp,
            token_count: estimate_tokens(&text),
            byte_count: text.len(),
            chunk_ids: doc_chunks.iter().map(|c| c.chunk_id.clone()).collect(),
            source_sha256: byte_digest(text.as_bytes()),
        });
        chunks.extend(doc_chunks);
    }

    ContextIndex {
        schema_version: SCHEMA_VERSION.to_string(),
        documents: records,
        chunks,
        chunk_token_limit: limit,
        chunk_overlap: overlap_tokens,
        source_fingerprints,
    }
}

fn rank_chunks(index: &ContextIndex, query: &str) -> Vec<RankedChunk> {
    let query_terms = tokenize(query);
    let mut tokenized: HashMap<String, Vec<String>> = HashMap::new();
    let mut df: HashMap<String, usize> = HashMap::new();
    for chunk in &index.chunks {
        let terms = tokenize(&chunk.text);
        for term in terms.iter().cloned().collect::<HashSet<_>>() {
            *df.entry(term).or_insert(0) += 1;
        }
        tokenized.insert(chunk.chunk_id.clone(), terms);
    }
    let doc_count = index.chunks.len().max(1) as f64;
    let avg_len = tokenized.values().map(|v| v.len()).sum::<usize>() as f64 / doc_count.max(1.0);
    let mut ranked = Vec::new();

    for chunk in &index.chunks {
        let terms = tokenized.get(&chunk.chunk_id).cloned().unwrap_or_default();
        let mut tf: HashMap<String, usize> = HashMap::new();
        for term in &terms {
            *tf.entry(term.clone()).or_insert(0) += 1;
        }
        let mut lexical = 0.0f64;
        let mut matched = BTreeSet::<String>::new();
        let doc_len = terms.len().max(1) as f64;
        let heading = chunk
            .section_heading
            .clone()
            .unwrap_or_default()
            .to_ascii_lowercase();
        let path = chunk.source_path.to_ascii_lowercase();
        for term in &query_terms {
            let freq = *tf.get(term).unwrap_or(&0) as f64;
            let in_heading = heading.contains(term);
            let in_path = path.contains(term);
            if freq > 0.0 || in_heading || in_path {
                matched.insert(term.clone());
            }
            let dfi = *df.get(term).unwrap_or(&0) as f64;
            let idf = ((doc_count - dfi + 0.5) / (dfi + 0.5) + 1.0).ln();
            if freq > 0.0 {
                lexical += idf
                    * ((freq * 2.2)
                        / (freq + 1.2 * (1.0 - 0.75 + 0.75 * doc_len / avg_len.max(1.0))));
            }
            if in_heading {
                lexical += idf * 2.5;
            }
            if in_path {
                lexical += idf * 1.5;
            }
        }
        let coverage = matched.len() as f64 / query_terms.len().max(1) as f64;
        lexical *= 1.0 + coverage;
        let mut reasons = Vec::new();
        if !matched.is_empty() {
            reasons.push(format!(
                "lexical match: {}",
                matched
                    .iter()
                    .take(8)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let heading_hits: Vec<_> = query_terms
            .iter()
            .filter(|t| heading.contains(*t))
            .cloned()
            .collect();
        if !heading_hits.is_empty() {
            reasons.push(format!(
                "section heading match: {}",
                heading_hits.join(", ")
            ));
        }
        let lower = chunk.text.to_ascii_lowercase();
        if ["as defined in", "subject to", "pursuant to", "see section"]
            .iter()
            .any(|p| lower.contains(p))
        {
            reasons.push("contains explicit dependency/reference language".to_string());
        }
        if reasons.is_empty() {
            reasons.push("low lexical overlap; retained as lower-ranked candidate".to_string());
        }
        ranked.push(RankedChunk {
            chunk_id: chunk.chunk_id.clone(),
            lexical_score: round6(lexical),
            semantic_score: 0.0,
            rerank_score: 0.0,
            final_score: round6(lexical),
            reasons,
        });
    }
    ranked.sort_by(|a, b| {
        b.final_score
            .partial_cmp(&a.final_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });
    ranked
}

fn defined_terms(chunk: &DocumentChunk) -> Vec<String> {
    let mut terms = Vec::new();
    let quoted =
        Regex::new(r#"(?i)"([^"]{2,80})"\s+(means|shall mean|is defined as|refers to)\b"#).unwrap();
    for cap in quoted.captures_iter(&chunk.text) {
        if let Some(term) = cap.get(1) {
            terms.push(norm(term.as_str()));
        }
    }
    let alias =
        Regex::new(r#"(?i)\b([A-Z][A-Za-z0-9 \-]{2,80})\s+\(the\s+"([^"]{2,80})"\)"#).unwrap();
    for cap in alias.captures_iter(&chunk.text) {
        if let Some(term) = cap.get(2) {
            terms.push(norm(term.as_str()));
        }
    }
    terms.sort();
    terms.dedup();
    terms.into_iter().filter(|t| t.len() >= 2).collect()
}

fn resolve_heading<'a>(
    chunks: &'a [DocumentChunk],
    label: &str,
    source_chunk_id: &str,
) -> Option<&'a DocumentChunk> {
    let normalized = norm(label);
    if normalized.is_empty() {
        return None;
    }
    chunks.iter().find(|chunk| {
        chunk.chunk_id != source_chunk_id
            && (norm(chunk.section_heading.as_deref().unwrap_or("")).contains(&normalized)
                || norm(&chunk.source_path).contains(&normalized)
                || norm(&chunk.text.chars().take(300).collect::<String>()).contains(&normalized))
    })
}

fn detect_dependencies(index: &ContextIndex) -> Vec<DependencyLink> {
    let mut term_defs: HashMap<String, Vec<&DocumentChunk>> = HashMap::new();
    for chunk in &index.chunks {
        for term in defined_terms(chunk) {
            term_defs.entry(term).or_default().push(chunk);
        }
    }
    let mut links = Vec::<DependencyLink>::new();
    let mut seen = HashSet::<String>::new();

    for chunk in &index.chunks {
        let lower = norm(&chunk.text);
        for (term, defs) in &term_defs {
            if lower.contains(term) && defs.iter().all(|d| d.chunk_id != chunk.chunk_id) {
                push_dependency(
                    &mut links,
                    &mut seen,
                    chunk,
                    defs.first().copied(),
                    "defined_term",
                    term,
                );
            }
        }
        for (relation, pattern) in [
            (
                "defined_in",
                r"(?i)\bas defined in\s+((section|clause|article|exhibit|schedule|addendum)\s+[A-Za-z0-9.\-]+)",
            ),
            (
                "subject_to",
                r"(?i)\bsubject to\s+((section|clause|article|exhibit|schedule|addendum)\s+[A-Za-z0-9.\-]+)",
            ),
            (
                "pursuant_to",
                r"(?i)\bpursuant to\s+((section|clause|article|exhibit|schedule|addendum)\s+[A-Za-z0-9.\-]+)",
            ),
            (
                "see_reference",
                r"(?i)\bsee\s+((section|clause|article|exhibit|schedule|addendum)\s+[A-Za-z0-9.\-]+)",
            ),
            (
                "structural_reference",
                r"(?i)\b(section|clause|article|exhibit|schedule|addendum)\s+([A-Za-z0-9.\-]+)",
            ),
        ] {
            let re = Regex::new(pattern).unwrap();
            for cap in re.captures_iter(&chunk.text) {
                let evidence = if relation == "structural_reference" {
                    format!(
                        "{} {}",
                        cap.get(1).unwrap().as_str(),
                        cap.get(2).unwrap().as_str()
                    )
                } else {
                    cap.get(1).unwrap().as_str().to_string()
                };
                if relation == "structural_reference"
                    && norm(chunk.section_heading.as_deref().unwrap_or(""))
                        .contains(&norm(&evidence))
                {
                    continue;
                }
                let target = resolve_heading(&index.chunks, &evidence, &chunk.chunk_id);
                push_dependency(&mut links, &mut seen, chunk, target, relation, &evidence);
            }
        }
    }
    links
}

fn push_dependency(
    links: &mut Vec<DependencyLink>,
    seen: &mut HashSet<String>,
    source: &DocumentChunk,
    target: Option<&DocumentChunk>,
    relation: &str,
    evidence: &str,
) {
    let key = format!(
        "{}:{}:{}:{}",
        source.chunk_id,
        target.map(|t| t.chunk_id.as_str()).unwrap_or(""),
        relation,
        evidence.to_ascii_lowercase()
    );
    if !seen.insert(key) {
        return;
    }
    links.push(DependencyLink {
        source_chunk_id: source.chunk_id.clone(),
        target_chunk_id: target.map(|t| t.chunk_id.clone()),
        relation_type: relation.to_string(),
        evidence: evidence.chars().take(160).collect(),
        source_document_id: source.document_id.clone(),
        target_document_id: target.map(|t| t.document_id.clone()),
        resolved: target.is_some(),
        warning: if target.is_some() {
            None
        } else {
            Some(format!(
                "Unresolved reference: {}",
                evidence.chars().take(80).collect::<String>()
            ))
        },
    });
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    a.intersection(b).count() as f64 / a.union(b).count().max(1) as f64
}

fn is_redundant(
    candidate: &str,
    selected_ids: &[String],
    token_sets: &HashMap<String, HashSet<String>>,
) -> bool {
    let Some(candidate_set) = token_sets.get(candidate) else {
        return false;
    };
    selected_ids
        .iter()
        .filter_map(|sid| token_sets.get(sid))
        .any(|selected| jaccard(candidate_set, selected) >= 0.82)
}

fn preview(text: &str) -> String {
    let compact = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= 240 {
        compact
    } else {
        format!("{}...", compact.chars().take(237).collect::<String>())
    }
}

fn dependency_closure(
    root_chunk_id: &str,
    chunks: &HashMap<String, &DocumentChunk>,
    deps_by_source: &HashMap<String, Vec<&DependencyLink>>,
) -> (Vec<String>, Vec<String>) {
    let mut ordered = vec![root_chunk_id.to_string()];
    let mut seen = HashSet::from([root_chunk_id.to_string()]);
    let mut pending = VecDeque::from([root_chunk_id.to_string()]);
    let mut warnings = Vec::<String>::new();

    while let Some(source_id) = pending.pop_front() {
        let mut dependencies = deps_by_source.get(&source_id).cloned().unwrap_or_default();
        dependencies.sort_by(|left, right| {
            (
                left.relation_type.as_str(),
                left.target_chunk_id.as_deref().unwrap_or(""),
                left.evidence.as_str(),
            )
                .cmp(&(
                    right.relation_type.as_str(),
                    right.target_chunk_id.as_deref().unwrap_or(""),
                    right.evidence.as_str(),
                ))
        });

        for dependency in dependencies {
            if let Some(target_id) = dependency.target_chunk_id.as_deref() {
                if chunks.contains_key(target_id) {
                    if seen.insert(target_id.to_string()) {
                        ordered.push(target_id.to_string());
                        pending.push_back(target_id.to_string());
                    }
                    continue;
                }
            }

            warnings.push(dependency.warning.clone().unwrap_or_else(|| {
                format!(
                    "Unresolved dependency from {}: {}",
                    source_id,
                    dependency
                        .target_chunk_id
                        .as_deref()
                        .unwrap_or(&dependency.evidence)
                )
            }));
        }
    }

    warnings.sort();
    warnings.dedup();
    (ordered, warnings)
}

fn selection_plan_is_better(candidate: &SelectionPlan, incumbent: &SelectionPlan) -> bool {
    if candidate.objective_score > incumbent.objective_score + SCORE_EPSILON {
        return true;
    }
    if incumbent.objective_score > candidate.objective_score + SCORE_EPSILON {
        return false;
    }
    if candidate.token_count != incumbent.token_count {
        return candidate.token_count < incumbent.token_count;
    }
    candidate.selected_root_ids < incumbent.selected_root_ids
}

fn materialize_selection_plan(
    root_ids: &HashSet<String>,
    positive_roots: &[&RankedChunk],
    tables: &SelectionTables<'_, '_>,
    token_budget: usize,
    optimizer: &'static str,
    exact: bool,
) -> Option<SelectionPlan> {
    let chunks = tables.chunks;
    let token_sets = tables.token_sets;
    let closure_cache = tables.closure_cache;
    let positive_scores = tables.positive_scores;
    let mut selected_ids = Vec::<String>::new();
    let mut selected_set = HashSet::<String>::new();
    let mut selected_root_ids = Vec::<String>::new();
    let mut selected_tokens = 0usize;

    for rank in positive_roots {
        if !root_ids.contains(&rank.chunk_id) {
            continue;
        }
        if !selected_set.contains(&rank.chunk_id)
            && is_redundant(&rank.chunk_id, &selected_ids, token_sets)
        {
            return None;
        }
        let bundle_ids = &closure_cache
            .get(&rank.chunk_id)
            .expect("positive root closure is cached")
            .0;
        let new_ids = bundle_ids
            .iter()
            .filter(|chunk_id| !selected_set.contains(*chunk_id))
            .cloned()
            .collect::<Vec<_>>();
        let new_tokens = new_ids
            .iter()
            .map(|chunk_id| {
                chunks
                    .get(chunk_id)
                    .expect("dependency closure only contains known chunks")
                    .token_count
            })
            .sum::<usize>();
        if selected_tokens.saturating_add(new_tokens) > token_budget {
            return None;
        }
        selected_root_ids.push(rank.chunk_id.clone());
        for chunk_id in new_ids {
            selected_tokens += chunks
                .get(&chunk_id)
                .expect("dependency closure only contains known chunks")
                .token_count;
            selected_set.insert(chunk_id.clone());
            selected_ids.push(chunk_id);
        }
    }

    let objective_score = round6(
        selected_ids
            .iter()
            .map(|chunk_id| positive_scores.get(chunk_id).copied().unwrap_or(0.0))
            .sum(),
    );
    Some(SelectionPlan {
        selected_ids,
        selected_root_ids,
        token_count: selected_tokens,
        objective_score,
        optimizer,
        exact,
    })
}

fn rank_order_selection_plan(
    positive_roots: &[&RankedChunk],
    chunks: &HashMap<String, &DocumentChunk>,
    token_sets: &HashMap<String, HashSet<String>>,
    closure_cache: &HashMap<String, (Vec<String>, Vec<String>)>,
    positive_scores: &HashMap<String, f64>,
    token_budget: usize,
) -> SelectionPlan {
    let mut selected_ids = Vec::<String>::new();
    let mut selected_set = HashSet::<String>::new();
    let mut selected_roots = HashSet::<String>::new();
    let mut selected_tokens = 0usize;
    for rank in positive_roots {
        if selected_set.contains(&rank.chunk_id) {
            selected_roots.insert(rank.chunk_id.clone());
            continue;
        }
        if is_redundant(&rank.chunk_id, &selected_ids, token_sets) {
            continue;
        }
        let bundle_ids = &closure_cache
            .get(&rank.chunk_id)
            .expect("positive root closure is cached")
            .0;
        let new_ids = bundle_ids
            .iter()
            .filter(|chunk_id| !selected_set.contains(*chunk_id))
            .cloned()
            .collect::<Vec<_>>();
        let new_tokens = new_ids
            .iter()
            .map(|chunk_id| {
                chunks
                    .get(chunk_id)
                    .expect("dependency closure only contains known chunks")
                    .token_count
            })
            .sum::<usize>();
        if selected_tokens.saturating_add(new_tokens) > token_budget {
            continue;
        }
        selected_roots.insert(rank.chunk_id.clone());
        for chunk_id in new_ids {
            selected_tokens += chunks
                .get(&chunk_id)
                .expect("dependency closure only contains known chunks")
                .token_count;
            selected_set.insert(chunk_id.clone());
            selected_ids.push(chunk_id);
        }
    }
    let tables = SelectionTables {
        chunks,
        token_sets,
        closure_cache,
        positive_scores,
    };
    materialize_selection_plan(
        &selected_roots,
        positive_roots,
        &tables,
        token_budget,
        "rank_order_atomic_greedy",
        false,
    )
    .expect("rank-order greedy plan must remain feasible")
}

fn marginal_density_selection_plan(
    positive_roots: &[&RankedChunk],
    chunks: &HashMap<String, &DocumentChunk>,
    token_sets: &HashMap<String, HashSet<String>>,
    closure_cache: &HashMap<String, (Vec<String>, Vec<String>)>,
    positive_scores: &HashMap<String, f64>,
    token_budget: usize,
) -> Option<SelectionPlan> {
    let mut selected_ids = Vec::<String>::new();
    let mut selected_set = HashSet::<String>::new();
    let mut selected_roots = HashSet::<String>::new();
    let mut selected_tokens = 0usize;
    let mut remaining = (0..positive_roots.len()).collect::<Vec<_>>();

    while !remaining.is_empty() {
        let mut best: Option<(usize, usize, f64, f64, String)> = None;
        for (remaining_position, root_position) in remaining.iter().copied().enumerate() {
            let rank = positive_roots[root_position];
            if !selected_set.contains(&rank.chunk_id)
                && is_redundant(&rank.chunk_id, &selected_ids, token_sets)
            {
                continue;
            }
            let bundle_ids = &closure_cache
                .get(&rank.chunk_id)
                .expect("positive root closure is cached")
                .0;
            let new_ids = bundle_ids
                .iter()
                .filter(|chunk_id| !selected_set.contains(*chunk_id))
                .collect::<Vec<_>>();
            let new_tokens = new_ids
                .iter()
                .map(|chunk_id| {
                    chunks
                        .get(*chunk_id)
                        .expect("dependency closure only contains known chunks")
                        .token_count
                })
                .sum::<usize>();
            if selected_tokens.saturating_add(new_tokens) > token_budget {
                continue;
            }
            let marginal_score = new_ids
                .iter()
                .map(|chunk_id| positive_scores.get(*chunk_id).copied().unwrap_or(0.0))
                .sum::<f64>();
            let density = if new_tokens > 0 {
                marginal_score / new_tokens as f64
            } else if marginal_score > 0.0 {
                f64::INFINITY
            } else {
                0.0
            };
            let candidate = (
                remaining_position,
                root_position,
                density,
                marginal_score,
                rank.chunk_id.clone(),
            );
            let replace = best.as_ref().is_none_or(|incumbent| {
                density > incumbent.2 + SCORE_EPSILON
                    || ((density - incumbent.2).abs() <= SCORE_EPSILON
                        && (marginal_score > incumbent.3 + SCORE_EPSILON
                            || ((marginal_score - incumbent.3).abs() <= SCORE_EPSILON
                                && (root_position < incumbent.1
                                    || (root_position == incumbent.1
                                        && rank.chunk_id < incumbent.4)))))
            });
            if replace {
                best = Some(candidate);
            }
        }

        let Some((remaining_position, root_position, _, _, _)) = best else {
            break;
        };
        remaining.remove(remaining_position);
        let rank = positive_roots[root_position];
        if selected_set.contains(&rank.chunk_id) {
            selected_roots.insert(rank.chunk_id.clone());
            continue;
        }
        let bundle_ids = &closure_cache
            .get(&rank.chunk_id)
            .expect("positive root closure is cached")
            .0;
        let new_ids = bundle_ids
            .iter()
            .filter(|chunk_id| !selected_set.contains(*chunk_id))
            .cloned()
            .collect::<Vec<_>>();
        selected_roots.insert(rank.chunk_id.clone());
        for chunk_id in new_ids {
            selected_tokens += chunks
                .get(&chunk_id)
                .expect("dependency closure only contains known chunks")
                .token_count;
            selected_set.insert(chunk_id.clone());
            selected_ids.push(chunk_id);
        }
    }

    let tables = SelectionTables {
        chunks,
        token_sets,
        closure_cache,
        positive_scores,
    };
    // Replaying the roots in rank order re-runs the redundancy check against a
    // different partial selection, so it can reject a root the greedy kept.
    // The caller then falls back to the rank-order plan.
    materialize_selection_plan(
        &selected_roots,
        positive_roots,
        &tables,
        token_budget,
        "marginal_density_atomic_greedy",
        false,
    )
}

fn fractional_relaxed_upper_bound(
    chunks: &HashMap<String, &DocumentChunk>,
    positive_roots: &[&RankedChunk],
    token_budget: usize,
) -> f64 {
    let mut total = 0.0;
    let mut candidates = Vec::<(f64, f64, String, usize)>::new();
    for rank in positive_roots {
        let Some(chunk) = chunks.get(&rank.chunk_id) else {
            continue;
        };
        let score = round6(rank.final_score.max(0.0));
        if score <= 0.0 {
            continue;
        }
        if chunk.token_count == 0 {
            total += score;
        } else {
            candidates.push((
                score / chunk.token_count as f64,
                score,
                rank.chunk_id.clone(),
                chunk.token_count,
            ));
        }
    }
    candidates.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| right.1.total_cmp(&left.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    let mut remaining = token_budget;
    for (_, score, _, cost) in candidates {
        if remaining == 0 {
            break;
        }
        let used = remaining.min(cost);
        total += score * used as f64 / cost as f64;
        remaining -= used;
    }
    round6(total)
}

fn select_context(
    index: &ContextIndex,
    ranked: &[RankedChunk],
    deps: &[DependencyLink],
    token_budget: usize,
) -> (
    Vec<SelectedContextItem>,
    Vec<OmittedContextItem>,
    Vec<String>,
    Value,
) {
    let chunks: HashMap<String, &DocumentChunk> = index
        .chunks
        .iter()
        .map(|c| (c.chunk_id.clone(), c))
        .collect();
    let ranks: HashMap<String, &RankedChunk> =
        ranked.iter().map(|r| (r.chunk_id.clone(), r)).collect();
    let mut deps_by_source: HashMap<String, Vec<&DependencyLink>> = HashMap::new();
    for dep in deps {
        deps_by_source
            .entry(dep.source_chunk_id.clone())
            .or_default()
            .push(dep);
    }
    let token_sets: HashMap<String, HashSet<String>> = index
        .chunks
        .iter()
        .map(|c| (c.chunk_id.clone(), tokenize(&c.text).into_iter().collect()))
        .collect();
    let positive_roots = ranked
        .iter()
        .filter(|rank| rank.final_score > 0.0 && chunks.contains_key(&rank.chunk_id))
        .collect::<Vec<_>>();
    let positive_scores = positive_roots
        .iter()
        .map(|rank| (rank.chunk_id.clone(), round6(rank.final_score.max(0.0))))
        .collect::<HashMap<_, _>>();
    let closure_cache = index
        .chunks
        .iter()
        .map(|chunk| {
            (
                chunk.chunk_id.clone(),
                dependency_closure(&chunk.chunk_id, &chunks, &deps_by_source),
            )
        })
        .collect::<HashMap<_, _>>();
    let rank_plan = rank_order_selection_plan(
        &positive_roots,
        &chunks,
        &token_sets,
        &closure_cache,
        &positive_scores,
        token_budget,
    );
    let selection_tables = SelectionTables {
        chunks: &chunks,
        token_sets: &token_sets,
        closure_cache: &closure_cache,
        positive_scores: &positive_scores,
    };
    let plan = if positive_roots.len() <= EXACT_CLOSED_SET_ROOT_LIMIT {
        let mut best = SelectionPlan {
            selected_ids: Vec::new(),
            selected_root_ids: Vec::new(),
            token_count: 0,
            objective_score: 0.0,
            optimizer: "exact_dependency_closed_enumeration",
            exact: true,
        };
        let limit = 1usize << positive_roots.len();
        for mask in 1..limit {
            let root_ids = positive_roots
                .iter()
                .enumerate()
                .filter(|(position, _)| mask & (1usize << position) != 0)
                .map(|(_, rank)| rank.chunk_id.clone())
                .collect::<HashSet<_>>();
            if let Some(candidate) = materialize_selection_plan(
                &root_ids,
                &positive_roots,
                &selection_tables,
                token_budget,
                "exact_dependency_closed_enumeration",
                true,
            ) {
                if selection_plan_is_better(&candidate, &best) {
                    best = candidate;
                }
            }
        }
        best
    } else {
        let density_plan = marginal_density_selection_plan(
            &positive_roots,
            &chunks,
            &token_sets,
            &closure_cache,
            &positive_scores,
            token_budget,
        );
        let selected = match density_plan {
            Some(density_plan) if selection_plan_is_better(&density_plan, &rank_plan) => {
                density_plan
            }
            _ => rank_plan.clone(),
        };
        SelectionPlan {
            selected_ids: selected.selected_ids,
            selected_root_ids: selected.selected_root_ids,
            token_count: selected.token_count,
            objective_score: selected.objective_score,
            optimizer: "best_of_rank_and_marginal_density",
            exact: false,
        }
    };

    let selected_ids = plan.selected_ids.clone();
    let selected_set = selected_ids.iter().cloned().collect::<HashSet<_>>();
    let selected_tokens = plan.token_count;
    let mut warnings = Vec::<String>::new();
    for root_id in &plan.selected_root_ids {
        warnings.extend(
            closure_cache
                .get(root_id)
                .expect("selected root closure is cached")
                .1
                .clone(),
        );
    }
    for rank in &positive_roots {
        if selected_set.contains(&rank.chunk_id) {
            continue;
        }
        let bundle_ids = &closure_cache
            .get(&rank.chunk_id)
            .expect("positive root closure is cached")
            .0;
        let missing_tokens = bundle_ids
            .iter()
            .filter(|chunk_id| !selected_set.contains(*chunk_id))
            .map(|chunk_id| {
                chunks
                    .get(chunk_id)
                    .expect("dependency closure only contains known chunks")
                    .token_count
            })
            .sum::<usize>();
        if bundle_ids.len() > 1 && selected_tokens.saturating_add(missing_tokens) > token_budget {
            warnings.push(format!(
                "Dependency bundle omitted atomically due to budget: {} requires {} token(s) \
                 including {} resolved dependency chunk(s), {} remain.",
                rank.chunk_id,
                missing_tokens,
                bundle_ids.len().saturating_sub(1),
                token_budget.saturating_sub(selected_tokens)
            ));
        }
    }

    let mut selected = Vec::new();
    for chunk_id in &selected_ids {
        let chunk = chunks.get(chunk_id).unwrap();
        let rank = ranks.get(chunk_id);
        let source_deps = deps_by_source.get(chunk_id).cloned().unwrap_or_default();
        selected.push(SelectedContextItem {
            chunk_id: chunk.chunk_id.clone(),
            source_path: chunk.source_path.clone(),
            section_heading: chunk.section_heading.clone(),
            page_number: chunk.page_number,
            byte_start: chunk.byte_start,
            byte_end: chunk.byte_end,
            token_start: chunk.token_start,
            token_end: chunk.token_end,
            token_count: chunk.token_count,
            score: rank.map(|r| r.final_score).unwrap_or(0.0),
            reasons: rank
                .map(|r| r.reasons.clone())
                .unwrap_or_else(|| vec!["included as dependency".to_string()]),
            dependencies_included: source_deps
                .iter()
                .filter_map(|d| d.target_chunk_id.clone())
                .filter(|id| selected_set.contains(id))
                .collect(),
            dependencies_missing: source_deps
                .iter()
                .filter(|d| {
                    d.target_chunk_id
                        .as_ref()
                        .map(|id| !selected_set.contains(id))
                        .unwrap_or(true)
                })
                .map(|d| {
                    d.target_chunk_id
                        .clone()
                        .unwrap_or_else(|| d.evidence.clone())
                })
                .collect(),
            fingerprint: chunk.fingerprint.clone(),
            text: chunk.text.clone(),
            fragment_sha256: chunk.fragment_sha256.clone(),
            source_sha256: chunk.source_sha256.clone(),
        });
    }

    let mut omitted = Vec::new();
    for rank in ranked {
        if selected_set.contains(&rank.chunk_id) {
            continue;
        }
        let Some(chunk) = chunks.get(&rank.chunk_id) else {
            continue;
        };
        // With nothing selected there is no "selected context" to be ranked
        // below, and the budget did not bind either -- selection failed closed
        // on relevance. Saying anything else misattributes the omission, and
        // the Python selector carries the identical branch: these two strings
        // are a cross-backend contract, so they move together or not at all.
        let mut reason = if selected_ids.is_empty() {
            "no_relevant_match_selection_failed_closed".to_string()
        } else {
            "lower ranked than selected context under token budget".to_string()
        };
        if !selected_ids.is_empty() && selected_tokens + chunk.token_count > token_budget {
            reason = "budget_limit".to_string();
        }
        if is_redundant(&rank.chunk_id, &selected_ids, &token_sets) {
            reason = "redundant_with_selected_context".to_string();
        }
        if selected_ids.iter().any(|sid| {
            let selected_chunk = chunks.get(sid).unwrap();
            selected_chunk.document_id == chunk.document_id
                && selected_chunk.chunk_index.abs_diff(chunk.chunk_index) == 1
        }) {
            reason = "nearby_relevant_context_omitted_due_to_budget".to_string();
            warnings.push(format!(
                "Nearby relevant chunk omitted: {} from {}",
                chunk.chunk_id, chunk.source_path
            ));
        }
        let (bundle_ids, _) = dependency_closure(&rank.chunk_id, &chunks, &deps_by_source);
        let missing_bundle_tokens = bundle_ids
            .iter()
            .filter(|chunk_id| !selected_set.contains(*chunk_id))
            .filter_map(|chunk_id| chunks.get(chunk_id))
            .map(|chunk| chunk.token_count)
            .sum::<usize>();
        if bundle_ids.len() > 1
            && selected_tokens.saturating_add(missing_bundle_tokens) > token_budget
        {
            reason = "dependency_bundle_exceeds_budget".to_string();
        } else if deps.iter().any(|d| {
            d.target_chunk_id.as_deref() == Some(&rank.chunk_id)
                && selected_set.contains(&d.source_chunk_id)
        }) {
            reason = "dependency_not_included_due_to_budget".to_string();
        }
        omitted.push(OmittedContextItem {
            chunk_id: chunk.chunk_id.clone(),
            source_path: chunk.source_path.clone(),
            section_heading: chunk.section_heading.clone(),
            page_number: chunk.page_number,
            token_count: chunk.token_count,
            score: rank.final_score,
            reasons: rank.reasons.clone(),
            omission_reason: reason,
            fingerprint: chunk.fingerprint.clone(),
            text_preview: preview(&chunk.text),
            byte_start: chunk.byte_start,
            byte_end: chunk.byte_end,
            fragment_sha256: chunk.fragment_sha256.clone(),
            source_sha256: chunk.source_sha256.clone(),
        });
        if omitted.len() >= 20 {
            break;
        }
    }
    if selected.is_empty() {
        if ranked.iter().any(|rank| rank.final_score > 0.0) {
            warnings.push("No chunks fit inside the token budget.".to_string());
            warnings.push(
                "Relevant chunks were found, but none fit inside the token budget.".to_string(),
            );
        } else {
            warnings
                .push("No relevant chunks matched the query; selection failed closed.".to_string());
        }
    }
    let unresolved = deps.iter().filter(|d| !d.resolved).count();
    if unresolved > 0 {
        warnings.push(format!(
            "{} dependency reference(s) could not be resolved to an ingested chunk.",
            unresolved
        ));
    }

    let remaining_budget = token_budget.saturating_sub(selected_tokens);
    let mut recovery_frontier = Vec::<(bool, f64, f64, usize, String, Value)>::new();
    for rank in &positive_roots {
        if selected_set.contains(&rank.chunk_id) {
            continue;
        }
        let bundle_ids = &closure_cache
            .get(&rank.chunk_id)
            .expect("positive root closure is cached")
            .0;
        let missing_ids = bundle_ids
            .iter()
            .filter(|chunk_id| !selected_set.contains(*chunk_id))
            .cloned()
            .collect::<Vec<_>>();
        let missing_tokens = missing_ids
            .iter()
            .map(|chunk_id| {
                chunks
                    .get(chunk_id)
                    .expect("dependency closure only contains known chunks")
                    .token_count
            })
            .sum::<usize>();
        let marginal_score = round6(
            missing_ids
                .iter()
                .map(|chunk_id| positive_scores.get(chunk_id).copied().unwrap_or(0.0))
                .sum(),
        );
        let density = if missing_tokens > 0 {
            marginal_score / missing_tokens as f64
        } else if marginal_score > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let digest_bound = bundle_ids.iter().all(|chunk_id| {
            let chunk = chunks
                .get(chunk_id)
                .expect("dependency closure only contains known chunks");
            !chunk.fragment_sha256.is_empty() && !chunk.source_sha256.is_empty()
        });
        let bundle_payload = serde_json::json!({
            "chunk_ids": bundle_ids,
            "missing_chunk_ids": &missing_ids,
            "root_chunk_id": rank.chunk_id,
        });
        let bundle_sha256 =
            stable_hash(&bundle_payload).expect("selection bundle payload is serializable");
        let value = serde_json::json!({
            "root_chunk_id": rank.chunk_id,
            "chunk_ids": bundle_ids,
            "missing_chunk_ids": missing_ids,
            "missing_tokens": missing_tokens,
            "marginal_score": marginal_score,
            "marginal_density": if density.is_infinite() {
                Value::String("infinite".to_string())
            } else {
                serde_json::json!(round6(density))
            },
            "fits_remaining_budget": missing_tokens <= remaining_budget,
            "source_spans_digest_bound": digest_bound,
            "bundle_sha256": bundle_sha256,
        });
        recovery_frontier.push((
            density.is_infinite(),
            density,
            marginal_score,
            missing_tokens,
            rank.chunk_id.clone(),
            value,
        ));
    }
    recovery_frontier.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| right.1.total_cmp(&left.1))
            .then_with(|| right.2.total_cmp(&left.2))
            .then_with(|| left.3.cmp(&right.3))
            .then_with(|| left.4.cmp(&right.4))
    });
    let recovery_values = recovery_frontier
        .into_iter()
        .take(8)
        .map(|item| item.5)
        .collect::<Vec<_>>();

    let closure_satisfied = selected_ids.iter().all(|chunk_id| {
        closure_cache
            .get(chunk_id)
            .expect("selected chunk closure is cached")
            .0
            .iter()
            .all(|dependency_id| selected_set.contains(dependency_id))
    });
    let selected_spans_digest_bound = selected_ids.iter().all(|chunk_id| {
        let chunk = chunks
            .get(chunk_id)
            .expect("selected chunk exists in the index");
        !chunk.fragment_sha256.is_empty() && !chunk.source_sha256.is_empty()
    });
    let relaxed_upper_bound =
        fractional_relaxed_upper_bound(&chunks, &positive_roots, token_budget);
    let certified_upper_bound = if plan.exact {
        plan.objective_score
    } else {
        relaxed_upper_bound
    };
    let mut certificate = serde_json::json!({
        "schema": "entroly.selection-certificate.v1",
        "optimizer": plan.optimizer,
        "optimality": if plan.exact {
            "exact_for_internal_relevance_objective"
        } else {
            "heuristic_with_relaxed_upper_bound"
        },
        "objective": {
            "name": "sum_positive_final_score",
            "scope": "retrieval score only; not answer quality",
            "constraints": [
                "hard_token_budget",
                "transitive_resolved_dependency_closure",
                "redundant_root_exclusion",
            ],
            "positive_candidate_roots": positive_roots.len(),
            "exact_root_limit": EXACT_CLOSED_SET_ROOT_LIMIT,
            "selected_score": plan.objective_score,
            "rank_order_control_score": rank_plan.objective_score,
            "no_regression_vs_rank_order": plan.objective_score + SCORE_EPSILON >= rank_plan.objective_score,
            "certified_upper_bound_score": certified_upper_bound,
            "relaxed_fractional_upper_bound_score": relaxed_upper_bound,
            "certified_regret_upper_bound": round6(
                (certified_upper_bound - plan.objective_score).max(0.0)
            ),
        },
        "feasibility": {
            "hard_budget_satisfied": selected_tokens <= token_budget,
            "resolved_dependency_closure_satisfied": closure_satisfied,
            "selected_tokens": selected_tokens,
            "token_budget": token_budget,
            "selected_source_spans_digest_bound": !selected_ids.is_empty() && selected_spans_digest_bound,
        },
        "recovery_frontier": recovery_values,
    });
    let certificate_hash =
        stable_hash(&certificate).expect("selection certificate is serializable");
    certificate
        .as_object_mut()
        .expect("selection certificate is an object")
        .insert(
            "certificate_sha256".to_string(),
            Value::String(certificate_hash),
        );
    warnings.sort();
    warnings.dedup();
    (selected, omitted, warnings, certificate)
}

fn compression_ratio(
    source_tokens: usize,
    selected_tokens: usize,
    savings_eligible: bool,
    savings_status: &str,
) -> CompressionRatio {
    if source_tokens == 0 {
        return CompressionRatio {
            source_tokens: 0,
            selected_tokens,
            tokens_withheld: 0,
            tokens_saved: 0,
            savings_eligible: false,
            savings_status: "not_credited_no_source_context".to_string(),
            savings_baseline: "all_ingested_context".to_string(),
            selected_to_source_ratio: 1.0,
            source_to_selected_ratio: 1.0,
            reduction_pct: 0.0,
            withheld_pct: 0.0,
        };
    }
    let selected_ratio = selected_tokens as f64 / source_tokens as f64;
    let tokens_withheld = source_tokens.saturating_sub(selected_tokens);
    let withheld_pct = (1.0 - selected_ratio) * 100.0;
    CompressionRatio {
        source_tokens,
        selected_tokens,
        tokens_withheld,
        tokens_saved: if savings_eligible { tokens_withheld } else { 0 },
        savings_eligible,
        savings_status: savings_status.to_string(),
        savings_baseline: "all_ingested_context".to_string(),
        selected_to_source_ratio: round6(selected_ratio),
        source_to_selected_ratio: if selected_tokens > 0 {
            round6(source_tokens as f64 / selected_tokens as f64)
        } else {
            0.0
        },
        reduction_pct: if savings_eligible {
            round3(withheld_pct)
        } else {
            0.0
        },
        withheld_pct: round3(withheld_pct),
    }
}

fn risk_summary(
    index: &ContextIndex,
    selected_count: usize,
    selected_tokens: usize,
    omitted_relevant: usize,
    deps: &[DependencyLink],
    warnings: &[String],
    selection_certificate: &Value,
) -> Value {
    let total_chunks = index.chunks.len();
    let source_tokens = index
        .chunks
        .iter()
        .map(|c| c.token_count)
        .sum::<usize>()
        .max(1);
    let unresolved = deps.iter().filter(|d| !d.resolved).count();
    let missing_dependency_warnings = warnings
        .iter()
        .filter(|w| w.contains("Dependency not included"))
        .count();
    let dependency_bundle_omissions = warnings
        .iter()
        .filter(|w| w.contains("Dependency bundle omitted atomically due to budget"))
        .count();
    let token_coverage = selected_tokens as f64 / source_tokens as f64;
    let chunk_coverage = selected_count as f64 / total_chunks.max(1) as f64;
    let omission_pressure =
        omitted_relevant as f64 / (selected_count + omitted_relevant).max(1) as f64;
    let dependency_pressure =
        (unresolved + missing_dependency_warnings) as f64 / deps.len().max(1) as f64;
    let coverage_score =
        (0.45 * token_coverage + 0.35 * chunk_coverage + 0.20 * (1.0 - dependency_pressure))
            .clamp(0.0, 1.0);
    let review_level = if coverage_score < 0.45 || dependency_pressure > 0.4 {
        "high"
    } else if coverage_score < 0.70 || omission_pressure > 0.25 {
        "medium"
    } else {
        "low"
    };
    serde_json::json!({
        "coverage_score": round6(coverage_score),
        "review_level": review_level,
        "selected_chunks": selected_count,
        "total_chunks": total_chunks,
        "chunk_coverage": round6(chunk_coverage),
        "token_coverage": round6(token_coverage),
        "omitted_relevant_chunks": omitted_relevant,
        "unresolved_dependency_count": unresolved,
        "missing_dependency_warning_count": missing_dependency_warnings,
        "dependency_bundle_omission_count": dependency_bundle_omissions,
        "selection_certificate": selection_certificate,
        "controls": {
            "selection_contract": "atomic_transitive_dependency_closure",
            "selection_optimizer": selection_certificate["optimizer"],
            "selection_optimality": selection_certificate["optimality"],
            "dependency_closure": if unresolved == 0 && missing_dependency_warnings == 0 { "complete" } else { "partial" },
            "dependency_bundle_fit": if dependency_bundle_omissions > 0 { "omitted_due_to_budget" } else { "complete" },
            "omitted_evidence_pressure": if omission_pressure > 0.4 { "high" } else if omission_pressure > 0.15 { "medium" } else { "low" },
            "replayable_fingerprints": true,
            "local_no_llm_judgment": true,
        }
    })
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

fn round3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

pub fn build_receipt(
    index: &ContextIndex,
    query: &str,
    token_budget: usize,
) -> Result<ContextReceipt, serde_json::Error> {
    let ranked = rank_chunks(index, query);
    let deps = detect_dependencies(index);
    let (selected, omitted, mut warnings, selection_certificate) =
        select_context(index, &ranked, &deps, token_budget);
    let source_tokens = index.chunks.iter().map(|c| c.token_count).sum::<usize>();
    let selected_tokens = selected.iter().map(|c| c.token_count).sum::<usize>();
    let relevant_omitted = omitted.iter().filter(|o| o.score > 0.0).count();
    if relevant_omitted > 0 {
        warnings.push(format!(
            "{} relevant chunk(s) were omitted; inspect omitted_context.",
            relevant_omitted
        ));
    }
    warnings.sort();
    warnings.dedup();

    let mut doc_fps = BTreeMap::new();
    for doc in &index.documents {
        doc_fps.insert(doc.source_path.clone(), doc.fingerprint.clone());
    }
    let mut chunk_fps = BTreeMap::new();
    let mut source_byte_fps = BTreeMap::new();
    let mut fragment_byte_fps = BTreeMap::new();
    for chunk in &index.chunks {
        chunk_fps.insert(chunk.chunk_id.clone(), chunk.fingerprint.clone());
        fragment_byte_fps.insert(chunk.chunk_id.clone(), chunk.fragment_sha256.clone());
    }
    for doc in &index.documents {
        source_byte_fps.insert(doc.source_path.clone(), doc.source_sha256.clone());
    }
    let source_fingerprints = serde_json::json!({
        "documents": doc_fps,
        "chunks": chunk_fps,
        "source_bytes": source_byte_fps,
        "fragment_bytes": fragment_byte_fps,
    });
    let ranking_reasons: BTreeMap<String, Vec<String>> = ranked
        .iter()
        .map(|r| {
            let mut reasons = r.reasons.clone();
            reasons.push(format!(
                "score breakdown: lexical={:.6}, semantic={:.6}, rerank={:.6}",
                r.lexical_score, r.semantic_score, r.rerank_score
            ));
            (r.chunk_id.clone(), reasons)
        })
        .collect();
    let relevance_evidence_found = ranked.iter().any(|rank| rank.final_score > 0.0);
    let savings_eligible = relevance_evidence_found && !selected.is_empty();
    let savings_status = if !relevance_evidence_found {
        "not_credited_no_relevance_evidence"
    } else if selected.is_empty() {
        "not_credited_no_context_selected"
    } else {
        "mechanical_reduction_unverified"
    };
    let ratio = compression_ratio(
        source_tokens,
        selected_tokens,
        savings_eligible,
        savings_status,
    );
    let risk_summary = risk_summary(
        index,
        selected.len(),
        selected_tokens,
        relevant_omitted,
        &deps,
        &warnings,
        &selection_certificate,
    );
    let hash_payload = serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "query": query,
        "token_budget": token_budget,
        "selected_context": &selected,
        "omitted_context": &omitted,
        "dependency_links": &deps,
        "ranking_reasons": &ranking_reasons,
        "compression_ratio": &ratio,
        "source_fingerprints": &source_fingerprints,
        "risk_summary": &risk_summary,
        "warnings": &warnings,
        "outcome_links": [],
    });
    let repro = stable_hash(&hash_payload)?;
    Ok(ContextReceipt {
        receipt_id: format!("cr_{}", &repro[..12]),
        schema_version: SCHEMA_VERSION.to_string(),
        query: query.to_string(),
        token_budget,
        selected_context: selected,
        omitted_context: omitted,
        dependency_links: deps,
        ranking_reasons,
        compression_ratio: ratio,
        source_fingerprints,
        risk_summary,
        warnings,
        reproducibility_hash: repro,
        outcome_links: Vec::new(),
    })
}

pub fn markdown_report(receipt: &ContextReceipt) -> String {
    let ratio = &receipt.compression_ratio;
    let mut lines = vec![
        format!("# Context Receipt {}", receipt.receipt_id),
        String::new(),
        format!("Query: `{}`", receipt.query),
        String::new(),
        "## Token Budget".to_string(),
        String::new(),
        format!("- Budget: {}", receipt.token_budget),
        format!("- Source tokens: {}", ratio.source_tokens),
        format!("- Selected tokens: {}", ratio.selected_tokens),
        format!("- Tokens withheld: {}", ratio.tokens_withheld),
        format!("- Credited token savings: {}", ratio.tokens_saved),
        format!("- Savings status: {}", ratio.savings_status),
        format!("- Credited reduction: {:.1}%", ratio.reduction_pct),
        format!("- Physical withholding: {:.1}%", ratio.withheld_pct),
        format!(
            "- Source-to-selected ratio: {:.2}:1",
            ratio.source_to_selected_ratio
        ),
        String::new(),
        "## Coverage And Risk Controls".to_string(),
        String::new(),
        format!(
            "- Coverage score: {:.3}",
            receipt.risk_summary["coverage_score"]
                .as_f64()
                .unwrap_or_default()
        ),
        format!(
            "- Review level: {}",
            receipt.risk_summary["review_level"]
                .as_str()
                .unwrap_or("unknown")
        ),
        format!(
            "- Dependency closure: {}",
            receipt.risk_summary["controls"]["dependency_closure"]
                .as_str()
                .unwrap_or("unknown")
        ),
        format!(
            "- Selection contract: {}",
            receipt.risk_summary["controls"]["selection_contract"]
                .as_str()
                .unwrap_or("unknown")
        ),
        format!(
            "- Selection optimizer: {}",
            receipt.risk_summary["controls"]["selection_optimizer"]
                .as_str()
                .unwrap_or("unknown")
        ),
        format!(
            "- Selection optimality: {}",
            receipt.risk_summary["controls"]["selection_optimality"]
                .as_str()
                .unwrap_or("unknown")
        ),
        format!(
            "- Internal relevance score: {:.6}",
            receipt.risk_summary["selection_certificate"]["objective"]["selected_score"]
                .as_f64()
                .unwrap_or(0.0)
        ),
        format!(
            "- Certified relevance regret bound: {:.6}",
            receipt.risk_summary["selection_certificate"]["objective"]
                ["certified_regret_upper_bound"]
                .as_f64()
                .unwrap_or(0.0)
        ),
        format!(
            "- Best omitted recovery bundle: {}",
            receipt.risk_summary["selection_certificate"]["recovery_frontier"]
                .as_array()
                .and_then(|items| items.first())
                .and_then(|item| item["root_chunk_id"].as_str())
                .unwrap_or("none")
        ),
        format!(
            "- Dependency bundles omitted: {}",
            receipt.risk_summary["dependency_bundle_omission_count"]
                .as_u64()
                .unwrap_or_default()
        ),
        format!(
            "- Omitted evidence pressure: {}",
            receipt.risk_summary["controls"]["omitted_evidence_pressure"]
                .as_str()
                .unwrap_or("unknown")
        ),
        format!(
            "- Replayable fingerprints: {}",
            receipt.risk_summary["controls"]["replayable_fingerprints"]
                .as_bool()
                .unwrap_or(false)
        ),
        String::new(),
        "## Included Context".to_string(),
        String::new(),
    ];
    if receipt.selected_context.is_empty() {
        lines.push("No context chunks were selected.".to_string());
        lines.push(String::new());
    } else {
        for item in &receipt.selected_context {
            lines.push(format!("### {}", item.chunk_id));
            lines.push(format!(
                "- Source: `{}`{}",
                item.source_path,
                item.section_heading
                    .as_ref()
                    .map(|h| format!(" - {}", h))
                    .unwrap_or_default()
            ));
            lines.push(format!(
                "- Tokens: {}; score: {:.4}",
                item.token_count, item.score
            ));
            lines.push(format!("- Why: {}", item.reasons.join("; ")));
            lines.push(format!("- Fingerprint: `{}`", item.fingerprint));
            if !item.dependencies_included.is_empty() {
                lines.push(format!(
                    "- Dependencies included: {}",
                    item.dependencies_included.join(", ")
                ));
            }
            if !item.dependencies_missing.is_empty() {
                lines.push(format!(
                    "- Dependencies missing or unresolved: {}",
                    item.dependencies_missing.join(", ")
                ));
            }
            lines.push(String::new());
        }
    }
    lines.push("## Omitted Context".to_string());
    lines.push(String::new());
    if receipt.omitted_context.is_empty() {
        lines.push("No relevant omitted chunks were tracked.".to_string());
        lines.push(String::new());
    } else {
        for item in &receipt.omitted_context {
            lines.push(format!("### {}", item.chunk_id));
            lines.push(format!(
                "- Source: `{}`{}",
                item.source_path,
                item.section_heading
                    .as_ref()
                    .map(|h| format!(" - {}", h))
                    .unwrap_or_default()
            ));
            lines.push(format!(
                "- Tokens: {}; score: {:.4}",
                item.token_count, item.score
            ));
            lines.push(format!("- Why omitted: {}", item.omission_reason));
            lines.push(format!("- Ranking reason: {}", item.reasons.join("; ")));
            lines.push(format!("- Preview: {}", item.text_preview));
            lines.push(String::new());
        }
    }
    lines.push("## Dependency Graph Summary".to_string());
    lines.push(String::new());
    if receipt.dependency_links.is_empty() {
        lines.push("No explicit dependency links were detected.".to_string());
    } else {
        for link in &receipt.dependency_links {
            lines.push(format!(
                "- `{}` -> `{}` ({}, {}): {}",
                link.source_chunk_id,
                link.target_chunk_id.as_deref().unwrap_or("UNRESOLVED"),
                link.relation_type,
                if link.resolved {
                    "resolved"
                } else {
                    "unresolved"
                },
                link.evidence
            ));
        }
    }
    lines.push(String::new());
    lines.push("## Risks And Warnings".to_string());
    lines.push(String::new());
    if receipt.warnings.is_empty() {
        lines.push("- No warnings were emitted by the local heuristics.".to_string());
    } else {
        for warning in &receipt.warnings {
            lines.push(format!("- {}", warning));
        }
    }
    lines.push(String::new());
    lines.push("## Reproducibility".to_string());
    lines.push(String::new());
    lines.push(format!(
        "- Reproducibility hash: `{}`",
        receipt.reproducibility_hash
    ));
    lines.push(format!("- Schema: `{}`", receipt.schema_version));
    lines.join("\n") + "\n"
}

pub fn explain_omitted(receipt: &ContextReceipt, chunk_id: &str) -> String {
    if let Some(item) = receipt
        .omitted_context
        .iter()
        .find(|o| o.chunk_id == chunk_id)
    {
        return format!(
            "{} was omitted from {}: {}. Score={:.4}. Ranking reasons: {}. Preview: {}",
            chunk_id,
            item.source_path,
            item.omission_reason,
            item.score,
            item.reasons.join("; "),
            item.text_preview
        );
    }
    if receipt
        .selected_context
        .iter()
        .any(|s| s.chunk_id == chunk_id)
    {
        return format!(
            "{} was not omitted; it is present in selected_context.",
            chunk_id
        );
    }
    format!(
        "{} is not present in this receipt's selected or omitted context.",
        chunk_id
    )
}

fn to_py_err(err: serde_json::Error) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyfunction(name = "context_receipts_ingest")]
pub fn py_context_receipts_ingest(
    documents: Vec<(String, String)>,
    chunk_tokens: usize,
    overlap_tokens: usize,
) -> PyResult<String> {
    serde_json::to_string_pretty(&ingest_documents(documents, chunk_tokens, overlap_tokens))
        .map_err(to_py_err)
}

#[pyfunction(name = "context_receipts_select")]
pub fn py_context_receipts_select(
    index_json: &str,
    query: &str,
    token_budget: usize,
) -> PyResult<String> {
    let index: ContextIndex = serde_json::from_str(index_json).map_err(to_py_err)?;
    let receipt = build_receipt(&index, query, token_budget).map_err(to_py_err)?;
    serde_json::to_string_pretty(&receipt).map_err(to_py_err)
}

#[pyfunction(name = "context_receipts_run")]
pub fn py_context_receipts_run(
    documents: Vec<(String, String)>,
    query: &str,
    token_budget: usize,
    chunk_tokens: usize,
    overlap_tokens: usize,
) -> PyResult<String> {
    let index = ingest_documents(documents, chunk_tokens, overlap_tokens);
    let receipt = build_receipt(&index, query, token_budget).map_err(to_py_err)?;
    serde_json::to_string_pretty(&receipt).map_err(to_py_err)
}

#[pyfunction(name = "context_receipts_report")]
pub fn py_context_receipts_report(receipt_json: &str) -> PyResult<String> {
    let receipt: ContextReceipt = serde_json::from_str(receipt_json).map_err(to_py_err)?;
    Ok(markdown_report(&receipt))
}

#[pyfunction(name = "context_receipts_explain_omitted")]
pub fn py_context_receipts_explain_omitted(receipt_json: &str, chunk_id: &str) -> PyResult<String> {
    let receipt: ContextReceipt = serde_json::from_str(receipt_json).map_err(to_py_err)?;
    Ok(explain_omitted(&receipt, chunk_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs() -> Vec<(String, String)> {
        vec![
            (
                "master.md".to_string(),
                "# Section 1 Definitions\n\n\"Change of Control\" means a merger or sale.\n".to_string(),
            ),
            (
                "addendum.md".to_string(),
                "# Addendum A\n\nPursuant to Section 1, the Change of Control provision is modified.\n"
                    .to_string(),
            ),
        ]
    }

    fn selection_chunk(chunk_id: &str, token_count: usize) -> DocumentChunk {
        let text = format!("{chunk_id} evidence");
        DocumentChunk {
            chunk_id: chunk_id.to_string(),
            document_id: format!("doc-{chunk_id}"),
            source_path: format!("{chunk_id}.md"),
            title: chunk_id.to_string(),
            section_heading: None,
            page_number: None,
            chunk_index: 0,
            byte_start: 0,
            byte_end: text.len(),
            token_start: 0,
            token_end: token_count,
            token_count,
            fingerprint: format!("fp-{chunk_id}"),
            text,
            fragment_sha256: String::new(),
            source_sha256: String::new(),
        }
    }

    fn selection_dependency(source: &str, target: &str) -> DependencyLink {
        DependencyLink {
            source_chunk_id: source.to_string(),
            target_chunk_id: Some(target.to_string()),
            relation_type: "requires".to_string(),
            evidence: format!("{source} requires {target}"),
            source_document_id: format!("doc-{source}"),
            target_document_id: Some(format!("doc-{target}")),
            resolved: true,
            warning: None,
        }
    }

    #[test]
    fn marginal_density_replay_conflict_falls_back_to_rank_plan() {
        let definition = "\"Widget Thing\" means lorem ipsum dolor amet consectetur adipiscing elit sed tempor incididunt labore magna aliqua";
        let mut documents = vec![
            ("aa/def.md".to_string(), format!("{definition}\n")),
            ("bb/dup.md".to_string(), format!("{definition} zebra\n")),
            (
                "cc/main.md".to_string(),
                format!(
                    "zebra quokka the widget thing is used here {}\n",
                    (0..10)
                        .map(|i| format!("w{i}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
            ),
        ];
        for i in 0..13 {
            documents.push((
                format!("dd/f{i}.md"),
                format!("quokka uniq{i}a uniq{i}b uniq{i}c\n"),
            ));
        }
        let index = ingest_documents(documents, 360, 32);
        let receipt = build_receipt(&index, "zebra quokka", 100_000).expect("receipt");
        assert!(!receipt.selected_context.is_empty());
        assert!(receipt
            .selected_context
            .iter()
            .any(|chunk| chunk.source_path == "cc/main.md"));
    }

    #[test]
    fn ingest_is_stable() {
        let a = ingest_documents(docs(), 80, 16);
        let b = ingest_documents(docs(), 80, 16);
        assert_eq!(a.documents[0].fingerprint, b.documents[0].fingerprint);
        assert_eq!(a.chunks[0].chunk_id, b.chunks[0].chunk_id);
    }

    #[test]
    fn public_receipt_carries_exact_source_span_digests() {
        let source = "def café():\r\n    # target evidence\r\n    return \"☕\"\r\n";
        let index = ingest_documents(vec![("unicode.py".to_string(), source.to_string())], 40, 8);
        let chunk = &index.chunks[0];
        assert_eq!(chunk.source_sha256, byte_digest(source.as_bytes()));
        assert_eq!(
            chunk.fragment_sha256,
            byte_digest(&source.as_bytes()[chunk.byte_start..chunk.byte_end])
        );

        let receipt = build_receipt(&index, "target evidence", 40).expect("receipt");
        let selected = &receipt.selected_context[0];
        assert_eq!(selected.byte_start, chunk.byte_start);
        assert_eq!(selected.byte_end, chunk.byte_end);
        assert_eq!(selected.fragment_sha256, chunk.fragment_sha256);
        assert_eq!(selected.source_sha256, chunk.source_sha256);
        assert_eq!(
            receipt.source_fingerprints["source_bytes"]["unicode.py"],
            chunk.source_sha256
        );
    }

    #[test]
    fn legacy_compression_ratio_json_remains_deserializable() {
        let legacy = serde_json::json!({
            "source_tokens": 100,
            "selected_tokens": 40,
            "tokens_saved": 60,
            "selected_to_source_ratio": 0.4,
            "source_to_selected_ratio": 2.5,
            "reduction_pct": 60.0
        });
        let ratio: CompressionRatio = serde_json::from_value(legacy).expect("legacy ratio");
        assert_eq!(ratio.tokens_saved, 60);
        assert!(ratio.savings_eligible);
        assert_eq!(ratio.savings_status, "legacy_mechanical_reduction");
    }

    #[test]
    fn receipt_no_match_fails_closed_and_claims_zero_savings() {
        let index = ingest_documents(docs(), 80, 16);
        let receipt = build_receipt(
            &index,
            "quantum chromodynamics lattice gauge calibration",
            60,
        )
        .expect("receipt");

        assert!(receipt.selected_context.is_empty());
        assert_eq!(receipt.compression_ratio.tokens_saved, 0);
        assert_eq!(
            receipt.compression_ratio.tokens_withheld,
            receipt.compression_ratio.source_tokens
        );
        assert!(!receipt.compression_ratio.savings_eligible);
        assert_eq!(
            receipt.compression_ratio.savings_status,
            "not_credited_no_relevance_evidence"
        );
        assert!(receipt
            .warnings
            .iter()
            .any(|warning| warning.contains("selection failed closed")));
    }

    #[test]
    fn receipt_matched_selection_reports_only_mechanical_unverified_savings() {
        let index = ingest_documents(docs(), 80, 16);
        let receipt = build_receipt(&index, "change of control merger", 20).expect("receipt");

        assert!(!receipt.selected_context.is_empty());
        assert!(receipt.compression_ratio.savings_eligible);
        assert_eq!(
            receipt.compression_ratio.tokens_saved,
            receipt.compression_ratio.tokens_withheld
        );
        assert_eq!(
            receipt.compression_ratio.savings_status,
            "mechanical_reduction_unverified"
        );
    }

    #[test]
    fn receipt_detects_dependencies() {
        let index = ingest_documents(docs(), 80, 16);
        let receipt = build_receipt(
            &index,
            "Does this contract have a change-of-control clause?",
            60,
        )
        .expect("receipt");
        assert!(!receipt.selected_context.is_empty());
        assert!(receipt
            .dependency_links
            .iter()
            .any(|d| d.relation_type == "defined_term" || d.relation_type == "pursuant_to"));
        assert!(
            receipt.compression_ratio.source_tokens >= receipt.compression_ratio.selected_tokens
        );
    }

    #[test]
    fn selection_never_emits_a_partial_resolved_dependency_bundle() {
        let index = ContextIndex {
            schema_version: SCHEMA_VERSION.to_string(),
            documents: Vec::new(),
            chunks: vec![
                selection_chunk("root", 6),
                selection_chunk("middle", 5),
                selection_chunk("leaf", 4),
            ],
            chunk_token_limit: 20,
            chunk_overlap: 0,
            source_fingerprints: BTreeMap::new(),
        };
        let ranked = vec![
            RankedChunk {
                chunk_id: "root".to_string(),
                lexical_score: 3.0,
                semantic_score: 0.0,
                rerank_score: 0.0,
                final_score: 3.0,
                reasons: vec!["root".to_string()],
            },
            RankedChunk {
                chunk_id: "middle".to_string(),
                lexical_score: 2.0,
                semantic_score: 0.0,
                rerank_score: 0.0,
                final_score: 2.0,
                reasons: vec!["middle".to_string()],
            },
            RankedChunk {
                chunk_id: "leaf".to_string(),
                lexical_score: 1.0,
                semantic_score: 0.0,
                rerank_score: 0.0,
                final_score: 1.0,
                reasons: vec!["leaf".to_string()],
            },
        ];
        let dependencies = vec![
            selection_dependency("root", "middle"),
            selection_dependency("middle", "leaf"),
        ];

        let (selected, omitted, warnings, certificate) =
            select_context(&index, &ranked, &dependencies, 10);

        assert_eq!(
            selected
                .iter()
                .map(|item| item.chunk_id.as_str())
                .collect::<Vec<_>>(),
            vec!["middle", "leaf"]
        );
        assert_eq!(
            omitted
                .iter()
                .find(|item| item.chunk_id == "root")
                .expect("root omission")
                .omission_reason,
            "dependency_bundle_exceeds_budget"
        );
        assert!(warnings
            .iter()
            .any(|warning| warning.contains("omitted atomically due to budget: root")));
        let selected_ids = selected
            .iter()
            .map(|item| item.chunk_id.clone())
            .collect::<HashSet<_>>();
        for item in &selected {
            assert!(item
                .dependencies_included
                .iter()
                .all(|dependency| selected_ids.contains(dependency)));
            assert!(item.dependencies_missing.is_empty());
        }
        assert_eq!(
            certificate["optimality"],
            "exact_for_internal_relevance_objective"
        );
        assert_eq!(
            certificate["feasibility"]["resolved_dependency_closure_satisfied"],
            true
        );
    }

    #[test]
    fn bounded_exact_selection_beats_rank_order_with_a_zero_regret_certificate() {
        let index = ContextIndex {
            schema_version: SCHEMA_VERSION.to_string(),
            documents: Vec::new(),
            chunks: vec![
                selection_chunk("expensive", 6),
                selection_chunk("banana", 5),
                selection_chunk("carrot", 5),
            ],
            chunk_token_limit: 20,
            chunk_overlap: 0,
            source_fingerprints: BTreeMap::new(),
        };
        let ranked = vec![
            RankedChunk {
                chunk_id: "expensive".to_string(),
                lexical_score: 9.0,
                semantic_score: 0.0,
                rerank_score: 0.0,
                final_score: 9.0,
                reasons: vec!["highest rank".to_string()],
            },
            RankedChunk {
                chunk_id: "banana".to_string(),
                lexical_score: 8.0,
                semantic_score: 0.0,
                rerank_score: 0.0,
                final_score: 8.0,
                reasons: vec!["compact".to_string()],
            },
            RankedChunk {
                chunk_id: "carrot".to_string(),
                lexical_score: 8.0,
                semantic_score: 0.0,
                rerank_score: 0.0,
                final_score: 8.0,
                reasons: vec!["compact".to_string()],
            },
        ];

        let (selected, _, _, certificate) = select_context(&index, &ranked, &[], 10);

        assert_eq!(
            selected
                .iter()
                .map(|item| item.chunk_id.as_str())
                .collect::<Vec<_>>(),
            vec!["banana", "carrot"]
        );
        assert_eq!(
            certificate["optimizer"],
            "exact_dependency_closed_enumeration"
        );
        assert_eq!(certificate["objective"]["selected_score"], 16.0);
        assert_eq!(certificate["objective"]["rank_order_control_score"], 9.0);
        assert_eq!(
            certificate["objective"]["certified_regret_upper_bound"],
            0.0
        );
    }

    /// The old estimator counted word runs only, so punctuation-dense text
    /// read far under its real cost. These pin the direction of the error:
    /// an estimate used as a budget must never read under the truth.
    fn word_runs_only(text: &str) -> usize {
        token_re()
            .find_iter(&text.replace('-', " "))
            .count()
            .max(1)
    }

    #[test]
    fn estimate_never_reads_under_the_character_density_floor() {
        // ceil(chars / 4) is the fallback `entroly.tokens` uses without an
        // exact encoder. Dropping below it is how the budget became breakable.
        for sample in [
            "plain english prose that mostly consists of words",
            "{\"a\": [1, 2, 3], \"b\": {\"c\": null}}",
            "fn main() { let x: Vec<u8> = vec![1, 2, 3]; }",
            "key: value
list:
  - one
  - two
",
            "a",
        ] {
            let density = sample.chars().count().div_ceil(4);
            assert!(
                estimate_tokens(sample) >= density,
                "{sample:?}: {} < density floor {density}",
                estimate_tokens(sample)
            );
        }
    }

    #[test]
    fn punctuation_dense_text_is_no_longer_collapsed() {
        // JSON was the worst case: the old estimator read 3.1x under o200k.
        let json = "{\"items\": [{\"id\": 1, \"name\": \"a\"}, {\"id\": 2}], \"n\": null}
".repeat(10);
        let old = word_runs_only(&json);
        let new = estimate_tokens(&json);
        assert!(
            new > old * 2,
            "punctuation still ignored: old={old} new={new}"
        );
    }

    #[test]
    fn prose_is_not_wildly_inflated() {
        // The fix must not overcorrect: prose should stay close to chars/4.
        let prose = "the capture path retries on transient failures and records                      the idempotency key so a replay cannot double charge "
            .repeat(20);
        let density = prose.chars().count().div_ceil(4);
        assert!(
            estimate_tokens(&prose) <= density * 2,
            "prose inflated beyond twice the density floor"
        );
    }

    #[test]
    fn empty_text_still_costs_one() {
        // Callers divide by token_count; zero would be a division hazard.
        assert_eq!(estimate_tokens(""), 1);
    }

    #[test]
    fn estimate_is_monotone_under_concatenation() {
        let a = "fn alpha() -> u8 { 1 }";
        let b = "fn beta() -> u8 { 2 }";
        let joined = format!("{a}{b}");
        assert!(estimate_tokens(&joined) >= estimate_tokens(a));
        assert!(estimate_tokens(&joined) >= estimate_tokens(b));
    }

    #[test]
    fn scripts_without_word_separators_are_not_collapsed() {
        // A CJK sentence is many tokens, not one word run. Counting it as a
        // run measured 0.29x against o200k -- a 3.4x undercount.
        let zh = "支付捕获路径在瞬时故障时重试并记录幂等键以防止重复扣款。";
        let ja = "決済キャプチャは一時的な障害時に再試行し、冪等キーを記録します。";
        for sample in [zh, ja] {
            let n = estimate_tokens(sample);
            let ideographs = sample.chars().filter(|c| is_ideographic(*c)).count();
            assert!(
                n >= ideographs,
                "{sample:?}: {n} < {ideographs} ideographs; a sentence collapsed to a run"
            );
        }
    }

    #[test]
    fn non_ascii_words_cost_more_than_one_token() {
        // Subword vocabularies split other alphabets aggressively.
        let cyrillic = "повторяет";
        let ascii = "retries";
        assert!(
            estimate_tokens(cyrillic) > estimate_tokens(ascii),
            "a long Cyrillic word must not cost the same as one ASCII word"
        );
    }

    #[test]
    fn a_run_that_never_opened_costs_nothing() {
        // run_cost(0, _) returning 1 would invent a token per delimiter.
        assert_eq!(run_cost(0, false), 0);
        assert_eq!(run_cost(0, true), 0);
        // Pure punctuation: every char is its own unit, nothing extra.
        assert_eq!(estimate_tokens("..."), 3);
    }

    #[test]
    fn ascii_estimates_are_unchanged_in_shape() {
        // The script handling must not disturb the code/prose cases.
        let code = "fn main() { let x: Vec<u8> = vec![1, 2, 3]; }";
        let density = code.chars().count().div_ceil(4);
        assert!(estimate_tokens(code) >= density);
        assert!(estimate_tokens("the quick brown fox") >= 4);
    }
}
