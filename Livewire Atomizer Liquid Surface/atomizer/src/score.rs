//! Line-for-line port of livewire_atomizer.score
use std::collections::BTreeMap;

use regex::Regex;

use crate::coverage::{self, CoverageCtx, SCORE_MARGIN_MIN};

pub fn score_languages(
    ctx: &CoverageCtx,
    text: &str,
    candidates: &[String],
) -> BTreeMap<String, i64> {
    let mut scores: BTreeMap<String, i64> = candidates.iter().map(|c| (c.clone(), 0)).collect();
    let src = text;
    for lang in candidates {
        let meta = coverage::lang_meta(ctx, lang);
        let cues = meta
            .get("score_cues")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let fold = coverage::case_insensitive(ctx, lang);
        let hay = if fold {
            src.to_lowercase() // Python casefold ≈ lowercase for ASCII cues
        } else {
            src.to_string()
        };
        for cue in cues {
            let Some(obj) = cue.as_object() else {
                continue;
            };
            let weight = obj
                .get("weight")
                .and_then(|v| v.as_i64())
                .unwrap_or(2);
            let needle = obj.get("needle");
            let pattern = obj.get("pattern");
            let mut hit = false;
            if let Some(n) = needle {
                if !n.is_null() {
                    let n = n.as_str().unwrap_or(&n.to_string()).to_string();
                    hit = if fold {
                        hay.contains(&n.to_lowercase())
                    } else {
                        src.contains(&n)
                    };
                }
            } else if let Some(pat) = pattern {
                if !pat.is_null() {
                    let pat_s = pat.as_str().unwrap_or(&pat.to_string()).to_string();
                    let re = if fold {
                        Regex::new(&format!("(?i){pat_s}"))
                    } else {
                        Regex::new(&pat_s)
                    };
                    if let Ok(re) = re {
                        hit = re.is_match(src);
                    }
                }
            }
            if hit {
                *scores.entry(lang.clone()).or_insert(0) += weight;
            }
        }
    }
    scores
}

pub fn margin_winner(scores: &BTreeMap<String, i64>) -> Option<String> {
    if scores.is_empty() {
        return None;
    }
    let mut ordered: Vec<(&String, i64)> = scores.iter().map(|(k, v)| (k, *v)).collect();
    ordered.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let (winner, top) = ordered[0];
    let runner = if ordered.len() > 1 {
        ordered[1].1
    } else {
        0
    };
    if top - runner >= SCORE_MARGIN_MIN {
        Some(winner.clone())
    } else {
        None
    }
}
