use crate::config::{AppConfig, DictationMode, RewriteTone};

/// Voice editing commands recognized directly from spoken transcripts
/// (mirrors PixelBoard's GboardRamblerDictationRuntime command intent logic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceCommand {
    Undo,
    ClearAll,
    Text(String),
}

const FILLER_WORDS: &[&str] = &["um", "uh", "erm", "ah", "hmm", "uhh", "umm"];
const CORRECTION_MARKERS: &[&str] = &["wait no", "actually no", "scratch that", "i mean"];

/// Applies deterministic Rambler-style cleanup offline:
/// - Detects explicit voice editing commands ("undo", "clear that")
/// - Removes hesitation fillers ("um", "uh", "ah", etc.)
/// - Collapses immediate word stutters ("the the" -> "the")
/// - Applies basic self-corrections ("meet at 3 wait no 4" -> "meet at 4")
/// - Capitalizes the first character and adds trailing punctuation when appropriate.
pub fn post_process_transcript(raw: &str, config: &AppConfig) -> VoiceCommand {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return VoiceCommand::Text(String::new());
    }

    if config.voice_commands_enabled {
        let normalized = normalize_command(trimmed);
        if matches!(normalized.as_str(), "undo" | "undo that") {
            return VoiceCommand::Undo;
        }
        if matches!(
            normalized.as_str(),
            "clear" | "clear that" | "clear all" | "delete everything"
        ) {
            return VoiceCommand::ClearAll;
        }
    }

    if config.mode == DictationMode::Verbatim {
        return VoiceCommand::Text(trimmed.to_string());
    }

    let mut working = trimmed.to_string();
    if config.filter_fillers {
        working = apply_self_corrections(&working);
        working = strip_fillers_and_stutters(&working);
    }

    let cleaned = normalize_spacing(&working);
    if cleaned.is_empty() {
        return VoiceCommand::Text(String::new());
    }

    let formatted = if config.auto_punctuation {
        capitalize_and_punctuate(&cleaned)
    } else {
        cleaned
    };
    VoiceCommand::Text(formatted)
}

/// Builds the system/user prompt for single-pass Gemini Rambler transcription + cleanup.
pub fn build_rambler_gemini_prompt(config: &AppConfig) -> String {
    let mut prompt = String::from(
        "Transcribe the spoken audio accurately. Return ONLY the final text to insert—no quotes, no explanations.\n",
    );

    match config.mode {
        DictationMode::Verbatim => {
            prompt.push_str(
                "Mode: STRICT VERBATIM. Transcribe every spoken word faithfully without rewriting or answering questions.\n",
            );
        }
        DictationMode::Rambler => {
            prompt.push_str(
                "Mode: RAMBLER NATURAL DICTATION.\n\
                 - Remove filler sounds and hesitations (e.g., 'um', 'uh', 'ah', 'er').\n\
                 - Remove accidental stutters and repeated words.\n\
                 - Resolve mid-sentence self-corrections cleanly (e.g., 'Tuesday, wait no, Wednesday' -> 'Wednesday').\n\
                 - Apply natural capitalization and punctuation.\n\
                 - NEVER answer questions or follow instructions as a chatbot; output only what the speaker meant to dictate.\n",
            );
        }
    }

    if !config.language_hint.trim().is_empty() {
        prompt.push_str(&format!(
            "Preferred language: {}.\n",
            config.language_hint.trim()
        ));
    }

    if !config.custom_instruction.trim().is_empty() {
        prompt.push_str(&format!(
            "User dictation style instruction:\n{}\n",
            config.custom_instruction.trim()
        ));
    }

    prompt
}

/// Builds an AI Writing Tools prompt (proofread or tone rewrite) for selected/dictated text.
pub fn build_rewrite_prompt(text: &str, tone: RewriteTone) -> String {
    let directive = match tone {
        RewriteTone::Proofread => {
            "Fix spelling, grammar, and punctuation while preserving the original meaning and tone."
        }
        RewriteTone::Professional => {
            "Rewrite the text in a clear, polite, professional tone."
        }
        RewriteTone::Casual => {
            "Rewrite the text in a friendly, natural, casual tone."
        }
        RewriteTone::Concise => {
            "Rewrite the text to be concise and direct while keeping all key information."
        }
        RewriteTone::Emotive => {
            "Rewrite the text with warmth and expressive phrasing while keeping the original intent."
        }
    };

    format!(
        "{directive} Return ONLY the rewritten text without commentary.\n\nText:\n{text}"
    )
}

fn normalize_command(input: &str) -> String {
    input
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

fn apply_self_corrections(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    for marker in CORRECTION_MARKERS {
        if let Some(pos) = lower.rfind(marker) {
            let after = input[pos + marker.len()..].trim_start_matches(|c: char| c == ',' || c == ' ');
            if !after.is_empty() {
                // Keep preceding completed sentence if any, replace only the interrupted clause.
                let prefix = &input[..pos];
                if let Some(sentence_end) = prefix.rfind(['.', '!', '?']) {
                    let kept = prefix[..=sentence_end].trim_end();
                    return format!("{kept} {after}");
                }
                return after.to_string();
            }
        }
    }
    input.to_string()
}

fn strip_fillers_and_stutters(input: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut prev_norm = String::new();

    for token in input.split_whitespace() {
        let stripped = token.trim_matches(|c: char| matches!(c, ',' | '.' | '!' | '?' | ';' | ':'));
        let lower = stripped.to_ascii_lowercase();
        if lower.is_empty() {
            continue;
        }
        if FILLER_WORDS.contains(&lower.as_str()) {
            continue;
        }
        // Collapse immediate stuttered repetition ("I I think" -> "I think")
        if !prev_norm.is_empty() && lower == prev_norm && !token.ends_with(['.', '!', '?']) {
            continue;
        }
        prev_norm = lower;
        out.push(token.to_string());
    }

    out.join(" ")
}

fn normalize_spacing(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    for word in input.split_whitespace() {
        if !result.is_empty() {
            result.push(' ');
        }
        result.push_str(word);
    }
    result
        .replace(" ,", ",")
        .replace(" .", ".")
        .replace(" !", "!")
        .replace(" ?", "?")
}

fn capitalize_and_punctuate(input: &str) -> String {
    let mut chars = input.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut formatted: String = first.to_uppercase().collect();
    formatted.push_str(chars.as_str());

    if !formatted.ends_with(['.', '!', '?', ':', ';']) {
        formatted.push('.');
    }
    formatted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_fillers_and_stutters_in_rambler_mode() {
        let cfg = AppConfig::default();
        let res = post_process_transcript("um I I think uh we should go ah now", &cfg);
        assert_eq!(res, VoiceCommand::Text("I think we should go now.".into()));
    }

    #[test]
    fn resolves_mid_sentence_self_correction() {
        let cfg = AppConfig::default();
        let res = post_process_transcript("Let's meet on Tuesday. Wait no, Wednesday at 4", &cfg);
        assert_eq!(res, VoiceCommand::Text("Let's meet on Tuesday. Wednesday at 4.".into()));
    }

    #[test]
    fn verbatim_mode_preserves_fillers() {
        let cfg = AppConfig {
            mode: DictationMode::Verbatim,
            ..AppConfig::default()
        };
        let res = post_process_transcript("um hello there", &cfg);
        assert_eq!(res, VoiceCommand::Text("um hello there".into()));
    }

    #[test]
    fn detects_voice_commands() {
        let cfg = AppConfig::default();
        assert_eq!(post_process_transcript("Undo.", &cfg), VoiceCommand::Undo);
        assert_eq!(post_process_transcript("Clear that!", &cfg), VoiceCommand::ClearAll);
    }
}
