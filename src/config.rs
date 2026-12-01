use serde::{Deserialize, Serialize};

/// Dictation style inspired by PixelBoard's Rambler vs Verbatim toggle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DictationMode {
    /// Cleans filler words ("um", "uh"), resolves self-corrections, and auto-punctuates.
    #[default]
    Rambler,
    /// Commits spoken text verbatim with minimal punctuation cleanup.
    Verbatim,
}

/// Supported speech-to-text / AI cleanup providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SttBackend {
    /// Single-pass audio transcription + Rambler cleanup via Google Gemini API.
    #[default]
    Gemini,
    /// 100% offline transcription via whisper.cpp + Rust Rambler cleanup.
    LocalWhisper,
    /// Offline whisper.cpp transcription followed by Gemini Rambler cleanup (falls back offline if no key).
    HybridWhisperGemini,
    /// OpenAI-compatible Whisper transcription + optional Chat Completions cleanup.
    OpenAiCompatible,
    /// Offline deterministic test/mock backend (useful for UI testing without API keys).
    Mock,
}

/// Optional AI writing assistant tone rewrites (matching PixelBoard's Writing Tools).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewriteTone {
    Proofread,
    Professional,
    Casual,
    Concise,
    Emotive,
}

/// Persistent user configuration shared across Windows and Android.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub mode: DictationMode,
    pub backend: SttBackend,
    pub api_key: String,
    pub api_base_url: String,
    pub model: String,
    pub stt_model: String,
    pub whisper_model_path: String,
    pub whisper_cli_path: String,
    pub language_hint: String,
    pub custom_instruction: String,
    pub hide_on_password_fields: bool,
    pub auto_punctuation: bool,
    pub filter_fillers: bool,
    pub voice_commands_enabled: bool,
    pub floating_button_size_dp: u32,
    pub vad_silence_ms: u64,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            mode: DictationMode::Rambler,
            backend: SttBackend::Gemini,
            api_key: String::new(),
            api_base_url: "https://generativelanguage.googleapis.com".to_string(),
            model: "gemini-2.5-flash".to_string(),
            stt_model: "whisper-1".to_string(),
            whisper_model_path: String::new(),
            whisper_cli_path: String::new(),
            language_hint: "en".to_string(),
            custom_instruction: String::new(),
            hide_on_password_fields: true,
            auto_punctuation: true,
            filter_fillers: true,
            voice_commands_enabled: true,
            floating_button_size_dp: 52,
            vad_silence_ms: 1600,
        }
    }
}

impl AppConfig {
    /// Deserializes config from JSON, falling back to defaults on empty input.
    pub fn from_json_or_default(json: &str) -> Result<Self, serde_json::Error> {
        let trimmed = json.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(trimmed)
    }
}
