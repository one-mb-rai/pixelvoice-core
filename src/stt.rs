use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde_json::{json, Value};
use thiserror::Error;

use crate::audio::{encode_wav_pcm16, TARGET_SAMPLE_RATE};
use crate::config::{AppConfig, DictationMode, RewriteTone, SttBackend};
use crate::rambler::{
    build_rambler_gemini_prompt, build_rewrite_prompt, post_process_transcript, VoiceCommand,
};

#[derive(Debug, Error)]
pub enum SttError {
    #[error("recorded audio is empty")]
    EmptyAudio,
    #[error("API key is missing for backend {0:?}")]
    MissingApiKey(SttBackend),
    #[error("local Whisper model missing or not found: {0}")]
    MissingWhisperModel(String),
    #[error("local Whisper error: {0}")]
    LocalWhisper(String),
    #[error("network request failed: {0}")]
    Http(String),
    #[error("unexpected provider response: {0}")]
    InvalidResponse(String),
}

/// Transcribes 16kHz mono PCM16 audio and applies Rambler/Verbatim post-processing.
pub fn transcribe_and_refine(
    pcm16_16k: &[i16],
    config: &AppConfig,
) -> Result<VoiceCommand, SttError> {
    if pcm16_16k.is_empty() {
        return Err(SttError::EmptyAudio);
    }

    let raw_transcript = match config.backend {
        SttBackend::Mock => {
            let secs = pcm16_16k.len() as f32 / TARGET_SAMPLE_RATE as f32;
            format!("um test dictation captured {secs:.1} seconds")
        }
        SttBackend::Gemini => transcribe_with_gemini(pcm16_16k, config)?,
        SttBackend::LocalWhisper => transcribe_with_local_whisper(pcm16_16k, config)?,
        SttBackend::HybridWhisperGemini => {
            let raw = transcribe_with_local_whisper(pcm16_16k, config)?;
            if config.mode == DictationMode::Rambler
                && !config.api_key.trim().is_empty()
                && !raw.trim().is_empty()
            {
                let prompt = format!(
                    "{}\nRaw transcript:\n{raw}",
                    build_rambler_gemini_prompt(config)
                );
                match generate_text_gemini(&prompt, config) {
                    Ok(refined) if !refined.trim().is_empty() => refined,
                    Ok(_) | Err(_) => raw,
                }
            } else {
                raw
            }
        }
        SttBackend::OpenAiCompatible => transcribe_with_openai(pcm16_16k, config)?,
    };

    Ok(post_process_transcript(&raw_transcript, config))
}

/// Runs AI Writing Tools rewrite/proofread on existing text (Gemini or OpenAI-compatible).
pub fn rewrite_text(
    text: &str,
    tone: RewriteTone,
    config: &AppConfig,
) -> Result<String, SttError> {
    if text.trim().is_empty() {
        return Ok(String::new());
    }
    let prompt = build_rewrite_prompt(text, tone);
    match config.backend {
        SttBackend::Mock | SttBackend::LocalWhisper => Ok(text.trim().to_string()),
        SttBackend::Gemini | SttBackend::HybridWhisperGemini => {
            generate_text_gemini(&prompt, config)
        }
        SttBackend::OpenAiCompatible => generate_text_openai(&prompt, config),
    }
}

fn transcribe_with_local_whisper(
    pcm16_16k: &[i16],
    config: &AppConfig,
) -> Result<String, SttError> {
    let model_path = config.whisper_model_path.trim();
    if model_path.is_empty() || !Path::new(model_path).is_file() {
        return Err(SttError::MissingWhisperModel(
            if model_path.is_empty() {
                "whisper_model_path is empty".to_string()
            } else {
                model_path.to_string()
            },
        ));
    }

    #[cfg(feature = "local-whisper")]
    {
        return local_whisper_in_process(pcm16_16k, model_path, &config.language_hint);
    }

    #[cfg(not(feature = "local-whisper"))]
    {
        local_whisper_via_cli(pcm16_16k, model_path, config)
    }
}

#[cfg(feature = "local-whisper")]
fn local_whisper_in_process(
    pcm16_16k: &[i16],
    model_path: &str,
    language_hint: &str,
) -> Result<String, SttError> {
    use std::sync::{Mutex, OnceLock};
    use whisper_rs::{
        convert_integer_to_float_audio, FullParams, SamplingStrategy, WhisperContext,
        WhisperContextParameters,
    };

    static CACHE: OnceLock<Mutex<Option<(String, WhisperContext)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(None));

    let mut guard = cache
        .lock()
        .map_err(|_| SttError::LocalWhisper("whisper context lock poisoned".into()))?;

    let needs_reload = match guard.as_ref() {
        Some((cached_path, _)) => cached_path != model_path,
        None => true,
    };
    if needs_reload {
        let ctx = WhisperContext::new_with_params(model_path, WhisperContextParameters::default())
            .map_err(|e| SttError::LocalWhisper(format!("failed to load model: {e}")))?;
        *guard = Some((model_path.to_string(), ctx));
    }

    let (_, ctx) = guard
        .as_ref()
        .ok_or_else(|| SttError::LocalWhisper("whisper context missing".into()))?;

    let mut state = ctx
        .create_state()
        .map_err(|e| SttError::LocalWhisper(format!("failed to create state: {e}")))?;

    let mut f32_samples = vec![0.0f32; pcm16_16k.len()];
    convert_integer_to_float_audio(pcm16_16k, &mut f32_samples)
        .map_err(|e| SttError::LocalWhisper(e.to_string()))?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    let lang = language_hint.trim();
    if !lang.is_empty() && !lang.eq_ignore_ascii_case("auto") {
        params.set_language(Some(lang));
    }
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

    state
        .full(params, &f32_samples)
        .map_err(|e| SttError::LocalWhisper(format!("inference failed: {e}")))?;

    let mut out = String::new();
    for segment in state.as_iter() {
        let text = segment
            .to_str_lossy()
            .map_err(|e| SttError::LocalWhisper(e.to_string()))?;
        out.push_str(&text);
    }
    Ok(out.trim().to_string())
}

#[cfg(not(feature = "local-whisper"))]
fn local_whisper_via_cli(
    pcm16_16k: &[i16],
    model_path: &str,
    config: &AppConfig,
) -> Result<String, SttError> {
    let cli = resolve_whisper_cli(&config.whisper_cli_path).ok_or_else(|| {
        SttError::LocalWhisper(
            "binary built without `local-whisper` feature and no `whisper-cli` executable found"
                .into(),
        )
    })?;

    let wav_bytes = encode_wav_pcm16(pcm16_16k, TARGET_SAMPLE_RATE);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_wav = std::env::temp_dir().join(format!("pixelvoice-{nanos}.wav"));
    std::fs::write(&tmp_wav, &wav_bytes)
        .map_err(|e| SttError::LocalWhisper(format!("failed to write temp wav: {e}")))?;

    let mut cmd = Command::new(&cli);
    cmd.arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(&tmp_wav)
        .arg("-nt")
        .arg("-np");

    let lang = config.language_hint.trim();
    if !lang.is_empty() && !lang.eq_ignore_ascii_case("auto") {
        cmd.arg("-l").arg(lang);
    }

    let output = cmd.output();
    let _ = std::fs::remove_file(&tmp_wav);

    let output = output
        .map_err(|e| SttError::LocalWhisper(format!("failed to launch `{cli}`: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(SttError::LocalWhisper(format!(
            "whisper-cli exited with {}: {}",
            output.status,
            stderr.trim()
        )));
    }

    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[cfg(not(feature = "local-whisper"))]
fn resolve_whisper_cli(configured: &str) -> Option<String> {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        return Some(trimmed.to_string());
    }
    let candidates = if cfg!(windows) {
        ["whisper-cli.exe", "main.exe"]
    } else {
        ["whisper-cli", "whisper-cpp"]
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in candidates {
                let sibling = dir.join(name);
                if sibling.is_file() {
                    return Some(sibling.to_string_lossy().into_owned());
                }
            }
        }
    }
    Some(candidates[0].to_string())
}

fn transcribe_with_gemini(pcm16_16k: &[i16], config: &AppConfig) -> Result<String, SttError> {
    if config.api_key.trim().is_empty() {
        return Err(SttError::MissingApiKey(SttBackend::Gemini));
    }

    let wav_bytes = encode_wav_pcm16(pcm16_16k, TARGET_SAMPLE_RATE);
    let wav_b64 = BASE64.encode(&wav_bytes);
    let prompt = build_rambler_gemini_prompt(config);

    let base = config.api_base_url.trim_end_matches('/');
    let url = format!(
        "{base}/v1beta/models/{}:generateContent?key={}",
        config.model.trim(),
        config.api_key.trim()
    );

    let body = json!({
        "contents": [{
            "parts": [
                { "text": prompt },
                {
                    "inline_data": {
                        "mime_type": "audio/wav",
                        "data": wav_b64
                    }
                }
            ]
        }],
        "generationConfig": {
            "temperature": 0.1
        }
    });

    let resp: Value = ureq::post(&url)
        .set("Content-Type", "application/json")
        .send_json(body)
        .map_err(|e| SttError::Http(e.to_string()))?
        .into_json()
        .map_err(|e| SttError::InvalidResponse(e.to_string()))?;

    extract_gemini_text(&resp)
}

fn generate_text_gemini(prompt: &str, config: &AppConfig) -> Result<String, SttError> {
    if config.api_key.trim().is_empty() {
        return Err(SttError::MissingApiKey(SttBackend::Gemini));
    }

    let base = config.api_base_url.trim_end_matches('/');
    let url = format!(
        "{base}/v1beta/models/{}:generateContent?key={}",
        config.model.trim(),
        config.api_key.trim()
    );

    let body = json!({
        "contents": [{ "parts": [{ "text": prompt }] }],
        "generationConfig": { "temperature": 0.2 }
    });

    let resp: Value = ureq::post(&url)
        .set("Content-Type", "application/json")
        .send_json(body)
        .map_err(|e| SttError::Http(e.to_string()))?
        .into_json()
        .map_err(|e| SttError::InvalidResponse(e.to_string()))?;

    extract_gemini_text(&resp)
}

fn extract_gemini_text(resp: &Value) -> Result<String, SttError> {
    resp.get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.get(0))
        .and_then(|p| p.get("text"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .ok_or_else(|| SttError::InvalidResponse(resp.to_string()))
}

fn transcribe_with_openai(pcm16_16k: &[i16], config: &AppConfig) -> Result<String, SttError> {
    if config.api_key.trim().is_empty() {
        return Err(SttError::MissingApiKey(SttBackend::OpenAiCompatible));
    }

    let wav_bytes = encode_wav_pcm16(pcm16_16k, TARGET_SAMPLE_RATE);
    let base = config.api_base_url.trim_end_matches('/');
    let url = format!("{base}/v1/audio/transcriptions");

    let boundary = "----PixelVoiceBoundary7MA4YWxkTrZu0gW";
    let mut payload = Vec::new();
    append_multipart_field(&mut payload, boundary, "model", config.stt_model.trim());
    if !config.language_hint.trim().is_empty() {
        append_multipart_field(&mut payload, boundary, "language", config.language_hint.trim());
    }
    append_multipart_file(&mut payload, boundary, "file", "dictation.wav", "audio/wav", &wav_bytes);
    payload.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());

    let content_type = format!("multipart/form-data; boundary={boundary}");
    let resp: Value = ureq::post(&url)
        .set("Authorization", &format!("Bearer {}", config.api_key.trim()))
        .set("Content-Type", &content_type)
        .send_bytes(&payload)
        .map_err(|e| SttError::Http(e.to_string()))?
        .into_json()
        .map_err(|e| SttError::InvalidResponse(e.to_string()))?;

    let raw = resp
        .get("text")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .ok_or_else(|| SttError::InvalidResponse(resp.to_string()))?;

    if config.mode == DictationMode::Rambler && !config.model.trim().is_empty() {
        let cleanup_prompt = format!(
            "{}\nRaw transcript:\n{raw}",
            build_rambler_gemini_prompt(config)
        );
        if let Ok(refined) = generate_text_openai(&cleanup_prompt, config) {
            if !refined.is_empty() {
                return Ok(refined);
            }
        }
    }

    Ok(raw)
}

fn generate_text_openai(prompt: &str, config: &AppConfig) -> Result<String, SttError> {
    if config.api_key.trim().is_empty() {
        return Err(SttError::MissingApiKey(SttBackend::OpenAiCompatible));
    }
    let base = config.api_base_url.trim_end_matches('/');
    let url = format!("{base}/v1/chat/completions");

    let body = json!({
        "model": config.model.trim(),
        "temperature": 0.1,
        "messages": [
            { "role": "user", "content": prompt }
        ]
    });

    let resp: Value = ureq::post(&url)
        .set("Authorization", &format!("Bearer {}", config.api_key.trim()))
        .set("Content-Type", "application/json")
        .send_json(body)
        .map_err(|e| SttError::Http(e.to_string()))?
        .into_json()
        .map_err(|e| SttError::InvalidResponse(e.to_string()))?;

    resp.get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .ok_or_else(|| SttError::InvalidResponse(resp.to_string()))
}

fn append_multipart_field(buf: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    buf.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        )
        .as_bytes(),
    );
}

fn append_multipart_file(
    buf: &mut Vec<u8>,
    boundary: &str,
    name: &str,
    filename: &str,
    mime: &str,
    data: &[u8],
) {
    buf.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n"
        )
        .as_bytes(),
    );
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\r\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_whisper_requires_existing_model_file() {
        let cfg = AppConfig {
            backend: SttBackend::LocalWhisper,
            whisper_model_path: "/nonexistent/ggml-base.en.bin".into(),
            ..AppConfig::default()
        };
        let err = transcribe_and_refine(&[100i16; 1600], &cfg).unwrap_err();
        assert!(matches!(err, SttError::MissingWhisperModel(_)));
    }

    #[test]
    fn parses_hybrid_whisper_gemini_config() {
        let cfg = AppConfig::from_json_or_default(
            r#"{"backend":"hybrid_whisper_gemini","whisper_model_path":"C:/models/ggml-base.en.bin"}"#,
        )
        .unwrap();
        assert_eq!(cfg.backend, SttBackend::HybridWhisperGemini);
        assert_eq!(cfg.whisper_model_path, "C:/models/ggml-base.en.bin");
    }
}
