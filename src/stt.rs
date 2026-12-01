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
        SttBackend::Mock => Ok(text.trim().to_string()),
        SttBackend::Gemini => generate_text_gemini(&prompt, config),
        SttBackend::OpenAiCompatible => generate_text_openai(&prompt, config),
    }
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
