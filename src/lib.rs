//! PixelVoice cross-platform Rust core.
//!
//! Provides the shared floating-overlay state machine, 16kHz PCM/WAV audio helpers,
//! offline + LLM Rambler natural dictation cleanup, and STT provider integrations.

pub mod audio;
pub mod config;
pub mod rambler;
pub mod state;
pub mod stt;

pub use audio::{encode_wav_pcm16, resample_mono_i16, rms_level, AudioBuffer, TARGET_SAMPLE_RATE};
pub use config::{AppConfig, DictationMode, RewriteTone, SttBackend};
pub use rambler::{
    build_rambler_gemini_prompt, build_rewrite_prompt, post_process_transcript, VoiceCommand,
};
pub use state::{HostAction, InputTargetInfo, OverlayController, OverlayState, TargetRect};
pub use stt::{rewrite_text, transcribe_and_refine, SttError};
