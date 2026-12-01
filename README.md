# pixelvoice-core

Shared cross-platform **Rust** core for the PixelVoice standalone floating voice-dictation suite.

## Repositories
- **Core**: [`one-mb-rai/pixelvoice-core`](https://github.com/one-mb-rai/pixelvoice-core)
- **Windows App**: [`one-mb-rai/pixelvoice-windows`](https://github.com/one-mb-rai/pixelvoice-windows)
- **Android App**: [`one-mb-rai/pixelvoice-android`](https://github.com/one-mb-rai/pixelvoice-android)

## Capabilities
- **Overlay State Machine (`state.rs`)**: Controls floating mic visibility (`Hidden`, `Ready`, `Listening`, `Processing`, `Error`) based on OS input focus and password-field masking.
- **Rambler Voice Cleanup (`rambler.rs`)**: Offline filler removal, stutter collapsing, mid-sentence self-corrections, auto-capitalization/punctuation, voice editing commands (`"undo"`, `"clear that"`), and Gemini/rewrite prompt builders.
- **Audio Pipeline (`audio.rs`)**: 16kHz mono PCM/WAV encoding, linear resampling, RMS amplitude metering, and optional `cpal` desktop capture (`desktop-audio` feature).
- **Pluggable STT & Cleanup Backends (`stt.rs`)**:
  - `gemini`: Single-pass Google Gemini multimodal audio transcription + Rambler cleanup.
  - `local_whisper`: 100% offline `whisper.cpp` transcription via `whisper-rs` (`local-whisper` feature) or `whisper-cli` executable fallback + offline Rust Rambler cleanup.
  - `hybrid_whisper_gemini`: Offline `whisper.cpp` transcription followed by Gemini Rambler cleanup when online (gracefully falls back offline).
  - `open_ai_compatible`: Whisper `/v1/audio/transcriptions` + optional `/v1/chat/completions` cleanup.
  - `mock`: Deterministic offline test backend.

## Testing
```bash
cargo test --features desktop-audio,rustls-tls
```
