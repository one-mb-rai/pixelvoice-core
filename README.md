# pixelvoice-core

Shared cross-platform **Rust** core for the PixelVoice standalone floating voice-dictation suite.

## Repositories
- **Core**: [`one-mb-rai/pixelvoice-core`](https://github.com/one-mb-rai/pixelvoice-core)
- **Windows App**: [`one-mb-rai/pixelvoice-windows`](https://github.com/one-mb-rai/pixelvoice-windows)
- **Android App**: [`one-mb-rai/pixelvoice-android`](https://github.com/one-mb-rai/pixelvoice-android)

## Capabilities
- **Overlay State Machine (`state.rs`)**: Controls floating mic visibility (`Hidden`, `Ready`, `Listening`, `Processing`, `Error`) based on OS input focus and password-field masking.
- **Rambler Voice Cleanup (`rambler.rs`)**: Offline filler removal, stutter collapsing, mid-sentence self-corrections, auto-capitalization/punctuation, voice editing commands (`"undo"`, `"clear that"`), and LLM prompt builders.
- **Audio Pipeline (`audio.rs`)**: 16kHz mono PCM/WAV encoding, linear resampling, RMS amplitude metering, and optional `cpal` desktop capture (`desktop-audio` feature).
- **STT & Rewrite Backends (`stt.rs`)**: Supports Google Gemini multimodal audio, OpenAI-compatible Whisper/Chat APIs, and an offline `Mock` backend.

## Testing
```bash
cargo test
```
