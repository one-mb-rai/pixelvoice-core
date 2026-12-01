use std::sync::{Arc, Mutex};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Computes normalized RMS amplitude in `[0.0, 1.0]` for mic level UI animations.
pub fn rms_level(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / f64::from(i16::MAX);
            norm * norm
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    (rms * 3.5).clamp(0.0, 1.0)
}

/// Linearly resamples mono PCM16 audio to `dst_rate`.
pub fn resample_mono_i16(samples: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return samples.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((samples.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = pos - idx as f64;
        let s0 = f64::from(samples[idx.min(samples.len() - 1)]);
        let s1 = f64::from(samples[(idx + 1).min(samples.len() - 1)]);
        let interpolated = s0 + (s1 - s0) * frac;
        out.push(interpolated.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
    }
    out
}

/// Encodes mono 16-bit PCM samples into a standard RIFF WAV byte buffer.
pub fn encode_wav_pcm16(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let chunk_size = 36 + data_bytes;
    let byte_rate = sample_rate * 2;
    let block_align: u16 = 2;
    let bits_per_sample: u16 = 16;

    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&chunk_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM subchunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    wav.extend_from_slice(&1u16.to_le_bytes()); // NumChannels = 1
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

/// Shared PCM buffer used by both Windows (`cpal`) and Android (`AudioRecord` via JNI).
#[derive(Debug, Default, Clone)]
pub struct AudioBuffer {
    inner: Arc<Mutex<Vec<i16>>>,
}

impl AudioBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.clear();
        }
    }

    pub fn push_samples(&self, samples: &[i16]) -> (f32, usize) {
        let level = rms_level(samples);
        let len = if let Ok(mut guard) = self.inner.lock() {
            guard.extend_from_slice(samples);
            guard.len()
        } else {
            0
        };
        (level, len)
    }

    pub fn take_samples(&self) -> Vec<i16> {
        if let Ok(mut guard) = self.inner.lock() {
            std::mem::take(&mut *guard)
        } else {
            Vec::new()
        }
    }
}

#[cfg(feature = "desktop-audio")]
pub mod desktop {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{SampleFormat, Stream, StreamConfig};
    use thiserror::Error;

    use super::{resample_mono_i16, AudioBuffer, TARGET_SAMPLE_RATE};

    #[derive(Debug, Error)]
    pub enum AudioCaptureError {
        #[error("no default audio input device found")]
        NoInputDevice,
        #[error("audio config error: {0}")]
        Config(String),
        #[error("audio stream error: {0}")]
        Stream(String),
    }

    pub struct DesktopRecorder {
        stream: Stream,
        src_rate: u32,
        buffer: AudioBuffer,
    }

    impl DesktopRecorder {
        pub fn start(
            buffer: AudioBuffer,
            on_level: impl Fn(f32, usize) + Send + 'static,
        ) -> Result<Self, AudioCaptureError> {
            buffer.clear();
            let host = cpal::default_host();
            let device = host
                .default_input_device()
                .ok_or(AudioCaptureError::NoInputDevice)?;
            let supported = device
                .default_input_config()
                .map_err(|e| AudioCaptureError::Config(e.to_string()))?;
            let src_rate = supported.sample_rate().0;
            let channels = supported.channels() as usize;
            let sample_format = supported.sample_format();
            let config: StreamConfig = supported.into();

            let buf_clone = buffer.clone();
            let err_fn = |err| log::error!("cpal input stream error: {err}");

            let stream = match sample_format {
                SampleFormat::I16 => device.build_input_stream(
                    &config,
                    move |data: &[i16], _| {
                        let mono = downmix_i16(data, channels);
                        let (lvl, total) = buf_clone.push_samples(&mono);
                        on_level(lvl, total);
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::F32 => device.build_input_stream(
                    &config,
                    move |data: &[f32], _| {
                        let mono = downmix_f32_to_i16(data, channels);
                        let (lvl, total) = buf_clone.push_samples(&mono);
                        on_level(lvl, total);
                    },
                    err_fn,
                    None,
                ),
                other => {
                    return Err(AudioCaptureError::Config(format!(
                        "unsupported sample format: {other:?}"
                    )));
                }
            }
            .map_err(|e| AudioCaptureError::Stream(e.to_string()))?;

            stream
                .play()
                .map_err(|e| AudioCaptureError::Stream(e.to_string()))?;

            Ok(Self {
                stream,
                src_rate,
                buffer,
            })
        }

        pub fn stop_and_take_16k(self) -> Vec<i16> {
            drop(self.stream);
            let raw = self.buffer.take_samples();
            resample_mono_i16(&raw, self.src_rate, TARGET_SAMPLE_RATE)
        }
    }

    fn downmix_i16(data: &[i16], channels: usize) -> Vec<i16> {
        if channels <= 1 {
            return data.to_vec();
        }
        data.chunks(channels)
            .map(|frame| {
                let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
                (sum / frame.len() as i32) as i16
            })
            .collect()
    }

    fn downmix_f32_to_i16(data: &[f32], channels: usize) -> Vec<i16> {
        let ch = channels.max(1);
        data.chunks(ch)
            .map(|frame| {
                let avg = frame.iter().sum::<f32>() / frame.len() as f32;
                (avg.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_wav_header() {
        let wav = encode_wav_pcm16(&[0, 1000, -1000, 500], 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + 8);
    }

    #[test]
    fn resamples_48k_to_16k() {
        let src = vec![1000i16; 4800];
        let dst = resample_mono_i16(&src, 48_000, 16_000);
        assert_eq!(dst.len(), 1600);
        assert_eq!(dst[0], 1000);
    }
}
