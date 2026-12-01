use serde::{Deserialize, Serialize};

use crate::config::AppConfig;

/// Screen coordinates of the focused input element (in physical pixels when available).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct TargetRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Metadata describing the currently focused input control on Windows or Android.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct InputTargetInfo {
    pub is_editable: bool,
    pub is_password: bool,
    pub app_id: String,
    pub field_hint: String,
    pub rect: Option<TargetRect>,
}

/// Observable overlay UI state shared by Windows and Android overlays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum OverlayState {
    /// No editable field is focused (or a password field is hidden for security).
    #[default]
    Hidden,
    /// An editable input is focused and the floating mic icon should be visible.
    Ready {
        target: InputTargetInfo,
    },
    /// Actively capturing microphone audio.
    Listening {
        target: InputTargetInfo,
        audio_level: f32,
        samples_recorded: usize,
    },
    /// Sending audio to the STT/Rambler pipeline.
    Processing {
        target: InputTargetInfo,
    },
    /// Completed with text ready to inject (or a voice command).
    Error {
        target: Option<InputTargetInfo>,
        message: String,
    },
}

/// Action requested by the state machine for the host platform to perform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum HostAction {
    HideOverlay,
    ShowOverlayIdle,
    StartAudioCapture,
    StopAudioCaptureAndTranscribe,
    InjectText { text: String },
    UndoLastEdit,
    ClearFocusedField,
    ShowError { message: String },
}

/// Cross-platform state controller for the floating mic lifecycle.
#[derive(Debug, Clone)]
pub struct OverlayController {
    config: AppConfig,
    state: OverlayState,
    active_target: Option<InputTargetInfo>,
}

impl OverlayController {
    pub fn new(config: AppConfig) -> Self {
        Self {
            config,
            state: OverlayState::Hidden,
            active_target: None,
        }
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn update_config(&mut self, config: AppConfig) -> HostAction {
        self.config = config;
        if let Some(target) = self.active_target.clone() {
            self.on_focus_changed(target)
        } else {
            HostAction::HideOverlay
        }
    }

    pub fn state(&self) -> &OverlayState {
        &self.state
    }

    pub fn should_show_floating_icon(&self) -> bool {
        !matches!(self.state, OverlayState::Hidden)
    }

    pub fn is_listening(&self) -> bool {
        matches!(self.state, OverlayState::Listening { .. })
    }

    /// Updates focus state when the OS reports focus entered or left an input field.
    pub fn on_focus_changed(&mut self, target: InputTargetInfo) -> HostAction {
        let allowed = target.is_editable && !(self.config.hide_on_password_fields && target.is_password);
        if !allowed {
            // Do not immediately drop an active dictation session on transient window flickers
            // unless focus explicitly moved to a password field.
            if self.is_listening() && !target.is_password {
                return HostAction::StartAudioCapture;
            }
            self.active_target = None;
            self.state = OverlayState::Hidden;
            return HostAction::HideOverlay;
        }

        self.active_target = Some(target.clone());
        match &self.state {
            OverlayState::Listening {
                audio_level,
                samples_recorded,
                ..
            } => {
                self.state = OverlayState::Listening {
                    target,
                    audio_level: *audio_level,
                    samples_recorded: *samples_recorded,
                };
                HostAction::StartAudioCapture
            }
            OverlayState::Processing { .. } => {
                self.state = OverlayState::Processing { target };
                HostAction::ShowOverlayIdle
            }
            OverlayState::Hidden | OverlayState::Ready { .. } | OverlayState::Error { .. } => {
                self.state = OverlayState::Ready { target };
                HostAction::ShowOverlayIdle
            }
        }
    }

    /// Toggles recording when the user taps the floating mic icon (or presses the global hotkey).
    pub fn on_mic_tapped(&mut self) -> HostAction {
        match self.state.clone() {
            OverlayState::Ready { target } | OverlayState::Error { target: Some(target), .. } => {
                self.state = OverlayState::Listening {
                    target,
                    audio_level: 0.0,
                    samples_recorded: 0,
                };
                HostAction::StartAudioCapture
            }
            OverlayState::Listening { target, .. } => {
                self.state = OverlayState::Processing { target };
                HostAction::StopAudioCaptureAndTranscribe
            }
            OverlayState::Hidden => {
                if let Some(target) = self.active_target.clone() {
                    self.state = OverlayState::Listening {
                        target,
                        audio_level: 0.0,
                        samples_recorded: 0,
                    };
                    HostAction::StartAudioCapture
                } else {
                    HostAction::HideOverlay
                }
            }
            OverlayState::Processing { .. } | OverlayState::Error { target: None, .. } => {
                HostAction::ShowOverlayIdle
            }
        }
    }

    /// Updates live microphone amplitude and sample count while listening.
    pub fn on_audio_progress(&mut self, audio_level: f32, samples_recorded: usize) {
        if let OverlayState::Listening { target, .. } = &self.state {
            self.state = OverlayState::Listening {
                target: target.clone(),
                audio_level: audio_level.clamp(0.0, 1.0),
                samples_recorded,
            };
        }
    }

    /// Resets back to Ready (or Hidden if focus was lost) after transcription completes.
    pub fn on_transcription_finished(&mut self) {
        if let Some(target) = self.active_target.clone() {
            self.state = OverlayState::Ready { target };
        } else {
            self.state = OverlayState::Hidden;
        }
    }

    /// Records an error while keeping the floating icon visible if an input is still focused.
    pub fn on_transcription_error(&mut self, message: impl Into<String>) {
        self.state = OverlayState::Error {
            target: self.active_target.clone(),
            message: message.into(),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn editable_target() -> InputTargetInfo {
        InputTargetInfo {
            is_editable: true,
            is_password: false,
            app_id: "notepad.exe".into(),
            field_hint: "Editor".into(),
            rect: None,
        }
    }

    #[test]
    fn hides_on_password_field_by_default() {
        let mut ctrl = OverlayController::new(AppConfig::default());
        let mut target = editable_target();
        target.is_password = true;

        assert_eq!(ctrl.on_focus_changed(target), HostAction::HideOverlay);
        assert!(!ctrl.should_show_floating_icon());
    }

    #[test]
    fn toggles_listening_on_mic_tap() {
        let mut ctrl = OverlayController::new(AppConfig::default());
        assert_eq!(ctrl.on_focus_changed(editable_target()), HostAction::ShowOverlayIdle);
        assert!(ctrl.should_show_floating_icon());

        assert_eq!(ctrl.on_mic_tapped(), HostAction::StartAudioCapture);
        assert!(ctrl.is_listening());

        assert_eq!(ctrl.on_mic_tapped(), HostAction::StopAudioCaptureAndTranscribe);
        assert!(!ctrl.is_listening());

        ctrl.on_transcription_finished();
        assert!(matches!(ctrl.state(), OverlayState::Ready { .. }));
    }
}
