use super::*;
use crate::audio::Live;
use crate::dictation::{Error, Event, Job};
use crate::i18n::gettext;
use std::sync::mpsc::TryRecvError;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictationPhase {
    Setup,
    Loading,
    Listening,
    Transcribing,
    Replace(Error),
}

pub(crate) struct Dictation {
    account: AccountId,
    chat: ChatId,
    locale: Locale,
    pub phase: DictationPhase,
    pub(crate) live: std::sync::Arc<Live>,
    job: Option<Job>,
}

impl App {
    fn dictation_allowed(&self, chat: &str) -> bool {
        !self.window_hidden
            && !self.app_lock.is_locked()
            && self.chat_view()
            && !self.call_live()
            && self.recording.is_none()
            && self.editing.is_none()
            && self.selection.is_none()
            && !self.blocklist.contains(chat)
            && self
                .current_chat()
                .is_some_and(|current| current.id == chat && current.can_send())
    }

    pub(crate) fn dictation_meter(&self) -> Option<(&Live, bool)> {
        let state = self.dictation.as_ref()?;
        match state.phase {
            DictationPhase::Loading => Some((&state.live, false)),
            DictationPhase::Listening => Some((&state.live, true)),
            _ => None,
        }
    }

    #[cfg(any(test, feature = "demo"))]
    pub(crate) fn preview_dictation_capture(&mut self, phase: DictationPhase) {
        if let Some(chat) = self.open_chat.clone() {
            self.dictation = Some(Dictation {
                account: self.account().id.clone(),
                chat,
                locale: self.locale,
                phase,
                live: std::sync::Arc::new(if phase == DictationPhase::Listening {
                    Live::rehearsal()
                } else {
                    Live::default()
                }),
                job: None,
            });
        }
    }

    pub(super) fn cancel_dictation_for(&mut self, chat: &str) {
        if self
            .dictation
            .as_ref()
            .is_some_and(|state| state.account == self.account().id && state.chat == chat)
        {
            self.dictation = None;
        }
    }

    pub(crate) fn start_dictation(&mut self, choose: bool) {
        let Some(chat) = self
            .open_chat
            .clone()
            .filter(|chat| self.dictation_allowed(chat))
        else {
            if self.call_live() || self.recording.is_some() {
                self.toast_error(gettext(self.locale, "The microphone is in use"));
            }
            return;
        };
        if self
            .dictation
            .as_ref()
            .is_some_and(|state| state.job.is_some())
        {
            return;
        }
        let path = self.settings.dictation_model.clone();
        let launch = choose || path.is_some();
        let live = std::sync::Arc::new(Live::default());
        let job = if launch {
            match Job::spawn(
                if choose { None } else { path },
                self.locale,
                self.waker.clone(),
                std::sync::Arc::clone(&live),
            ) {
                Ok(job) => Some(job),
                Err(_) => {
                    self.toast_error(gettext(self.locale, "Could not start dictation"));
                    return;
                }
            }
        } else {
            None
        };
        self.dictation = Some(Dictation {
            account: self.account().id.clone(),
            chat,
            locale: self.locale,
            phase: if launch {
                DictationPhase::Loading
            } else {
                DictationPhase::Setup
            },
            live,
            job,
        });
        self.composer_tools_open = false;
    }

    pub(super) fn finish_dictation(&mut self) {
        if let Some(state) = &mut self.dictation
            && state.phase == DictationPhase::Listening
            && let Some(job) = &state.job
        {
            job.finish();
            state.phase = DictationPhase::Transcribing;
        }
    }

    pub(super) fn tick_dictation(&mut self) {
        let Some(mut state) = self.dictation.take() else {
            return;
        };
        if state.account != self.account().id
            || state.locale != self.locale
            || !self.dictation_allowed(&state.chat)
        {
            return;
        }
        if let Some(job) = &state.job {
            loop {
                let event = match job.events.try_recv() {
                    Ok(event) => event,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => Event::Done(Err(Error::Worker)),
                };
                match event {
                    Event::Validated(path) => {
                        if self.settings.dictation_model.as_ref() != Some(&path) {
                            self.settings.dictation_model = Some(path);
                            self.mark_settings_dirty();
                        }
                    }
                    Event::Listening => {
                        state.phase = DictationPhase::Listening;
                        self.waker.wake();
                    }
                    Event::Transcribing => state.phase = DictationPhase::Transcribing,
                    Event::Done(result) => {
                        state.job = None;
                        match result {
                            Ok(text) => {
                                let previous_link = composer_link(&self.composer);
                                append_transcript(&mut self.composer, &text);
                                if let Some(url) = composer_link(&self.composer)
                                    && Some(&url) != previous_link.as_ref()
                                {
                                    // A recognized URL must not cause a network request.
                                    self.composer_preview = Some(ComposerPreview {
                                        account: state.account,
                                        chat: state.chat,
                                        url,
                                        state: LinkPreviewState::Dismissed,
                                    });
                                }
                            }
                            Err(error @ (Error::Model | Error::Language)) => {
                                state.phase = DictationPhase::Replace(error);
                                self.dictation = Some(state);
                            }
                            Err(Error::Cancelled) => {
                                state.phase = DictationPhase::Setup;
                                self.dictation = Some(state);
                            }
                            Err(error) => {
                                let message = match error {
                                    Error::Microphone => gettext(
                                        self.locale,
                                        "Dictation could not capture from the microphone",
                                    ),
                                    Error::Empty => gettext(
                                        self.locale,
                                        "Dictation did not recognize any speech",
                                    ),
                                    _ => gettext(self.locale, "Could not transcribe the dictation"),
                                };
                                self.toast_error(message);
                            }
                        }
                        return;
                    }
                }
            }
        }
        self.dictation = Some(state);
    }
}

fn append_transcript(draft: &mut String, text: &str) {
    if !draft.is_empty() && !draft.ends_with(char::is_whitespace) {
        draft.push(' ');
    }
    draft.push_str(text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_results_only_apply_to_the_current_draft() {
        for navigation in ["stay", "cancel", "chat", "account", "microphone failure"] {
            let directory = tempfile::tempdir().unwrap();
            let (mut app, _) = super::super::tests::two_accounts(directory.path());
            for account in &mut app.accounts {
                for chat in ["source@s.whatsapp.net", "other@s.whatsapp.net"] {
                    account.chats.push(Chat::new(chat.into(), chat.into()));
                }
            }
            let source = "source@s.whatsapp.net";
            app.open_chat(source.into());
            let (job, sender) = Job::simulated();
            app.dictation = Some(Dictation {
                account: app.account().id.clone(),
                chat: source.into(),
                locale: app.locale,
                phase: DictationPhase::Listening,
                live: Default::default(),
                job: Some(job),
            });
            match navigation {
                "stay" => {
                    app.apply(Action::FinishDictation, &egui::Context::default());
                    assert!(
                        app.dictation
                            .as_ref()
                            .is_some_and(|state| { state.phase == DictationPhase::Transcribing })
                    );
                    assert!(app.recording.is_none());
                }
                "cancel" => app.apply(Action::CancelDictation, &egui::Context::default()),
                "chat" => app.open_chat("other@s.whatsapp.net".into()),
                "account" => {
                    let account = app.accounts[1].id.clone();
                    app.switch_account(&account);
                    app.open_chat(source.into());
                }
                _ => {}
            }
            app.composer = "Borrador vigente".into();
            let result = if navigation == "microphone failure" {
                Err(Error::Microphone)
            } else {
                Ok("Tierra".into())
            };
            let _ = sender.send(Event::Done(result));
            app.tick_dictation();
            let expected = if navigation == "stay" {
                "Borrador vigente Tierra"
            } else {
                "Borrador vigente"
            };
            assert_eq!(app.composer, expected, "{navigation}");
            assert!(app.dictation.is_none());
        }
    }

    #[test]
    fn transcript_is_appended_to_the_current_draft() {
        let mut draft = String::from("Borrador actualizado");
        append_transcript(&mut draft, "Tierra");
        assert_eq!(draft, "Borrador actualizado Tierra");
        draft.push('\n');
        append_transcript(&mut draft, "Movimiento");
        assert_eq!(draft, "Borrador actualizado Tierra\nMovimiento");
    }
}
