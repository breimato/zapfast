use super::*;
use crate::dictation::{Error, Event, Job};
use crate::i18n::gettext;
use std::sync::mpsc::TryRecvError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VoiceTranscript {
    Pending,
    Text(String),
    Failed,
    Setup(Option<Error>),
}

#[derive(Default)]
pub(super) struct VoiceTranscripts {
    owner: Option<(AccountId, ChatId)>,
    entries: HashMap<String, VoiceTranscript>,
    pending: Option<PendingVoiceTranscript>,
}

struct PendingVoiceTranscript {
    id: String,
    model: Option<std::path::PathBuf>,
    job: Option<Job>,
}

pub(crate) fn can_transcribe_voice_note(message: &Message) -> bool {
    message.from_me
        && matches!(
            message.status,
            Delivery::Sent | Delivery::Delivered | Delivery::Read | Delivery::Played
        )
        && matches!(
            message.content,
            Content::Audio {
                voice_note: true,
                ..
            }
        )
}

impl App {
    pub(crate) fn voice_transcripts(
        &self,
        chat: &str,
    ) -> Option<&HashMap<String, VoiceTranscript>> {
        let (account, owner_chat) = self.voice_transcripts.owner.as_ref()?;
        (account == &self.account().id && owner_chat == chat)
            .then_some(&self.voice_transcripts.entries)
    }

    #[cfg(any(test, feature = "demo"))]
    pub(crate) fn preview_voice_transcript(&mut self, chat: ChatId, message: String, text: String) {
        self.voice_transcripts = VoiceTranscripts {
            owner: Some((self.account().id.clone(), chat)),
            entries: HashMap::from([(message, VoiceTranscript::Text(text))]),
            pending: None,
        };
    }

    pub(super) fn clear_voice_transcripts_for(&mut self, chat: &str) {
        if self.voice_transcripts(chat).is_some() {
            self.voice_transcripts = VoiceTranscripts::default();
        }
    }

    pub(super) fn dismiss_voice_note_setup(&mut self, chat: &str, message: &str) {
        if matches!(
            self.voice_transcripts(chat)
                .and_then(|entries| entries.get(message)),
            Some(VoiceTranscript::Setup(_))
        ) {
            self.voice_transcripts.entries.remove(message);
        }
    }

    pub(super) fn start_voice_transcription(
        &mut self,
        chat: ChatId,
        message: String,
        choose: bool,
    ) {
        let Some(media) = self.voice_note_for_transcription(&chat, &message) else {
            return;
        };
        let download = media.path.is_none();
        if self.voice_transcripts(&chat).is_none() {
            self.voice_transcripts = VoiceTranscripts {
                owner: Some((self.account().id.clone(), chat.clone())),
                ..Default::default()
            };
        }
        if self.voice_transcripts.pending.is_some() {
            self.toast_error(gettext(
                self.locale,
                "A voice message is already being transcribed.",
            ));
            return;
        }
        let entry = self.voice_transcripts.entries.get(&message);
        if choose && !matches!(entry, Some(VoiceTranscript::Setup(_))) {
            return;
        }
        let model = self.settings.dictation_model.clone();
        if !choose && model.as_ref().is_none_or(|path| !path.is_file()) {
            self.voice_transcripts
                .entries
                .insert(message, VoiceTranscript::Setup(model.map(|_| Error::Model)));
            return;
        }
        if download && !self.link.is_connected() {
            self.toast_error(gettext(
                self.locale,
                "Connect to download this voice message.",
            ));
            return;
        }
        self.voice_transcripts
            .entries
            .insert(message.clone(), VoiceTranscript::Pending);
        self.voice_transcripts.pending = Some(PendingVoiceTranscript {
            id: message.clone(),
            model: if choose { None } else { model },
            job: None,
        });
        if download {
            self.actions.push(Action::Download {
                manual: true,
                card: None,
                chat,
                message,
            });
        }
    }

    fn voice_note_for_transcription(&self, chat: &str, message: &str) -> Option<&Media> {
        if self.window_hidden
            || self.app_lock.is_locked()
            || !self.chat_view()
            || self.current_chat().is_none_or(|current| current.id != chat)
        {
            return None;
        }
        let message = self.conversations.get(chat)?.message(message)?;
        can_transcribe_voice_note(message)
            .then(|| message.content.media())
            .flatten()
    }

    pub(super) fn tick_voice_transcripts(&mut self) {
        let Some((account, chat)) = self.voice_transcripts.owner.clone() else {
            return;
        };
        if account != self.account().id
            || self.open_chat.as_ref() != Some(&chat)
            || self.window_hidden
            || self.app_lock.is_locked()
            || !self.chat_view()
            || self.current_chat().is_none()
        {
            self.voice_transcripts = VoiceTranscripts::default();
            return;
        }
        let Some(mut pending) = self.voice_transcripts.pending.take() else {
            return;
        };
        let Some(media) = self.voice_note_for_transcription(&chat, &pending.id) else {
            self.voice_transcripts.entries.remove(&pending.id);
            return;
        };
        if pending.job.is_none() {
            if let Some(audio) = &media.path {
                pending.job = Job::voice_note(
                    pending.model.take(),
                    audio.clone(),
                    self.locale,
                    self.waker.clone(),
                )
                .ok();
                if pending.job.is_none() {
                    self.finish_voice_transcription(pending.id, Err(Error::Worker));
                    return;
                }
            } else if !matches!(media.state, MediaState::Downloading) {
                self.finish_voice_transcription(pending.id, Err(Error::AudioFile));
                return;
            }
        }
        if let Some(job) = &pending.job {
            loop {
                match job.events.try_recv() {
                    Ok(Event::Validated(path)) => {
                        self.voice_transcripts
                            .entries
                            .retain(|_, entry| !matches!(entry, VoiceTranscript::Setup(_)));
                        if self.settings.dictation_model.as_ref() != Some(&path) {
                            self.settings.dictation_model = Some(path);
                            self.mark_settings_dirty();
                        }
                    }
                    Ok(Event::Done(result)) => {
                        self.finish_voice_transcription(pending.id, result);
                        return;
                    }
                    Err(TryRecvError::Disconnected) => {
                        self.finish_voice_transcription(pending.id, Err(Error::Worker));
                        return;
                    }
                    Err(TryRecvError::Empty) => break,
                    _ => {}
                }
            }
        }
        self.voice_transcripts.pending = Some(pending);
    }

    fn finish_voice_transcription(&mut self, id: String, result: Result<String, Error>) {
        let entry = match result {
            Ok(text) => VoiceTranscript::Text(text),
            Err(Error::Cancelled) => {
                self.voice_transcripts.entries.remove(&id);
                return;
            }
            Err(error @ (Error::Model | Error::Language)) => VoiceTranscript::Setup(Some(error)),
            Err(error) => {
                let message = match error {
                    Error::AudioFile => gettext(self.locale, "Could not read the voice message."),
                    Error::Empty => gettext(
                        self.locale,
                        "No speech was recognized in this voice message.",
                    ),
                    _ => gettext(self.locale, "Could not transcribe the voice message."),
                };
                self.toast_error(message);
                VoiceTranscript::Failed
            }
        };
        self.voice_transcripts.entries.insert(id, entry);
    }
}
