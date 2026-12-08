//! Local microphone capture and speech recognition. The worker owns all PCM.
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

use transcribe_cpp::{CancelToken, Model, Role, RunOptions, Session};

use crate::audio::{Live, Microphone, chunk_len};
use crate::backend::Waker;
use crate::i18n::{Locale, gettext};

pub(crate) const MODEL_URL: &str = "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q4_K_M.gguf";
const SAMPLE_RATE: u32 = 16_000;
const MAX_CAPTURE_MS: u64 = 30_000;
static LOGGING: Once = Once::new();
static WORKER: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Error {
    Model,
    Language,
    Microphone,
    AudioFile,
    Empty,
    Worker,
    Cancelled,
}

pub(crate) enum Event {
    Validated(PathBuf),
    Listening,
    Transcribing,
    Done(Result<String, Error>),
}

enum Input {
    Microphone(Arc<Live>),
    VoiceNote(PathBuf),
}

pub(crate) struct Job {
    pub events: Receiver<Event>,
    finish: Arc<AtomicBool>,
    cancel: CancelToken,
}

impl Job {
    pub fn spawn(
        path: Option<PathBuf>,
        locale: Locale,
        waker: Waker,
        live: Arc<Live>,
    ) -> std::io::Result<Self> {
        Self::start(path, locale, waker, Input::Microphone(live))
    }

    pub(crate) fn voice_note(
        model: Option<PathBuf>,
        audio: PathBuf,
        locale: Locale,
        waker: Waker,
    ) -> std::io::Result<Self> {
        Self::start(model, locale, waker, Input::VoiceNote(audio))
    }

    fn start(
        path: Option<PathBuf>,
        locale: Locale,
        waker: Waker,
        input: Input,
    ) -> std::io::Result<Self> {
        let (sender, events) = mpsc::channel();
        let finish = Arc::new(AtomicBool::new(false));
        let cancel = CancelToken::new();
        let stop = Arc::clone(&finish);
        let token = cancel.clone();
        std::thread::Builder::new()
            .name("dictation".into())
            .spawn(move || {
                let emit = |event| {
                    let _ = sender.send(event);
                    waker.wake();
                };
                let result = run(path, locale, &stop, &token, input, &emit);
                emit(Event::Done(result));
            })?;
        Ok(Self {
            events,
            finish,
            cancel,
        })
    }

    #[cfg(test)]
    pub(crate) fn simulated() -> (Self, mpsc::Sender<Event>) {
        let (sender, events) = mpsc::channel();
        (
            Self {
                events,
                finish: Arc::default(),
                cancel: CancelToken::new(),
            },
            sender,
        )
    }

    pub fn finish(&self) {
        self.finish.store(true, Ordering::Relaxed);
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

fn language(locale: Locale) -> &'static str {
    match locale {
        Locale::English => "en",
        Locale::PortugueseBrazil | Locale::PortuguesePortugal => "pt",
        Locale::German => "de",
        Locale::Spanish => "es",
        Locale::Italian => "it",
        Locale::French => "fr",
        Locale::Russian => "ru",
        Locale::ChineseSimplified | Locale::ChineseTraditional => "zh",
        Locale::Turkish => "tr",
        Locale::Indonesian => "id",
        Locale::Javanese => "jv",
        Locale::Sundanese => "su",
        Locale::Dutch => "nl",
        Locale::Polish => "pl",
    }
}

fn load(path: &Path) -> Result<(Session, Vec<String>, u64), Error> {
    LOGGING.call_once(transcribe_cpp::disable_logging);
    if !path.is_file() {
        return Err(Error::Model);
    }
    let model = Model::load(path).map_err(|_| Error::Model)?;
    if !model.roles().contains(Role::Asr) {
        return Err(Error::Model);
    }
    let caps = model.capabilities().map_err(|_| Error::Model)?;
    if caps.native_sample_rate != SAMPLE_RATE as i32 {
        return Err(Error::Model);
    }
    let limit = u64::try_from(caps.max_audio_ms).unwrap_or_default();
    let max_ms = if limit == 0 {
        MAX_CAPTURE_MS
    } else {
        limit.min(MAX_CAPTURE_MS)
    };
    Ok((
        model.session().map_err(|_| Error::Model)?,
        caps.languages,
        max_ms,
    ))
}

fn check_language(languages: &[String], code: &str) -> Result<(), Error> {
    if languages.is_empty() || languages.iter().any(|supported| supported == code) {
        Ok(())
    } else {
        Err(Error::Language)
    }
}

fn run(
    path: Option<PathBuf>,
    locale: Locale,
    stop: &AtomicBool,
    cancel: &CancelToken,
    input: Input,
    emit: &impl Fn(Event),
) -> Result<String, Error> {
    let path = match path {
        Some(path) => path,
        None => rfd::FileDialog::new()
            .set_title(gettext(locale, "Choose GGUF model"))
            .add_filter("GGUF", &["gguf"])
            .pick_file()
            .ok_or(Error::Cancelled)?,
    };
    // A cancelled inference may still be winding down. Keep only one model
    // and capture active, and skip queued jobs whose composers have closed.
    let _worker = WORKER.lock().unwrap_or_else(|p| p.into_inner());
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let (mut session, languages, max_ms) = load(&path)?;
    check_language(&languages, language(locale))?;
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    emit(Event::Validated(path));
    match input {
        Input::Microphone(live) => {
            let pcm = capture(max_ms, stop, cancel, &live, emit)?;
            emit(Event::Transcribing);
            session.set_cancel_token(cancel);
            transcribe(&mut session, &pcm, language(locale))
        }
        Input::VoiceNote(audio) => {
            session.set_cancel_token(cancel);
            let pcm = decode_voice_note(&audio)?;
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let samples = (u64::from(SAMPLE_RATE) * max_ms / 1000).max(1) as usize;
            transcribe_segments(&pcm, samples, cancel, |chunk| {
                transcribe(&mut session, chunk, language(locale))
            })
        }
    }
}

fn decode_voice_note(path: &Path) -> Result<Vec<f32>, Error> {
    let limit = crate::model::ATTACHMENT_DOWNLOAD_LIMIT;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|_| Error::AudioFile)?;
    if bytes.len() as u64 > limit {
        return Err(Error::AudioFile);
    }
    let mono = crate::voice::decode(&bytes).map_err(|_| Error::AudioFile)?;
    Ok(crate::call_audio::resample(
        &mono,
        crate::voice::RATE,
        SAMPLE_RATE,
    ))
}

fn transcribe_segments(
    pcm: &[f32],
    samples: usize,
    cancel: &CancelToken,
    mut recognize: impl FnMut(&[f32]) -> Result<String, Error>,
) -> Result<String, Error> {
    let mut parts = Vec::new();
    for segment in pcm.chunks(samples) {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        match recognize(segment) {
            Ok(text) => parts.push(text),
            Err(Error::Empty) => (),
            Err(error) => return Err(error),
        }
    }
    if cancel.is_cancelled() {
        Err(Error::Cancelled)
    } else if parts.is_empty() {
        Err(Error::Empty)
    } else {
        Ok(parts.join(" "))
    }
}

fn capture(
    max_ms: u64,
    stop: &AtomicBool,
    cancel: &CancelToken,
    live: &Live,
    emit: &impl Fn(Event),
) -> Result<Vec<f32>, Error> {
    let mut mic = Microphone::open_dictation().map_err(|_| Error::Microphone)?;
    let rate = mic.rate();
    let channels = mic.channels();
    if rate == 0 || channels == 0 {
        return Err(Error::Microphone);
    }
    let max_samples = (u64::from(rate) * max_ms / 1000) as usize * usize::from(channels);
    let begun = Instant::now();
    let mut samples = Vec::new();
    let chunk = chunk_len(channels, rate);
    let mut measured = 0;
    emit(Event::Listening);
    loop {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        samples.extend(mic.by_ref().take(max_samples - samples.len()));
        if !samples.is_empty() && !live.listening() {
            live.begin();
        }
        for block in samples[measured..].chunks_exact(chunk) {
            live.measure(block);
            measured += chunk;
        }
        if mic.failed() {
            return Err(Error::Microphone);
        }
        if stop.load(Ordering::Relaxed)
            || samples.len() == max_samples
            || begun.elapsed() >= Duration::from_millis(max_ms)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(mic);
    samples.truncate(samples.len() / usize::from(channels) * usize::from(channels));
    Ok(pcm_for_model(&samples, rate, channels))
}

fn pcm_for_model(samples: &[f32], rate: u32, channels: u16) -> Vec<f32> {
    crate::call_audio::resample(
        &crate::call_audio::mono(samples, channels),
        rate,
        SAMPLE_RATE,
    )
}

fn transcribe(session: &mut Session, pcm: &[f32], code: &str) -> Result<String, Error> {
    if pcm.is_empty() || pcm.iter().all(|sample| *sample == 0.0) {
        return Err(Error::Empty);
    }
    let result = session
        .run(
            pcm,
            &RunOptions {
                language: Some(code.to_owned()),
                ..RunOptions::default()
            },
        )
        .map_err(|_| Error::Worker)?;
    let text = result.text.trim();
    if text.is_empty() {
        Err(Error::Empty)
    } else {
        Ok(text.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcription_covers_each_segment_including_the_tail() {
        let token = CancelToken::new();
        let pcm = [1.0, 1.0, 0.0, 0.0, 2.0];
        let text = transcribe_segments(&pcm, 2, &token, |segment| match segment[0] {
            0.0 => Err(Error::Empty),
            1.0 => Ok("first".into()),
            _ => Ok("last".into()),
        });
        assert_eq!(text, Ok("first last".into()));
        token.cancel();
        assert_eq!(
            transcribe_segments(&pcm, 2, &token, |_| panic!("cancelled")),
            Err(Error::Cancelled)
        );
    }

    #[test]
    #[ignore = "requires a local GGUF, ffmpeg, and a Spanish WAV"]
    fn transcribes_a_sent_voice_note_fixture() {
        let model = std::env::var_os("ZAPFAST_DICTATION_MODEL").unwrap();
        let wave = std::env::var_os("ZAPFAST_DICTATION_WAV").unwrap();
        let audio = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(wave)
            .args(["-ac", "1", "-ar", "48000", "-f", "f32le", "-"])
            .output()
            .unwrap();
        assert!(audio.status.success());
        let (samples, remainder) = audio.stdout.as_chunks::<4>();
        assert!(remainder.is_empty());
        let samples: Vec<_> = samples.iter().copied().map(f32::from_le_bytes).collect();
        let dir = tempfile::tempdir().unwrap();
        let note = dir.path().join("sent.ogg");
        std::fs::write(&note, crate::voice::encode(&samples).unwrap()).unwrap();
        let job =
            Job::voice_note(Some(model.into()), note, Locale::Spanish, Waker::default()).unwrap();
        loop {
            let event = job.events.recv_timeout(Duration::from_secs(30)).unwrap();
            if let Event::Done(result) = event {
                let text = result.unwrap().to_lowercase();
                assert!(
                    text.contains("tierra") && text.contains("movimiento"),
                    "{text}"
                );
                break;
            }
        }
    }

    #[test]
    fn stereo_capture_is_mixed_and_resampled_for_inference() {
        for rate in [24_000, 44_100, 48_000] {
            let samples: Vec<_> = [0.25, 0.75].into_iter().cycle().take(rate * 2).collect();
            let pcm = pcm_for_model(&samples, rate as u32, 2);
            assert_eq!(pcm, vec![0.5; SAMPLE_RATE as usize]);
        }
    }

    #[test]
    fn unavailable_models_and_unsupported_languages_fail_validation() {
        assert!(matches!(load(Path::new("")), Err(Error::Model)));
        let languages = vec!["es".to_owned()];
        assert_eq!(
            check_language(&languages, language(Locale::Spanish)),
            Ok(())
        );
        assert_eq!(
            check_language(&languages, language(Locale::Javanese)),
            Err(Error::Language)
        );
    }

    #[test]
    #[ignore = "opens the default hardware microphone"]
    fn captures_from_the_real_microphone() {
        let stop = AtomicBool::new(false);
        let token = CancelToken::new();
        let live = Live::default();
        let pcm = capture(650, &stop, &token, &live, &|_| {}).unwrap();
        assert!(!pcm.is_empty());
        assert!(live.listening());
        assert!(!live.levels().is_empty());
    }

    #[test]
    #[ignore = "requires a local GGUF and a 16 kHz mono PCM WAV"]
    fn transcribes_spanish_fixture() {
        let model = std::env::var_os("ZAPFAST_DICTATION_MODEL").unwrap();
        let wave = std::env::var_os("ZAPFAST_DICTATION_WAV").unwrap();
        let audio = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(wave)
            .args(["-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
            .output()
            .unwrap();
        assert!(audio.status.success());
        let (samples, remainder) = audio.stdout.as_chunks::<4>();
        assert!(remainder.is_empty());
        let pcm: Vec<_> = samples.iter().copied().map(f32::from_le_bytes).collect();
        let (mut session, languages, _) = load(Path::new(&model)).unwrap();
        check_language(&languages, "es").unwrap();
        let text = transcribe(&mut session, &pcm, "es").unwrap().to_lowercase();
        assert!(
            text.contains("tierra") && text.contains("movimiento"),
            "{text}"
        );
    }
}
