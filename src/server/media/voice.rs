//! A TTS reference is an uploaded recording. The only paths handed to the
//! engines are our temporary files, kept alive for the entire batch or stream.
use super::{ApiError, ApiResult, Loaded, TempFiles, extension};
use serde_json::Value;

#[derive(Default)]
pub(super) struct References {
    files: TempFiles,
    texts: Vec<String>,
}

fn strings<'a>(body: &'a Value, key: &'static str) -> ApiResult<Vec<&'a str>> {
    let value = &body[key];
    if value.is_null() {
        return Ok(Vec::new());
    }
    let items = value.as_array().map(Vec::as_slice).unwrap_or_else(|| std::slice::from_ref(value));
    let bad = || ApiError::bad(format!("{key} must be a nonempty string or a list of up to 16 nonempty strings")).param(key);
    if !(1..=16).contains(&items.len()) {
        return Err(bad());
    }
    items
        .iter()
        .map(|v| v.as_str().filter(|t| !t.trim().is_empty()).ok_or_else(bad))
        .collect()
}

impl References {
    pub fn parse(body: &Value) -> ApiResult<Self> {
        let clips = strings(body, "voice_reference")?;
        let texts = strings(body, "voice_reference_text")?;
        if !texts.is_empty() && texts.len() != clips.len() {
            return Err(ApiError::bad("supply one transcript per voice_reference").param("voice_reference_text"));
        }
        let mut files = TempFiles::default();
        for clip in clips {
            let bad = || ApiError::bad("voice_reference requires an audio upload, base64 or a base64 data URL").param("voice_reference");
            let (mime, encoded) = match clip.strip_prefix("data:") {
                Some(data) => {
                    let (mime, data) = data.split_once(";base64,").ok_or_else(bad)?;
                    (Some(mime), data)
                }
                None => (None, clip),
            };
            let bytes = crate::b64::decode(encoded).filter(|b| !b.is_empty()).ok_or_else(bad)?;
            let ext = extension(&bytes, mime, None);
            if !matches!(
                ext.as_str(),
                "wav" | "flac" | "mp3" | "ogg" | "aac" | "mp4" | "m4a" | "mkv" | "webm" | "mov" | "avi"
            ) {
                return Err(bad());
            }
            files.write(&bytes, &ext)?;
        }
        Ok(Self {
            files,
            texts: texts.into_iter().map(str::to_owned).collect(),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.files.0.is_empty()
    }

    pub fn check(&self, model: &Loaded, body: &Value) -> ApiResult<()> {
        if self.is_empty() {
            return Ok(());
        }
        let bad = |msg| ApiError::bad(msg).param("voice_reference");
        if !body["voice"].is_null() && !matches!(model, Loaded::Drama(_)) {
            return Err(bad("use either voice_reference or a named voice"));
        }
        if matches!(model, Loaded::Zonos(_) | Loaded::Arktts(_)) && self.files.0.len() != 1 {
            return Err(bad("this model takes a single reference clip"));
        }
        if matches!(model, Loaded::Zonos(_)) {
            if !self.texts.is_empty() {
                return Err(ApiError::bad("ZONOS3 takes a clip without a transcript").param("voice_reference_text"));
            }
            if body["speaker_mode"] == "reference" {
                return Err(ApiError::bad("ZONOS3 uses speaker_mode embedding for a clip").param("speaker_mode"));
            }
        } else if self.texts.is_empty() && !matches!(model, Loaded::ZonosSmall(_)) {
            return Err(ApiError::bad("voice_reference_text is required for each clip").param("voice_reference_text"));
        }
        if let Loaded::Speech(sp) = model
            && !sp.info().snac_encoder
        {
            return Err(bad("voice cloning requires a SNAC checkpoint with an encoder"));
        }
        Ok(())
    }

    pub fn orpheus(&self, sp: &crate::tts::Speaker) -> ApiResult<Vec<crate::tts::VoiceRef>> {
        self.files
            .0
            .iter()
            .zip(&self.texts)
            .map(|(p, t)| {
                sp.encode_reference_file(p, t)
                    .map_err(|e| ApiError::bad(format!("encode voice reference: {e:#}")).param("voice_reference"))
            })
            .collect()
    }

    pub fn drama(&self) -> Vec<crate::fish::Reference> {
        self.files
            .0
            .iter()
            .zip(&self.texts)
            .map(|(p, t)| crate::fish::Reference::new(p.clone(), t.clone()))
            .collect()
    }

    pub fn zonos_small(&self, o: &mut crate::zonos::small::Speak) -> ApiResult<()> {
        o.transcripts = self.texts.clone();
        let mut duration = 0.0;
        for path in &self.files.0 {
            let (pcm, rate) = crate::voice_isolator::load_audio(path)
                .map_err(|e| ApiError::bad(format!("decode voice reference: {e:#}")).param("voice_reference"))?;
            duration += pcm.len() as f64 / rate as f64;
            if rate == 0 || pcm.len() < rate as usize || duration > 240.0 {
                return Err(
                    ApiError::bad("ZONOS3-Small needs at least 1 second per reference and up to 240 seconds total")
                        .param("voice_reference"),
                );
            }
            o.references.push((pcm, rate));
        }
        Ok(())
    }

    pub fn clip(&self) -> Option<String> {
        self.files.0.first().map(|p| p.to_string_lossy().into_owned())
    }

    pub fn transcript(&self) -> Option<String> {
        self.texts.first().cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn uploaded_references_have_paired_transcripts_and_request_lifetime() {
        let wav = crate::tts::wav_bytes(&[0.1; 32], 16000);
        let data = crate::b64::encode(&wav);
        let refs = References::parse(&json!({"voice_reference":[data,format!("data:audio/wav;base64,{data}")],
                                         "voice_reference_text":["one","two"]}))
        .unwrap();
        let drama = refs.drama();
        assert_eq!(drama.len(), 2);
        assert_eq!(drama[1].text, "two");
        assert_ne!(drama[0].audio, drama[1].audio);
        for r in &drama {
            assert_eq!(std::fs::read(&r.audio).unwrap(), wav);
        }
        drop(refs);
        assert!(drama.iter().all(|r| !r.audio.exists()));
        for body in [
            json!({"voice_reference_text":"oops"}),
            json!({"voice_reference":[]}),
            json!({"voice_reference":"file:///tmp/local.wav"}),
            json!({"voice_reference":"https://example.invalid/ref.wav"}),
            json!({"voice_reference":"data:audio/wav;base64,"}),
            json!({"voice_reference":data,"voice_reference_text":["a","b"]}),
            json!({"voice_reference":[data],"voice_reference_text":""}),
        ] {
            assert!(References::parse(&body).is_err());
        }
    }
}
