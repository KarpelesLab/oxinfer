//! ZONOS3-Small chat format v1. Ten audio columns followed by the text column.
use super::{Speak, Text};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use regex::Regex;
use std::sync::LazyLock;

pub type Row = [u32; 11];
pub const TEXT_PAD: u32 = 41088;
const AUDIO_PAD: u32 = 4097;
const SYSTEM: u32 = 40964;
const USER: u32 = 40965;
const ASSISTANT: u32 = 40966;
pub const END: u32 = 40967;
const AUDIO: u32 = 40968;
const TTS: u32 = 40969;
const ASR: u32 = 40970;
const GENERATE: u32 = 40971;
const CAPTION: u32 = 40972;
const CHAT: u32 = 40973;
const SPEAKER: u32 = 40974;
const BACKCHANNEL: u32 = 40995;
const PAUSE: u32 = 41011;
const PAUSES: u32 = 41022;
const PAUSE_EDGES: [f64; 10] = [0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2., 2.8, 3.7, 5.];

pub fn text_row(id: u32) -> Row {
    let mut r = [AUDIO_PAD; 11];
    r[10] = id;
    r
}

static MARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[(?:(backchannel:)?speaker[: ]([0-9]{1,2})|pause:([0-9]+(?:\.[0-9]+)?)s?)\]").unwrap());
static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[[^\[\]\n]{1,60}\]").unwrap());

fn marker(c: &regex::Captures<'_>) -> Option<u32> {
    if let Some(s) = c.get(3) {
        let secs = s.as_str().parse::<f64>().ok()?;
        let k = PAUSE_EDGES.partition_point(|&x| x <= secs + 1e-9);
        return (k > 0).then_some(PAUSE + k as u32);
    }
    let k = c[2].parse::<u32>().ok()?;
    (1..=16)
        .contains(&k)
        .then_some(if c.get(1).is_some() { BACKCHANNEL + k } else { SPEAKER + k })
}

fn surface(id: u32) -> Option<String> {
    match id {
        40975..=40990 => Some(format!("[speaker:{}]", id - SPEAKER)),
        40996..=41011 => Some(format!("[backchannel:speaker:{}]", id - BACKCHANNEL)),
        41012..=41021 => Some(format!("[pause:{}]", PAUSE_EDGES[(id - PAUSE - 1) as usize])),
        _ => None,
    }
}

pub fn decode(tok: &Tokenizer, ids: &[u32]) -> Result<String> {
    let mut text = String::new();
    let mut plain = Vec::new();
    for &id in ids.iter().chain([&END]) {
        if (4..SYSTEM).contains(&id) {
            plain.push(id - 4);
            continue;
        }
        if !plain.is_empty() {
            text.push_str(&tok.decode(&plain, false).context("decode ZONOS3-Small text")?);
            plain.clear();
        }
        if let Some(m) = surface(id) {
            text.push_str(&m)
        }
    }
    Ok(text)
}

fn encode(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    let mut start = 0;
    for c in MARK.captures_iter(s) {
        if let Some(id) = marker(&c) {
            let m = c.get(0).unwrap();
            if m.start() > start {
                plain(tok, &s[start..m.start()], &mut out)?;
            }
            out.push(id);
            start = m.end();
        }
    }
    if start < s.len() {
        plain(tok, &s[start..], &mut out)?;
    }
    Ok(out)
}

fn plain(tok: &Tokenizer, s: &str, out: &mut Vec<u32>) -> Result<()> {
    let ids = tok.encode(s, false).context("encode ZONOS3-Small text")?;
    ensure!(
        ids.get_ids().iter().all(|&i| i < SYSTEM - 4),
        "ZONOS3-Small: tokenizer produced an invalid id"
    );
    out.extend(ids.get_ids().iter().map(|i| i + 4));
    Ok(())
}

#[derive(Default)]
pub struct Prompt<'a> {
    pub rows: Vec<Row>,
    pub overrides: Vec<(usize, &'a [f32])>,
}
impl<'a> Prompt<'a> {
    fn ids(&mut self, ids: &[u32]) {
        self.rows.extend(ids.iter().copied().map(text_row))
    }
    fn audio(&mut self, emb: &'a [f32], dim: usize) -> Result<()> {
        ensure!(!emb.is_empty() && emb.len().is_multiple_of(dim), "invalid ZONOS3 audio embedding");
        self.ids(&[AUDIO]);
        for v in emb.chunks_exact(dim) {
            self.overrides.push((self.rows.len(), v));
            self.rows.push(text_row(TEXT_PAD));
        }
        Ok(())
    }
    fn instruction(&mut self, tok: &Tokenizer, s: &str, max: usize) -> Result<()> {
        let ids = encode(tok, &format!(" {s}"))?;
        ensure!(ids.len() <= max, "ZONOS3-Small instructions exceed {max} tokens");
        self.ids(&ids);
        Ok(())
    }
}

pub fn question<'a>(tok: &Tokenizer, dim: usize, audio: Option<&'a [f32]>, question: Option<&str>, o: &Text) -> Result<Prompt<'a>> {
    let mut p = Prompt::default();
    let asr = question.is_none();
    ensure!(!asr || o.history.is_empty(), "transcription does not accept chat history");
    if o.caption {
        ensure!(
            !asr && audio.is_some() && o.instructions.as_deref().is_none_or(|s| s.trim().is_empty()),
            "captioning requires audio and no system prompt"
        );
    }
    p.ids(&[
        SYSTEM,
        if asr {
            ASR
        } else if o.caption {
            CAPTION
        } else {
            CHAT
        },
    ]);
    if let Some(target) = o.language.as_deref() {
        ensure!(
            asr && !target.trim().is_empty(),
            "translation requires a target language and an audio transcription request"
        );
        p.instruction(tok, &format!("Translate the speech into {}.", target.trim()), 256)?;
    }
    if let Some(s) = o.instructions.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        p.instruction(tok, s, if asr { 256 } else { 4096 })?;
    }
    ensure!(!asr || p.rows.len() <= 258, "transcription instructions exceed 256 tokens");
    for (user, assistant) in &o.history {
        ensure!(
            !user.trim().is_empty() && !assistant.trim().is_empty(),
            "empty ZONOS3-Small history turn"
        );
        p.ids(&[USER]);
        p.ids(&encode(tok, &format!(" {}", user.trim()))?);
        p.ids(&[ASSISTANT]);
        p.ids(&encode(tok, assistant.trim())?);
        p.ids(&[END]);
        ensure!(p.rows.len() < super::CONTEXT, "ZONOS3-Small chat history exceeds context");
    }
    p.ids(&[USER]);
    if let Some(e) = audio {
        p.audio(e, dim)?;
    }
    // With just a recording, the caption head can analyze the spoken sentence
    // or invent a dialogue. Give it an acoustic question unless one was supplied.
    let question = question
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .or_else(|| o.caption.then_some("Describe the sounds and any voices in this recording."));
    if let Some(q) = question {
        p.ids(&encode(tok, &format!(" {q}"))?);
    }
    p.ids(&[ASSISTANT]);
    Ok(p)
}

fn prepare(s: &str) -> String {
    let mut s = s.trim();
    for (start, end) in [
        ('“', '”'),
        ('„', '“'),
        ('«', '»'),
        ('‹', '›'),
        ('「', '」'),
        ('『', '』'),
        ('‘', '’'),
        ('"', '"'),
    ] {
        if let Some(body) = s.strip_prefix(start) {
            s = body.strip_suffix(end).unwrap_or(body).trim();
            break;
        }
    }
    MARK.replace_all(s, |c: &regex::Captures<'_>| {
        if c.get(3).is_some() && marker(c).is_none() {
            String::new()
        } else {
            c[0].to_string()
        }
    })
    .trim()
    .to_string()
}

/// Each branch has the same speaker exchanges. Extra branches omit one
/// condition and contribute (scale - 1) * (full - unconditioned) to the logits.
pub struct Branch<'a> {
    pub prefix: Prompt<'a>,
    pub turns: Vec<Vec<Row>>,
    pub gain: f32,
}

pub fn speech<'a>(tok: &Tokenizer, dim: usize, text: &str, embeddings: &'a [Vec<f32>], o: &Speak) -> Result<Vec<Branch<'a>>> {
    let mut p = Prompt::default();
    if o.generate {
        ensure!(
            embeddings.is_empty() && o.instructions.is_none(),
            "sound generation takes a description without reference voices or speech instructions"
        );
        p.ids(&[SYSTEM, GENERATE]);
        p.ids(&encode(tok, &format!(" {}", text.trim()))?);
        p.ids(&[ASSISTANT, AUDIO]);
        return Ok(vec![Branch {
            prefix: p,
            turns: vec![vec![]],
            gain: 0.,
        }]);
    }
    for cfg in [o.reference_cfg, o.instruction_cfg, o.tag_cfg] {
        ensure!((1.0..=5.).contains(&cfg), "ZONOS3 guidance must be in 1..=5");
    }
    let text = prepare(text);
    ensure!(!text.is_empty(), "ZONOS3-Small needs speech text");
    let marks: Vec<_> = MARK
        .captures_iter(&text)
        .filter_map(|c| Some((c.get(0)?.range(), marker(&c)?)))
        .collect();
    let pauses = o.pauses || marks.iter().any(|(_, id)| *id > PAUSE);
    let mut order = Vec::new();
    for (_, id) in &marks {
        if *id > PAUSE {
            continue;
        }
        let k = if *id > BACKCHANNEL { *id - BACKCHANNEL } else { *id - SPEAKER } as usize - 1;
        if !order.contains(&k) {
            order.push(k);
        }
    }
    if order.iter().any(|&i| i >= embeddings.len()) {
        order.clear()
    }
    for i in 0..embeddings.len() {
        if !order.contains(&i) {
            order.push(i)
        }
    }
    let renumber = |id: &mut u32| {
        let offset = match *id {
            40975..=40990 => SPEAKER,
            40996..=41011 => BACKCHANNEL,
            _ => return,
        };
        if let Some(i) = order.iter().position(|&i| i + 1 == (*id - offset) as usize) {
            *id = offset + 1 + i as u32
        }
    };
    let speakers: Vec<_> = marks.iter().filter(|(_, id)| pauses && (40975..=40990).contains(id)).collect();
    let mut turns = Vec::new();
    if speakers.is_empty() {
        turns.push((None, text.as_str()));
    } else {
        ensure!(
            speakers[0].0.start == 0,
            "with pauses, speaker turns must begin with [speaker:1] or another speaker label"
        );
        for (i, (m, k)) in speakers.iter().enumerate() {
            let t = text[m.end..speakers.get(i + 1).map_or(text.len(), |s| s.0.start)].trim();
            ensure!(!t.is_empty(), "a speaker turn has no text");
            turns.push((Some(*k), t));
        }
    }
    let mut result = Vec::new();
    let instructions = o.instructions.as_deref().filter(|i| !i.is_empty());
    let mut tags = false;
    let no_tags: Vec<_> = turns
        .iter()
        .map(|(_, t)| {
            let stripped = TAG.replace_all(t, |c: &regex::Captures<'_>| {
                if MARK.is_match(&c[0]) {
                    c[0].to_string()
                } else {
                    tags = true;
                    " ".into()
                }
            });
            static SPACES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]{2,}").unwrap());
            static PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" +([,.!?;:])").unwrap());
            PUNCT.replace_all(&SPACES.replace_all(&stripped, " "), "$1").trim().to_string()
        })
        .collect();
    let tags = tags && no_tags.iter().all(|t| !t.is_empty());
    for (i, scale, active) in [
        (0, 1., true),
        (1, o.reference_cfg, !embeddings.is_empty()),
        (2, o.instruction_cfg, instructions.is_some()),
        (3, o.tag_cfg, tags),
    ] {
        if !active || (i != 0 && scale == 1.) {
            continue;
        }
        let mut p = Prompt::default();
        p.ids(&[SYSTEM, TTS]);
        if pauses {
            p.ids(&[PAUSES]);
        }
        if i != 1 {
            for (slot, &r) in order.iter().enumerate() {
                p.ids(&[SPEAKER + 1 + slot as u32]);
                if let Some(s) = o.transcripts.get(r).filter(|s| !s.is_empty()) {
                    p.ids(&encode(tok, &format!(" {s}"))?);
                }
                p.audio(&embeddings[r], dim)?;
            }
        }
        if i != 2
            && let Some(s) = instructions
        {
            p.instruction(tok, s, 256)?;
        }
        let mut exchanges = Vec::new();
        for (n, (speaker, t)) in turns.iter().enumerate() {
            let mut ids = Vec::new();
            if n != 0 {
                ids.push(END)
            }
            ids.push(USER);
            ids.extend(speaker);
            ids.extend(encode(tok, if i == 3 { no_tags[n].trim() } else { t })?);
            ids.iter_mut().for_each(renumber);
            ids.extend([ASSISTANT, AUDIO]);
            exchanges.push(ids.into_iter().map(text_row).collect());
        }
        result.push(Branch {
            prefix: p,
            turns: exchanges,
            gain: scale - 1.,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tokenizer() -> Result<Tokenizer> {
        Tokenizer::from_bytes(crate::inkling::tiny::byte_tokenizer(&[], 256).to_string())
    }
    fn ids(r: &[Row]) -> Vec<u32> {
        r.iter().map(|row| row[10]).collect()
    }
    #[test]
    fn typed_markers_and_byte_tokens_round_trip() -> Result<()> {
        let t = tokenizer()?;
        let s = "Hi 世界[speaker:16][backchannel:speaker:3][pause:1.23s][pause:6]";
        let tokens = encode(&t, s)?;
        assert_eq!(&tokens[tokens.len() - 4..], &[40990, 40998, 41016, 41021]);
        assert_eq!(
            decode(&t, &tokens)?,
            "Hi 世界[speaker:16][backchannel:speaker:3][pause:1.15][pause:5]"
        );
        assert_eq!(prepare("「[pause:0.2]Hello」"), "Hello");
        assert_eq!(decode(&t, &encode(&t, "[speaker:20]")?)?, "[speaker:20]");
        Ok(())
    }
    #[test]
    fn first_speaker_owns_first_reference_in_every_guidance_pass() -> Result<()> {
        let t = tokenizer()?;
        let o = Speak {
            instructions: Some("calm".into()),
            transcripts: vec!["one".into(), "two".into()],
            ..Speak::default()
        };
        let emb = vec![vec![1., 2.], vec![3., 4., 5., 6.]];
        let b = speech(&t, 2, "[speaker:2]Hi [laughs] there![speaker:1]Bye", &emb, &o)?;
        assert_eq!(b.len(), 4);
        assert_eq!(b[0].prefix.overrides[0].1, &[3., 4.]);
        assert_eq!(b[0].prefix.overrides[2].1, &[1., 2.]);
        assert_eq!(b[0].prefix.overrides.len(), 3);
        assert!(b[1].prefix.overrides.is_empty());
        assert_eq!(b[0].prefix.rows.len(), b[2].prefix.rows.len() + 5);
        for branch in &b {
            assert_eq!(branch.turns.len(), 2);
            assert_eq!(&ids(&branch.turns[0])[..2], &[USER, 40975]);
            assert_eq!(&ids(&branch.turns[1])[..3], &[END, USER, 40976]);
        }
        assert_eq!(decode(&t, &ids(&b[3].turns[0]))?, "[speaker:1]Hi there!");
        assert!(speech(&t, 2, "Hi[speaker:1]Bye", &emb, &o).is_err());
        Ok(())
    }
    #[test]
    fn user_audio_and_chat_history_have_separate_positions() -> Result<()> {
        let t = tokenizer()?;
        let a = [0., 1., 2., 3.];
        let p = question(&t, 2, Some(&a), None, &Text::default())?;
        assert_eq!(ids(&p.rows), [SYSTEM, ASR, USER, AUDIO, TEXT_PAD, TEXT_PAD, ASSISTANT]);
        assert_eq!(p.overrides, [(4, &a[..2]), (5, &a[2..])]);
        let mut o = Text {
            history: vec![("a".into(), "b".into())],
            ..Text::default()
        };
        let p = question(&t, 2, Some(&a), Some("c"), &o)?;
        assert_eq!(
            ids(&p.rows),
            [
                SYSTEM, CHAT, USER, 36, 101, ASSISTANT, 102, END, USER, AUDIO, TEXT_PAD, TEXT_PAD, 36, 103, ASSISTANT
            ]
        );
        assert_eq!(p.overrides[0].0, 10);
        assert!(question(&t, 2, Some(&a), None, &o).is_err());
        o.history.clear();
        o.caption = true;
        let caption = question(&t, 2, Some(&a), Some(""), &o)?;
        assert_eq!(caption.rows[1][10], CAPTION);
        assert_eq!(caption.overrides, [(4, &a[..2]), (5, &a[2..])]);
        assert_eq!(
            decode(&t, &ids(&caption.rows))?,
            " Describe the sounds and any voices in this recording."
        );
        let explicit = question(&t, 2, Some(&a), Some("  What language?  "), &o)?;
        assert_eq!(decode(&t, &ids(&explicit.rows))?, " What language?");
        assert!(question(&t, 2, None, Some("hi"), &o).is_err());
        Ok(())
    }
}
