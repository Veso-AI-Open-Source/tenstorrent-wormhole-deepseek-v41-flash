use anyhow::{anyhow, Result};
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

/// Chat template family, picked from the container's model_type on load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Template {
    ChatML,
    Gemma,
    /// Moonshot Kimi (K2/K3/Kimi-Linear): `<|im_user|>name<|im_middle|>text<|im_end|>`.
    Kimi,
    /// DeepSeek-V4.1 in non-thinking ("chat") mode, per the checkpoint's `encoding/encoding.py`.
    DeepSeekV41,
}

impl Template {
    pub fn for_model_type(model_type: &str) -> Self {
        if model_type.contains("gemma") {
            Template::Gemma
        } else if model_type.contains("kimi") {
            Template::Kimi
        } else if model_type.contains("deepseek_v41") {
            Template::DeepSeekV41
        } else {
            Template::ChatML
        }
    }

    /// Generation stops (client-visible text is truncated) at any of these.
    pub fn stops(self) -> &'static [&'static str] {
        match self {
            Template::ChatML => &["<|im_end|>", "<|endoftext|>"],
            // Gemma 4 canonical: turns close with <turn|>; a thinking model
            // may also open a new channel — cut there too.
            Template::Gemma => &["<turn|>", "<|channel>", "<eos>"],
            // eos_token_id in generation_config.json is <|im_end|> (163586);
            // [EOS]/[EOT] are belt and braces for a truncated container.
            Template::Kimi => &["<|im_end|>", "[EOS]", "[EOT]"],
            Template::DeepSeekV41 => &["<｜end▁of▁sentence｜>", "<｜User｜>"],
        }
    }
}

/// Everything generation needs that swaps together with the container on
/// /engine/load: the tokenizer and the chat template.
#[derive(Clone)]
pub struct ChatCtx {
    pub tok: Arc<Tok>,
    pub template: Template,
}

impl ChatCtx {
    /// Render messages with the container's template and append the
    /// assistant generation prefix.
    pub fn render<'a>(&self, messages: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
        match self.template {
            Template::ChatML => render_chatml(messages),
            Template::Gemma => render_gemma(messages),
            Template::Kimi => render_kimi(messages),
            Template::DeepSeekV41 => render_deepseek_v41(messages),
        }
    }
}

pub fn render_chatml<'a>(messages: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Gemma 4 canonical template (chat_template.jinja, 2026-07-09): turns are
/// `<|turn>role\n...<turn|>`, roles are only user/model (system text rides as
/// a user turn), and the generation prompt opens an EMPTY thought channel
/// (`<|channel>thought\n<channel|>`) = thinking disabled, answer directly.
pub fn render_gemma<'a>(messages: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut out = String::from("<bos>");
    for (role, content) in messages {
        let role = if role == "assistant" { "model" } else { "user" };
        out.push_str("<|turn>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<turn|>\n");
    }
    out.push_str("<|turn>model\n<|channel>thought\n<channel|>");
    out
}

/// Moonshot Kimi template (chat_template.jinja shipped with
/// Kimi-Linear-48B-A3B-Instruct, byte-identical to Kimi-K3's): every turn is
/// `<|im_{user,assistant,system}|>{name}<|im_middle|>{content}<|im_end|>` and
/// the generation prompt is `<|im_assistant|>assistant<|im_middle|>`.
/// Plain ChatML would be actively wrong here: `<|im_start|>` is not in Kimi's
/// vocabulary at all, so it would be tokenized as literal text.
pub fn render_kimi<'a>(messages: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str(match role {
            "user" => "<|im_user|>",
            "assistant" => "<|im_assistant|>",
            _ => "<|im_system|>",
        });
        out.push_str(role);
        out.push_str("<|im_middle|>");
        out.push_str(content);
        out.push_str("<|im_end|>");
    }
    out.push_str("<|im_assistant|>assistant<|im_middle|>");
    out
}

/// DeepSeek-V4.1 "chat" (non-thinking) mode, byte-identical to `encode_messages(.., thinking_mode="chat")`
/// from the checkpoint's `encoding/encoding.py` for plain text turns:
/// `<bos>[<｜System｜>sys]<｜User｜>u<｜Assistant｜></think>a<eos><｜User｜>u2<｜Assistant｜></think>`.
/// The closing `</think>` right after the assistant tag is what switches thinking off.
pub fn render_deepseek_v41<'a>(messages: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    for (role, content) in messages {
        match role {
            "assistant" => {
                out.push_str("<｜Assistant｜></think>");
                out.push_str(content);
                out.push_str("<｜end▁of▁sentence｜>");
            }
            "user" => {
                out.push_str("<｜User｜>");
                out.push_str(content);
            }
            _ => {
                out.push_str("<｜System｜>");
                out.push_str(content);
            }
        }
    }
    out.push_str("<｜Assistant｜></think>");
    out
}

/// Truncate `text` at the first stop string, if any. Returns the (possibly
/// shortened) text and whether a stop string was found.
pub fn strip_stop<'a>(text: &'a str, stops: &[&str]) -> (&'a str, bool) {
    let mut cut = None;
    for s in stops {
        if let Some(pos) = text.find(s) {
            cut = Some(cut.map_or(pos, |c: usize| c.min(pos)));
        }
    }
    match cut {
        Some(pos) => (&text[..pos], true),
        None => (text, false),
    }
}

pub struct Tok {
    inner: Tokenizer,
}

impl Tok {
    pub fn load(path: &Path) -> Result<Self> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| anyhow!("loading tokenizer {}: {e}", path.display()))?;
        Ok(Self { inner })
    }

    /// Encode WITHOUT special-token addition; the chat template supplies them.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("encode: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode keeping special tokens visible so stop strings can be found.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| anyhow!("decode: {e}"))
    }
}

/// Incremental decoder: feed one token id at a time, get back the newly
/// produced text. Decodes the full sequence each step and diffs against the
/// previously emitted prefix so multi-byte/multi-token characters render
/// correctly. Stops emitting once a stop string appears.
pub struct StreamDecoder {
    cc: ChatCtx,
    ids: Vec<u32>,
    prev: String,
    pub finished: bool,
}

impl StreamDecoder {
    pub fn new(cc: ChatCtx) -> Self {
        Self {
            cc,
            ids: Vec::new(),
            prev: String::new(),
            finished: false,
        }
    }

    pub fn push(&mut self, id: u32) -> Result<String> {
        if self.finished {
            return Ok(String::new());
        }
        self.ids.push(id);
        let full = self.cc.tok.decode(&self.ids)?;
        let (kept, stopped) = strip_stop(&full, self.cc.template.stops());
        let kept = kept.to_string();
        if stopped {
            self.finished = true;
        }
        let delta = kept
            .strip_prefix(self.prev.as_str())
            .unwrap_or("")
            .to_string();
        self.prev = kept;
        if !self.finished && self.ids.len() >= 32 && !self.prev.ends_with('\u{FFFD}') {
            let max_stop_len = self
                .cc
                .template
                .stops()
                .iter()
                .map(|s| s.len())
                .max()
                .unwrap_or(0);
            let n = self.ids.len();
            let mut keep = 8usize;
            let mut tries = 0usize;
            while keep + 8 <= n && tries < 8 {
                tries += 1;
                let tail = self.cc.tok.decode(&self.ids[n - keep..])?;
                if tail.len() >= max_stop_len
                    && !tail.starts_with('\u{FFFD}')
                    && !tail.ends_with('\u{FFFD}')
                    && self.prev.ends_with(&tail)
                {
                    self.ids.drain(..n - keep);
                    self.prev = tail;
                    break;
                }
                keep += if tail.len() < max_stop_len { 4 } else { 1 };
            }
        }
        Ok(delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Kimi container ships no tokenizer.json (only tiktoken.model); the
    /// byte-identical one from Kimi-K3 is copied in beside it. If that copy is
    /// present, prove the template's markers are real single tokens -- if they
    /// tokenize as plain text the model sees a prompt it was never trained on.
    const KIMI_TOK: &str = concat!(
        env!("HOME"),
        "/.cache/huggingface/hub/models--moonshotai--Kimi-Linear-48B-A3B-Instruct",
        "/snapshots/e1df551a447157d4658b573f9a695d57658590e9/tokenizer.json"
    );

    #[test]
    fn kimi_template_shape() {
        let s = render_kimi([("system", "be nice"), ("user", "hi"), ("assistant", "yo")]);
        assert_eq!(
            s,
            "<|im_system|>system<|im_middle|>be nice<|im_end|>\
             <|im_user|>user<|im_middle|>hi<|im_end|>\
             <|im_assistant|>assistant<|im_middle|>yo<|im_end|>\
             <|im_assistant|>assistant<|im_middle|>"
        );
    }

    #[test]
    fn kimi_picked_for_kimi_models() {
        assert_eq!(Template::for_model_type("kimi_linear"), Template::Kimi);
        assert_eq!(Template::for_model_type("qwen3_5_moe"), Template::ChatML);
        assert_eq!(Template::for_model_type("gemma4"), Template::Gemma);
        assert_eq!(Template::for_model_type("deepseek_v41"), Template::DeepSeekV41);
        // byte-identical to encoding.py encode_messages(.., thinking_mode="chat")
        assert_eq!(
            render_deepseek_v41([("system", "SYS"), ("user", "U1"), ("assistant", "A1"), ("user", "U2")]),
            "<｜begin▁of▁sentence｜><｜System｜>SYS<｜User｜>U1<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U2<｜Assistant｜></think>"
        );
    }

    #[test]
    fn kimi_markers_are_single_tokens() {
        if !std::path::Path::new(KIMI_TOK).exists() {
            eprintln!("skipping: no Kimi tokenizer at {KIMI_TOK}");
            return;
        }
        let tok = Tok::load(std::path::Path::new(KIMI_TOK)).expect("load kimi tokenizer");
        for m in ["<|im_user|>", "<|im_assistant|>", "<|im_system|>", "<|im_middle|>", "<|im_end|>"] {
            let ids = tok.encode(m).expect("encode");
            assert_eq!(ids.len(), 1, "{m} tokenized as {ids:?}, expected one id");
        }
        // <|im_end|> must be the id generation_config.json stops on
        assert_eq!(tok.encode("<|im_end|>").unwrap(), vec![163586]);
        let rendered = render_kimi([("user", "hi")]);
        assert!(tok.encode(&rendered).unwrap().len() < 12, "template is compact");
        // plain text must round-trip
        let txt = "Hello, world! 你好 123.";
        assert_eq!(tok.decode(&tok.encode(txt).unwrap()).unwrap(), txt);
        // ids the engine harness uses as its standard prompt must decode to
        // real words -- that is the cross-check that this really is Kimi's
        // vocabulary and not just a same-sized stand-in.
        eprintln!("FLOOR oracle greedy_ids decode to: {:?}", tok.decode(
            &[19136, 381, 33853, 16397, 4170, 19180, 0, 6806, 24980, 72, 11, 261]).unwrap());
        let known = tok.decode(&[19180, 11, 1573, 554, 398, 30]).unwrap();
        eprintln!("engine prompt ids decode to: {known:?}");
        assert!(known.contains("Hello") || known.contains("hello"), "got {known:?}");
    }

    #[test]
    fn strip_stop_cuts_at_kimi_end() {
        let (t, hit) = strip_stop("hello<|im_end|>junk", Template::Kimi.stops());
        assert_eq!((t, hit), ("hello", true));
    }

    #[test]
    fn stream_decoder_sliding_anchor_matches_naive_decode() {
        // Build an in-memory ByteLevel WordLevel tokenizer covering multi-byte UTF-8 and split stop tokens.
        // ByteLevel maps: 0x20->U+0120, 0x81->U+0123, 0x96->U+0138, 0x9C->U+013E; 0xA1..0xAC & 0xAE..0xFF stay literal.
        let tok_json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "a": 0,
                    "Ġhello": 1,
                    "Ġworld": 2,
                    "Ã": 3,
                    "©": 4,
                    "æ": 5,
                    "¼": 6,
                    "¢": 7,
                    "ð": 8,
                    "¨": 9,
                    "®": 10,
                    "°": 11,
                    "<ï½\u013eend": 12,
                    "â\u0138\u0123of": 13,
                    "â\u0138\u0123sentenceï½\u013e>": 14,
                    "junk": 15
                },
                "unk_token": "a"
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            }
        }"#;
        let inner = Tokenizer::from_bytes(tok_json.as_bytes()).expect("in-memory tokenizer");
        let tok = Arc::new(Tok { inner });
        assert_eq!(tok.decode(&[3, 4]).unwrap(), "é");
        assert_eq!(tok.decode(&[5, 6, 7]).unwrap(), "漢");
        assert_eq!(tok.decode(&[8, 9, 10, 11]).unwrap(), "\u{28BB0}");
        assert_eq!(tok.decode(&[12, 13, 14]).unwrap(), "<｜end▁of▁sentence｜>");

        let cc = ChatCtx {
            tok,
            template: Template::DeepSeekV41,
        };

        // Sequence 1: 120+ mixed word + multi-token UTF-8 + split DeepSeekV41 stop string + trailing junk
        let mut seq1: Vec<u32> = Vec::new();
        for i in 0..14u32 {
            seq1.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]); // 154 tokens, hits >=32 multiple times
            if i % 3 == 0 {
                seq1.push(0);
            }
        }
        seq1.extend_from_slice(&[12, 13, 14, 15, 1, 15]);

        // Sequence 2: 120 single-byte "a" tokens + split 28-byte stop string + junk (exercises fallback keep when 8 tokens < max_stop_len)
        let mut seq2: Vec<u32> = vec![0; 120];
        seq2.extend_from_slice(&[12, 13, 14, 15, 0]);

        for seq in [&seq1, &seq2] {
            let mut sd = StreamDecoder::new(cc.clone());
            let mut naive_ids: Vec<u32> = Vec::new();
            let mut naive_prev = String::new();
            let mut naive_finished = false;
            let mut got_all = String::new();
            let mut exp_all = String::new();

            for &id in seq {
                let d_got = sd.push(id).unwrap();
                let d_exp = if naive_finished {
                    String::new()
                } else {
                    naive_ids.push(id);
                    let full = cc.tok.decode(&naive_ids).unwrap();
                    let (kept, stopped) = strip_stop(&full, cc.template.stops());
                    let kept = kept.to_string();
                    if stopped {
                        naive_finished = true;
                    }
                    let d = kept.strip_prefix(naive_prev.as_str()).unwrap_or("").to_string();
                    naive_prev = kept;
                    d
                };
                assert_eq!(d_got, d_exp, "token delta mismatch at id={id}");
                assert_eq!(sd.finished, naive_finished);
                assert!(sd.ids.len() <= 64, "sliding anchor did not bound buffer: len={}", sd.ids.len());
                got_all.push_str(&d_got);
                exp_all.push_str(&d_exp);
            }
            assert!(sd.finished);
            assert_eq!(got_all, exp_all);
            assert!(!got_all.contains("<｜end▁of▁sentence｜>"));
            assert!(!got_all.contains("junk"));
        }
    }
}
