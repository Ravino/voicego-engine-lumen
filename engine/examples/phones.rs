use lumen_tts::frontend;
use lumen_tts::voice::VoiceKind;
use std::io::{self, BufRead};
fn main() {
    let kind = match std::env::args().nth(1).as_deref() {
        Some("kira") => VoiceKind::Kira,
        Some("mila") => VoiceKind::Mila,
        _ => VoiceKind::Yar,
    };
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let w = line.unwrap();
        let u = frontend::text_to_utterance(&w, kind);
        let s: String = u.syms.iter().map(|&b| b as char).collect();
        println!("{} | {}", w.trim(), s);
    }
}
