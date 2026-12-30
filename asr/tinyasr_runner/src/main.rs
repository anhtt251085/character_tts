//! tinyasr_runner <asr.tzf> <silero_vad.onnx> <lang>
//! stdin: u32 LE byte count, then that many bytes of 16 kHz mono f32 LE. stdout: one JSON string per clip.
use std::io::{Read, Write};

fn json(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => { o.push('\\'); o.push(c) }
            c if (c as u32) < 32 => o.push(' '),
            c => o.push(c),
        }
    }
    o + "\""
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut m = tinyasr::Models::load_file(&a[1], &a[2]).expect("load models");
    m.set_threads(4);
    let (mut input, mut out) = (std::io::stdin().lock(), std::io::stdout().lock());
    let mut n = [0u8; 4];
    while input.read_exact(&mut n).is_ok() {
        let mut buf = vec![0u8; u32::from_le_bytes(n) as usize];
        input.read_exact(&mut buf).expect("clip");
        let pcm: Vec<f32> = buf.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut t = tinyasr::Transcription::new(&m, &a[3], tinyasr::DEFAULT_BEAM).expect("language");
        t.push(&pcm);
        t.finish();
        let mut text = String::new();
        for w in t.by_ref().flatten() {
            if !w.join { text.push(' ') }
            text.push_str(&w.text);
        }
        writeln!(out, "{}", json(text.trim())).unwrap();
        out.flush().unwrap();
    }
}
