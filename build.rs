//! Packs the model of `src/embed.rs`, which is too large for git.
//!
//! The published files are downloaded once into `target/` and checked. `XO_MODEL_DIR` names a folder that already has
//! them, for builds without internet.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

use serde_json::Value;
use sha2::{Digest, Sha256};

/// all-MiniLM-L6-v2 (Apache-2.0) at a fixed version. `Formula/xo.rb` has the same addresses and checksums.
const SOURCE: &str =
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41";
const WEIGHTS: (&str, &str) = ("model.safetensors", "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db");
const VOCABULARY: (&str, &str) = ("vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3");

/// Longer texts are cut, so the later positions are not needed. The same as `MAX_TOKENS` in `src/embed.rs`.
const POSITIONS: usize = 256;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=XO_MODEL_DIR");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let weights = Weights::read(published(WEIGHTS, &out));
    let vocabulary = published(VOCABULARY, &out);
    fs::write(out.join("minilm.bin"), pack(&weights, vocabulary.trim_ascii_end())).expect("cannot write the model");
}

/// The contents of a published file, downloaded if it is not there yet.
fn published((name, sum): (&str, &str), out: &Path) -> Vec<u8> {
    let given = env::var_os("XO_MODEL_DIR").map(PathBuf::from);
    // `target/`, so that debug and release builds share the download.
    let target = out.ancestors().find(|p| p.join("CACHEDIR.TAG").exists()).unwrap_or(out);
    let file = given.clone().unwrap_or_else(|| target.join("minilm")).join(name);
    let valid = |bytes: &Vec<u8>| Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect::<String>() == sum;
    if let Some(bytes) = fs::read(&file).ok().filter(valid) {
        return bytes;
    }
    assert!(given.is_none(), "{} is missing or not the expected version", file.display());
    let part = out.join(name);
    let url = format!("{SOURCE}/{name}");
    let done = Command::new("curl").args(["-fsSL", "--retry", "3", "-o"]).arg(&part).arg(&url).status();
    assert!(
        done.is_ok_and(|s| s.success()),
        "cannot download {url} with curl. To build without internet, set XO_MODEL_DIR to a folder with {} and {}",
        WEIGHTS.0,
        VOCABULARY.0
    );
    let bytes = fs::read(&part).expect("cannot read the download");
    assert!(valid(&bytes), "{url} does not have the expected checksum");
    fs::create_dir_all(file.parent().unwrap_or(out)).expect("cannot create the folder for the model");
    fs::rename(&part, &file).expect("cannot keep the download");
    bytes
}

/// A safetensors file: the length of a JSON header, the header, and the numbers.
struct Weights {
    header: Value,
    numbers: Vec<u8>,
}

impl Weights {
    fn read(mut file: Vec<u8>) -> Self {
        let length = u64::from_le_bytes(file[..8].try_into().expect("8 bytes")) as usize;
        let numbers = file.split_off(8 + length);
        Self { header: serde_json::from_slice(&file[8..]).expect("the header is JSON"), numbers }
    }

    /// The numbers of a matrix or vector, and how many are in a row.
    fn get(&self, name: &str) -> (Vec<f32>, usize) {
        let entry = &self.header[name];
        let number = |v: &Value| v.as_u64().unwrap_or_else(|| panic!("no {name} in the model")) as usize;
        let (start, end) = (number(&entry["data_offsets"][0]), number(&entry["data_offsets"][1]));
        let width = entry["shape"].as_array().and_then(|s| s.last()).map_or(1, number);
        let numbers = self.numbers[start..end].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        (numbers, width)
    }
}

/// Everything in the order in which `Model::load` reads it.
fn pack(weights: &Weights, vocabulary: &[u8]) -> Vec<u8> {
    let mut out = (vocabulary.len() as u32).to_le_bytes().to_vec();
    out.extend(vocabulary);
    let vector = |out: &mut Vec<u8>, name: &str| out.extend(weights.get(name).0.iter().flat_map(|x| x.to_le_bytes()));
    // One scale per row, then a byte per number: a quarter of the size with practically the same results.
    let matrix = |out: &mut Vec<u8>, name: &str, rows: usize| {
        let (numbers, width) = weights.get(name);
        let rows: Vec<_> = numbers.chunks(width).take(rows).collect();
        let scales: Vec<f32> =
            rows.iter().map(|row| row.iter().fold(1e-12_f32, |most, x| most.max(x.abs())) / 127.0).collect();
        out.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
        for (row, scale) in rows.iter().zip(&scales) {
            out.extend(row.iter().map(|x| (x / scale).round_ties_even() as i8 as u8));
        }
    };
    let pair = |out: &mut Vec<u8>, name: &str, is_matrix: bool| {
        let first = format!("{name}.weight");
        if is_matrix {
            matrix(out, &first, usize::MAX)
        } else {
            vector(out, &first)
        }
        vector(out, &format!("{name}.bias"));
    };
    matrix(&mut out, "embeddings.word_embeddings.weight", usize::MAX);
    matrix(&mut out, "embeddings.position_embeddings.weight", POSITIONS);
    matrix(&mut out, "embeddings.token_type_embeddings.weight", 1);
    pair(&mut out, "embeddings.LayerNorm", false);
    for layer in 0..6 {
        for (part, is_matrix) in [
            ("attention.self.query", true),
            ("attention.self.key", true),
            ("attention.self.value", true),
            ("attention.output.dense", true),
            ("attention.output.LayerNorm", false),
            ("intermediate.dense", true),
            ("output.dense", true),
            ("output.LayerNorm", false),
        ] {
            pair(&mut out, &format!("encoder.layer.{layer}.{part}"), is_matrix);
        }
    }
    out
}
