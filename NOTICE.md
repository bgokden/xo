# Third-party notices

The built program contains the weights and vocabulary of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by the sentence-transformers project, under the [Apache License 2.0](licenses/Apache-2.0.txt). They are not in this repository: `build.rs` downloads them, converts the weights to 8-bit integers and packs both into one file.

The Rust libraries that xo uses are listed in `Cargo.lock`, each under its own license.
