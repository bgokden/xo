//! Turns a text into a vector, so that texts with a similar meaning can be found.
//!
//! This is all-MiniLM-L6-v2 (Apache-2.0), a BERT with six layers, built into the program: it works without a server and
//! without a download. The model is small, so it needs no machine-learning library, only a fast multiplication of
//! matrices. `build.rs` packs the vocabulary and the weights in the order in which `Model::load` reads them.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// Numbers per vector.
const DIM: usize = 384;
const HEADS: usize = 12;
const HEAD: usize = DIM / HEADS;
const INNER: usize = 4 * DIM;
const LAYERS: usize = 6;
/// Longer texts are cut; the model was trained on shorter ones.
const MAX_TOKENS: usize = 256;
/// Longer words are unknown, as in the original.
const MAX_WORD: usize = 100;

static MODEL: LazyLock<Model> = LazyLock::new(|| Model::load(include_bytes!(concat!(env!("OUT_DIR"), "/minilm.bin"))));

type Vector = Arc<Vec<f32>>;

/// Vectors calculated so far, by text. They are quick to calculate, so they are not saved anywhere.
static KNOWN: LazyLock<Mutex<HashMap<String, Vector>>> = LazyLock::new(Default::default);
/// Texts in `KNOWN`, about 2 KB each. It starts over when it is full.
const MAX_KNOWN: usize = 20_000;

/// The meaning of `text` as a vector of length 1.
pub fn embed(text: &str) -> Vector {
    embed_all(&[text]).remove(0)
}

/// The same for many texts, on all processors. This can take seconds, so async code calls it in `spawn_blocking`.
pub fn embed_all(texts: &[&str]) -> Vec<Vector> {
    let known = || KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let mut found: Vec<Option<Vector>> = {
        let known = known();
        texts.iter().map(|t| known.get(*t).cloned()).collect()
    };
    let mut new: Vec<(&&str, &mut Option<Vector>)> =
        texts.iter().zip(&mut found).filter(|(_, v)| v.is_none()).collect();
    // Long and short texts are spread evenly, because the long ones take longer.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(new.len()).max(1);
    let next = Mutex::new(new.iter_mut());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let job = next.lock().unwrap_or_else(|e| e.into_inner()).next();
                    let Some((text, vector)) = job else { return };
                    **vector = Some(Arc::new(MODEL.embed(text)));
                }
            });
        }
    });
    let mut known = known();
    if known.len() + texts.len() > MAX_KNOWN {
        known.clear();
    }
    let vectors: Vec<Vector> = found.into_iter().map(Option::unwrap_or_default).collect();
    known.extend(texts.iter().zip(&vectors).map(|(t, v)| (t.to_string(), v.clone())));
    vectors
}

/// The places of the `n` texts closest to `query`, the best first, and how close they are.
pub fn closest(query: &str, texts: &[&str], n: usize) -> Vec<(usize, f32)> {
    if texts.is_empty() {
        return vec![];
    }
    let query = embed(query);
    let mut list: Vec<_> = embed_all(texts).iter().map(|v| similarity(&query, v)).enumerate().collect();
    list.sort_by(|a, b| b.1.total_cmp(&a.1));
    list.truncate(n);
    list
}

/// How close two vectors from `embed` are, 1 at most.
pub fn similarity(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b)
}

/// Rows of `DIM` or `INNER` numbers, each stored as one factor and small whole numbers.
struct Matrix {
    scales: Vec<f32>,
    cells: &'static [i8],
    width: usize,
}

impl Matrix {
    fn row(&self, i: usize) -> impl Iterator<Item = f32> {
        self.cells[i * self.width..][..self.width].iter().map(move |&c| c as f32 * self.scales[i])
    }
}

/// Multiplies by a matrix and adds a bias. The weights are unpacked, because they are used for every token.
struct Linear {
    weights: Vec<f32>,
    bias: Vec<f32>,
    width: usize,
}

impl Linear {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let (tokens, from, to) = (x.len() / self.width, self.width, self.bias.len());
        let mut out = self.bias.repeat(tokens);
        multiply([tokens, from, to], Grid(x, from, 1), Grid(&self.weights, 1, from), &mut out, to);
        out
    }
}

/// A matrix inside a slice: the numbers, and the steps from one row and from one column to the next.
struct Grid<'a>(&'a [f32], usize, usize);

/// Adds a * b to `out`, whose rows start every `step` numbers. The sizes are the rows of a, the columns of a, which are
/// also the rows of b, and the columns of b.
fn multiply([rows, inner, columns]: [usize; 3], a: Grid, b: Grid, out: &mut [f32], step: usize) {
    if rows == 0 || inner == 0 || columns == 0 {
        return;
    }
    let fits = |g: &Grid, rows: usize, columns: usize| (rows - 1) * g.1 + (columns - 1) * g.2 < g.0.len();
    assert!(fits(&a, rows, inner) && fits(&b, inner, columns) && fits(&Grid(out, step, 1), rows, columns));
    assert!(step >= columns, "rows of the result must not overlap");
    let (a_rows, a_columns, b_rows, b_columns) = (a.1 as isize, a.2 as isize, b.1 as isize, b.2 as isize);
    let (a, b, out) = (a.0.as_ptr(), b.0.as_ptr(), out.as_mut_ptr());
    // SAFETY: the last number of each matrix is inside its slice, as checked above, and so are all others. Only `out` is
    // written, and nothing else points to it.
    unsafe {
        matrixmultiply::sgemm(
            rows,
            inner,
            columns,
            1.0,
            a,
            a_rows,
            a_columns,
            b,
            b_rows,
            b_columns,
            1.0,
            out,
            step as isize,
            1,
        );
    }
}

/// Brings each token's numbers to the same mean and spread.
struct Norm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &mut [f32]) {
        for x in x.as_chunks_mut::<DIM>().0 {
            let mean = x.iter().sum::<f32>() / DIM as f32;
            let spread = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / DIM as f32 + 1e-12).sqrt();
            for ((v, scale), bias) in x.iter_mut().zip(&self.scale).zip(&self.bias) {
                *v = (*v - mean) / spread * scale + bias;
            }
        }
    }
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    mix: Linear,
    after_mix: Norm,
    widen: Linear,
    narrow: Linear,
    after_narrow: Norm,
}

impl Layer {
    fn apply(&self, x: &mut [f32]) {
        let n = x.len() / DIM;
        let (query, key, value) = (self.query.apply(x), self.key.apply(x), self.value.apply(x));
        let mut seen = vec![0.0; x.len()];
        for head in (0..DIM).step_by(HEAD) {
            // How much each token (row) looks at each other token (column).
            let mut attention = vec![0.0; n * n];
            multiply([n, HEAD, n], Grid(&query[head..], DIM, 1), Grid(&key[head..], 1, DIM), &mut attention, n);
            attention.chunks_exact_mut(n).for_each(softmax);
            multiply([n, n, HEAD], Grid(&attention, n, 1), Grid(&value[head..], DIM, 1), &mut seen[head..], DIM);
        }
        add(x, &self.mix.apply(&seen));
        self.after_mix.apply(x);
        let mut wide = self.widen.apply(x);
        wide.iter_mut().for_each(|v| *v = gelu(*v));
        add(x, &self.narrow.apply(&wide));
        self.after_narrow.apply(x);
    }
}

struct Model {
    vocabulary: HashMap<&'static str, usize>,
    words: Matrix,
    positions: Matrix,
    kind: Matrix,
    norm: Norm,
    layers: Vec<Layer>,
}

impl Model {
    fn load(bytes: &'static [u8]) -> Self {
        let mut file = Reader(bytes);
        let size = u32::from_le_bytes(file.take(4).try_into().expect("four bytes")) as usize;
        let vocabulary = std::str::from_utf8(file.take(size)).expect("the vocabulary is text");
        let vocabulary: HashMap<_, _> = vocabulary.split('\n').enumerate().map(|(i, word)| (word, i)).collect();
        let model = Self {
            words: file.matrix(vocabulary.len(), DIM),
            positions: file.matrix(MAX_TOKENS, DIM),
            kind: file.matrix(1, DIM),
            norm: file.norm(),
            layers: (0..LAYERS).map(|_| file.layer()).collect(),
            vocabulary,
        };
        assert!(file.0.is_empty(), "the model file is longer than expected");
        model
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let tokens = self.tokens(text);
        let mut x = Vec::with_capacity(tokens.len() * DIM);
        for (i, token) in tokens.iter().enumerate() {
            let parts = self.words.row(*token).zip(self.positions.row(i)).zip(self.kind.row(0));
            x.extend(parts.map(|((word, position), kind)| word + position + kind));
        }
        self.norm.apply(&mut x);
        self.layers.iter().for_each(|layer| layer.apply(&mut x));
        let mut sum = vec![0.0; DIM];
        x.as_chunks::<DIM>().0.iter().for_each(|token| add(&mut sum, token));
        let length = dot(&sum, &sum).sqrt().max(1e-12);
        sum.iter().map(|v| v / length).collect()
    }

    /// Numbers of the words, or of the longest known pieces of words, between a start and an end mark.
    fn tokens(&self, text: &str) -> Vec<usize> {
        let mut tokens = vec![self.vocabulary["[CLS]"]];
        for word in words(text) {
            match self.pieces(&word) {
                Some(pieces) => tokens.extend(pieces),
                None => tokens.push(self.vocabulary["[UNK]"]),
            }
            // One long word does not make the text longer than needed.
            if tokens.len() >= MAX_TOKENS {
                break;
            }
        }
        tokens.truncate(MAX_TOKENS - 1);
        tokens.push(self.vocabulary["[SEP]"]);
        tokens
    }

    fn pieces(&self, word: &str) -> Option<Vec<usize>> {
        if word.chars().count() > MAX_WORD {
            return None;
        }
        let (mut pieces, mut rest) = (Vec::new(), word);
        while !rest.is_empty() {
            let ends = rest.char_indices().map(|(i, c)| i + c.len_utf8()).rev();
            let mut found = ends.filter_map(|end| {
                let id = match pieces.is_empty() {
                    true => self.vocabulary.get(&rest[..end]),
                    false => self.vocabulary.get(format!("##{}", &rest[..end]).as_str()),
                };
                Some((*id?, end))
            });
            let (id, end) = found.next()?;
            drop(found);
            pieces.push(id);
            rest = &rest[end..];
        }
        Some(pieces)
    }
}

/// Reads the parts of the model file one after the other.
struct Reader(&'static [u8]);

impl Reader {
    fn take(&mut self, n: usize) -> &'static [u8] {
        let (part, rest) = self.0.split_at(n);
        self.0 = rest;
        part
    }

    fn numbers(&mut self, n: usize) -> Vec<f32> {
        self.take(4 * n).as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn matrix(&mut self, rows: usize, width: usize) -> Matrix {
        let scales = self.numbers(rows);
        let bytes = self.take(rows * width);
        // SAFETY: `u8` and `i8` have the same size and alignment, and every value is valid for both.
        let cells = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) };
        Matrix { scales, cells, width }
    }

    fn linear(&mut self, from: usize, to: usize) -> Linear {
        let matrix = self.matrix(to, from);
        Linear { weights: (0..to).flat_map(|i| matrix.row(i)).collect(), bias: self.numbers(to), width: from }
    }

    fn norm(&mut self) -> Norm {
        Norm { scale: self.numbers(DIM), bias: self.numbers(DIM) }
    }

    fn layer(&mut self) -> Layer {
        Layer {
            query: self.linear(DIM, DIM),
            key: self.linear(DIM, DIM),
            value: self.linear(DIM, DIM),
            mix: self.linear(DIM, DIM),
            after_mix: self.norm(),
            widen: self.linear(DIM, INNER),
            narrow: self.linear(INNER, DIM),
            after_narrow: self.norm(),
        }
    }
}

/// Words in lower case without accents; punctuation and Chinese characters stand alone.
fn words(text: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    for c in text.to_lowercase().nfd().filter(|c| !is_combining_mark(*c)) {
        if c.is_whitespace() {
            words.push(String::new());
        } else if c.is_ascii_punctuation() || is_mark(c) {
            words.extend([c.to_string(), String::new()]);
        } else if !c.is_control() && c != '\u{fffd}' {
            words.last_mut().expect("never empty").push(c);
        }
    }
    words.retain(|w| !w.is_empty());
    words
}

/// Punctuation outside ASCII, and Chinese characters.
fn is_mark(c: char) -> bool {
    matches!(c, '¡' | '§' | '«' | '¶' | '·' | '»' | '¿' | '\u{2010}'..='\u{2027}' | '\u{2030}'..='\u{205e}'
        | '\u{3001}'..='\u{3003}' | '\u{3008}'..='\u{3011}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}' | '\u{ff01}'..='\u{ff0f}' | '\u{ff1a}'..='\u{ff20}')
}

/// The sum of products. 32 sums at once, which the compiler turns into vector instructions that do not wait for each
/// other.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 32;
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let mut sums = [0.0; LANES];
    for (a, b) in a.iter().zip(b) {
        for i in 0..LANES {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f32>() + a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum::<f32>()
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// Turns the scores of one head into shares that add up to 1.
fn softmax(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v /= (HEAD as f32).sqrt());
    let max = x.iter().copied().fold(f32::MIN, f32::max);
    x.iter_mut().for_each(|v| *v = (*v - max).exp());
    let sum: f32 = x.iter().sum();
    x.iter_mut().for_each(|v| *v /= sum);
}

/// The activation function of BERT, with the error function approximated to seven digits (Abramowitz and Stegun, 7.1.26).
fn gelu(x: f32) -> f32 {
    let z = x.abs() / std::f32::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let series = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_8) * t - 0.284_496_74) * t + 0.254_829_6) * t;
    let erf = (1.0 - series * (-z * z).exp()).copysign(x);
    0.5 * x * (1.0 + erf)
}

/// Hits that are much weaker than the best one only add noise.
const SHARE_OF_BEST: f32 = 0.6;

/// Like `closest`, but only what fits: with at least the similarity `least`, and not much weaker than the best hit. The
/// first condition is for queries that nothing fits, since these have a best hit too.
pub fn fitting(query: &str, texts: &[&str], least: f32) -> Vec<usize> {
    let found = closest(query, texts, texts.len());
    let cut = found.first().map_or(least, |(_, best)| least.max(best * SHARE_OF_BEST));
    found.into_iter().take_while(|(_, s)| *s >= cut).map(|(i, _)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of the original model, from Python.
    #[test]
    fn calculates_what_the_original_does() {
        let v = embed("Undo data is stored outside the project.");
        for (i, expected) in [(0, -0.0885), (1, 0.0588), (100, 0.0081), (200, 0.0380), (383, -0.0767)] {
            assert!((v[i] - expected).abs() < 0.01, "{i}: {} instead of {expected}", v[i]);
        }
        assert!((dot(&v, &v) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn finds_the_closest() {
        let texts = ["The cat sleeps on the sofa.", "Prices rose by two percent.", "A kitten naps on the couch."];
        let found: Vec<_> = closest("a sleeping cat", &texts, 2).iter().map(|(i, _)| *i).collect();
        assert!(found == [0, 2] || found == [2, 0], "{found:?}");
        assert!(closest("x", &[], 3).is_empty());
        let texts = ["A kitten naps on the couch.", "Dogs are animals too.", "Prices rose by two percent."];
        assert_eq!(fitting("the kitten naps on the couch", &texts, 0.0), [0], "the others are much weaker");
        assert!(fitting("compile the program", &texts, 0.3).is_empty());
        assert_eq!(embed_all(&texts)[1], embed(texts[1]));
    }

    #[test]
    fn takes_any_text() {
        for text in ["", " ", "\0", "数据库 错误", "İ", &"x".repeat(5000), &"long text ".repeat(5000)] {
            assert!(embed(text).iter().all(|v| v.is_finite()), "{text:.20}");
        }
        assert_eq!(words("Déjà vu: don't!"), ["deja", "vu", ":", "don", "'", "t", "!"]);
    }
}
