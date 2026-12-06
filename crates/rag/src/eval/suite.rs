//! The builtin labelled suite: sixteen short reference documents and thirty
//! labelled questions with graded relevant documents (0 = irrelevant,
//! 3 = exactly on point). The documents are written for this suite: they
//! state the facts the questions ask for, so a correct retrieval stack finds
//! the graded document and a broken one measurably does not.

use std::sync::LazyLock;

use crate::chunk::Document;

/// Name reported by [`BUILTIN`].
pub const BUILTIN_NAME: &str = "honkbox-rag-v1";

/// A labelled question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LabelledQuery {
    /// Stable id within the suite.
    pub id: &'static str,
    /// The question as a user would type it.
    pub query: &'static str,
    /// Relevance grades per document id.
    pub grades: &'static [(&'static str, u8)],
}

/// A suite: the documents to index and the questions graded against them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suite {
    /// Suite name, recorded in the report.
    pub name: &'static str,
    /// Documents the eval indexes.
    pub documents: Vec<Document>,
    /// Labelled questions.
    pub queries: Vec<LabelledQuery>,
}

fn document(id: &str, text: &str) -> Document {
    Document {
        id: id.to_owned(),
        source: format!("suite://{BUILTIN_NAME}/{id}"),
        text: text.to_owned(),
    }
}

/// The builtin suite (`honkbox-rag-v1`).
pub static BUILTIN: LazyLock<Suite> = LazyLock::new(|| Suite {
    name: BUILTIN_NAME,
    documents: vec![
        document(
            "rust-ownership",
            "Ownership is the most distinctive feature of Rust. When a value is assigned to \
             another variable or passed to a function, ownership of the value moves. After a \
             move the original variable can no longer be used, and the borrow checker rejects \
             any later access to it. A value is dropped automatically when its owner goes out \
             of scope, so no explicit free call is needed.",
        ),
        document(
            "rust-borrowing",
            "Borrowing lets a function use a value without taking ownership. A shared reference \
             allows many readers, while a mutable borrow is exclusive and forbids all other \
             references until it ends. Lifetimes describe how long a borrowed reference stays \
             valid and connect the lifetime of an output reference to its input.",
        ),
        document(
            "rust-traits",
            "A trait defines shared behaviour that several types can implement. Generic \
             functions use trait bounds to accept any type that implements a trait, and the \
             code is monomorphized for each concrete type. A trait object instead uses dynamic \
             dispatch, which is the right choice when several concrete types must be stored in \
             one collection.",
        ),
        document(
            "vulkan-queues",
            "Vulkan executes work by submitting command buffers to a queue. Every queue belongs \
             to a queue family, and a family may support graphics, compute or transfer \
             operations. A compute shader must go to a queue whose family supports compute, \
             while a buffer copy can use a dedicated transfer queue to avoid stalling the \
             graphics queue.",
        ),
        document(
            "vulkan-memory",
            "Vulkan device memory is allocated from heaps exposed by the physical device, and \
             every heap is split into memory types with different flags, such as device local \
             or host visible. To pick a memory type for a buffer, ask the buffer for its memory \
             requirements and choose the first type that satisfies both the required property \
             flags and the bits of the requirements mask.",
        ),
        document(
            "vulkan-sync",
            "Vulkan offers several synchronization primitives. A pipeline barrier orders work \
             inside a command buffer, for example making a compute shader finish before fragment \
             shading reads its output. A semaphore synchronizes two queue operations, such as a \
             render pass waiting for a compute dispatch. A fence lets the host wait until a \
             queue submission has completed.",
        ),
        document(
            "salvo-routing",
            "Salvo organizes a web service around a router. A route matches an incoming request \
             by method and path and dispatches it to a handler, a plain async function that \
             receives the request and the response. Middleware such as logging or \
             authentication wraps a router and runs for every route under it, so shared \
             behaviour is written once.",
        ),
        document(
            "salvo-extractor",
            "Salvo extractors deserialize parts of a request before the handler runs. The query \
             extractor parses the query string into a struct, the form extractor reads url \
             encoded form fields, and the json extractor parses a request body with serde. A \
             handler declares each extractor as a parameter, and a parse failure becomes an \
             error response before the handler body runs.",
        ),
        document(
            "bm25-ranking",
            "BM25 is a lexical ranking function for full text search. It multiplies an inverse \
             document frequency, which is high for rare terms, by a term frequency score. The \
             term frequency is saturated, so a term repeated ten times scores less than twice a \
             term repeated five times, and a length normalization penalizes long documents.",
        ),
        document(
            "vector-search",
            "Vector search turns text into an embedding, a list of numbers produced by a neural \
             network, and stores it in an index. A query is embedded with the same model and \
             compared to every stored vector by cosine similarity, the cosine of the angle \
             between the two vectors. An approximate nearest neighbour index trades a little \
             recall for speed on large collections.",
        ),
        document(
            "sqlite-fts",
            "SQLite FTS5 is a virtual table for full text search. Every row is tokenized into an \
             index by a tokenizer, and a match query ranks results with the bm25 function that \
             FTS5 provides. The porter tokenizer stems words to a common root so that running \
             and run match, and prefix queries find every token that starts with a given string.",
        ),
        document(
            "gguf-quant",
            "GGUF is the file format used by llama.cpp to store a large language model and its \
             metadata. Model weights are stored in quantized blocks, and a format such as \
             Q4_K_M keeps about four and a half bits per weight. Quantization shrinks the file \
             and the memory a model needs, at a small cost in perplexity compared to the \
             original sixteen bit weights.",
        ),
        document(
            "llm-context",
            "The context window is how many tokens a large language model can attend to at \
             once. Every token adds a key and a value to the KV cache, so the cache grows \
             linearly with the context window and is often the limit on a long conversation. \
             Because attention compares every token with every other token, its cost grows \
             quadratically with the context length.",
        ),
        document(
            "llm-sampling",
            "Sampling turns the logits of a language model into the next token. Temperature \
             rescales the logits, so a higher temperature makes the distribution flatter and \
             the output more random. Top-p sampling keeps only the smallest set of tokens whose \
             probabilities add up to a limit, and top-k sampling keeps only the k most likely \
             tokens before the final choice is drawn.",
        ),
        document(
            "kokoro-tts",
            "Kokoro is a small text to speech model that turns text into audio. The text is \
             first converted into phonemes with a grapheme to phoneme frontend, and each voice \
             is a distinct set of style vectors that colors the pronunciation. A voice must be \
             loaded before synthesis, and the phoneme sequence is then decoded into a waveform.",
        ),
        document(
            "whisper-stt",
            "Whisper is a speech to text model that transcribes audio into text. An encoder \
             turns a spectrogram of the audio into a representation and a decoder generates the \
             transcription token by token. Voice activity detection finds the segments of a \
             recording that contain speech, so silence is skipped before transcription.",
        ),
    ],
    queries: vec![
        LabelledQuery {
            id: "q01",
            query: "How does the borrow checker reject a use after move?",
            grades: &[("rust-ownership", 3)],
        },
        LabelledQuery {
            id: "q02",
            query: "What is the difference between a shared reference and a mutable borrow?",
            grades: &[("rust-borrowing", 3)],
        },
        LabelledQuery {
            id: "q03",
            query: "How do lifetimes relate to borrowing?",
            grades: &[("rust-borrowing", 3), ("rust-ownership", 1)],
        },
        LabelledQuery {
            id: "q04",
            query: "When should I use a trait object instead of generics?",
            grades: &[("rust-traits", 3)],
        },
        LabelledQuery {
            id: "q05",
            query: "What are trait bounds?",
            grades: &[("rust-traits", 3)],
        },
        LabelledQuery {
            id: "q06",
            query: "Which Vulkan queue family should run a compute shader?",
            grades: &[("vulkan-queues", 3), ("vulkan-sync", 1)],
        },
        LabelledQuery {
            id: "q07",
            query: "How do I pick a Vulkan memory type for a buffer?",
            grades: &[("vulkan-memory", 3)],
        },
        LabelledQuery {
            id: "q08",
            query: "What is the difference between a semaphore and a fence?",
            grades: &[("vulkan-sync", 3)],
        },
        LabelledQuery {
            id: "q09",
            query: "How does a pipeline barrier order compute before fragment shading?",
            grades: &[("vulkan-sync", 3), ("vulkan-queues", 1)],
        },
        LabelledQuery {
            id: "q10",
            query: "How do I register a route with middleware in Salvo?",
            grades: &[("salvo-routing", 3)],
        },
        LabelledQuery {
            id: "q11",
            query: "How do I parse a JSON body with a Salvo extractor?",
            grades: &[("salvo-extractor", 3)],
        },
        LabelledQuery {
            id: "q12",
            query: "What is a handler in Salvo routing?",
            grades: &[("salvo-routing", 3)],
        },
        LabelledQuery {
            id: "q13",
            query: "How does BM25 use term frequency saturation?",
            grades: &[("bm25-ranking", 3)],
        },
        LabelledQuery {
            id: "q14",
            query: "What does inverse document frequency measure?",
            grades: &[("bm25-ranking", 3)],
        },
        LabelledQuery {
            id: "q15",
            query: "How does cosine similarity compare embeddings?",
            grades: &[("vector-search", 3)],
        },
        LabelledQuery {
            id: "q16",
            query: "What is an approximate nearest neighbour index?",
            grades: &[("vector-search", 3), ("bm25-ranking", 1)],
        },
        LabelledQuery {
            id: "q17",
            query: "How does FTS5 tokenize a match query?",
            grades: &[("sqlite-fts", 3), ("bm25-ranking", 1)],
        },
        LabelledQuery {
            id: "q18",
            query: "What does a porter tokenizer do in full text search?",
            grades: &[("sqlite-fts", 3)],
        },
        LabelledQuery {
            id: "q19",
            query: "How does Q4_K_M quantization change perplexity?",
            grades: &[("gguf-quant", 3)],
        },
        LabelledQuery {
            id: "q20",
            query: "What does a GGUF file store?",
            grades: &[("gguf-quant", 3), ("llm-context", 1)],
        },
        LabelledQuery {
            id: "q21",
            query: "How does the KV cache grow with the context window?",
            grades: &[("llm-context", 3)],
        },
        LabelledQuery {
            id: "q22",
            query: "Why does attention cost grow quadratically?",
            grades: &[("llm-context", 3), ("llm-sampling", 1)],
        },
        LabelledQuery {
            id: "q23",
            query: "How do temperature and top-p change sampling?",
            grades: &[("llm-sampling", 3)],
        },
        LabelledQuery {
            id: "q24",
            query: "What does top-k sampling keep?",
            grades: &[("llm-sampling", 3)],
        },
        LabelledQuery {
            id: "q25",
            query: "Which Kokoro voice should I use for speech?",
            grades: &[("kokoro-tts", 3)],
        },
        LabelledQuery {
            id: "q26",
            query: "How does Kokoro turn phonemes into a waveform?",
            grades: &[("kokoro-tts", 3)],
        },
        LabelledQuery {
            id: "q27",
            query: "How does Whisper transcribe speech to text?",
            grades: &[("whisper-stt", 3)],
        },
        LabelledQuery {
            id: "q28",
            query: "What does voice activity detection do in transcription?",
            grades: &[("whisper-stt", 3), ("kokoro-tts", 1)],
        },
        LabelledQuery {
            id: "q29",
            query: "Why can the original variable no longer be used after a move?",
            grades: &[("rust-ownership", 3)],
        },
        LabelledQuery {
            id: "q30",
            query: "How do I submit command buffers to a Vulkan transfer queue?",
            grades: &[("vulkan-queues", 3)],
        },
    ],
});
