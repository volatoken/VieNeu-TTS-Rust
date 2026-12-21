//! Pure-Rust VieNeu-TTS v3 Turbo (Enhanced & Base) Inference & Voice Cloning Engine
//! (`ort` ONNX Runtime + pure-Rust `sea-g2p`).
//!
//! 100% Python-free Native Rust implementation:
//! - Pure-Rust Vietnamese text normalization & bilingual G2P (`sea_g2p_rs` v0.10.0)
//! - Full `vieneu_utils` chunking, inline emotion cues (`[cười]`/`[thở dài]`/`[hắng giọng]`),
//!   syllable frame-capping, babble guard, and gap-aware audio joining
//! - Pure-Rust `.npz`/`.npy` `<f4` head loader & GPT-2 ByteLevel BPE tokenizer
//! - Zero-copy KV-cache ONNX Runtime autoregressive generation (`vieneu_prefill`,
//!   `vieneu_decode_step`, `vieneu_acoustic_cached`) for both `enhanced` and `base` checkpoints
//! - Full & low-latency streaming MOSS-Audio-Tokenizer-Nano ONNX codec (`decode_full` / `decode_step`)
//! - Zero-shot Voice Cloning (`OnnxDenoiser` 1680-pt STFT/iSTFT + Adaptive Denoise Gate +
//!   AudioSet/HTDemucs BGM isolation + `OnnxSpeakerEncoder` 80-mel Kaldi fbank +
//!   `moss_audio_tokenizer_encode.onnx` + Best-of-4 SECS reranking + reusable `VoiceProfile`)
//! - Persistent stdio JSON-lines worker & native HuggingFace model downloader.

use base64::Engine as _;
use chrono::Utc;
use fancy_regex::Regex as FancyRegex;
use flate2::read::{DeflateDecoder, GzDecoder};
use futures_util::StreamExt;
use ort::{
    session::{Session, SessionInputValue, builder::GraphOptimizationLevel},
    value::{DynValue, Tensor},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use regex::Regex;
use rustfft::{FftPlanner, num_complex::Complex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    collections::{HashMap, VecDeque},
    f64::consts::PI,
    io::{BufRead, Write},
    path::{Path, PathBuf},
    process::Stdio,
    sync::OnceLock,
    time::{Duration, Instant},
};
use unicode_normalization::UnicodeNormalization;

use crate::{
    audiocpp_gguf::AudiocppGguf,
    candle_moss::{MossAudioCodec, MossStreamSession},
    candle_v3_turbo::{AcousticKvCache, CandleV3Turbo, SemanticKvCache},
    demucs::separate_short_mono_vocals_sync,
    nano_ort::{
        NANO_CLONE_FILES, NANO_CORE_FILES, NANO_MODEL_REPO, NANO_SAMPLE_RATE, OnnxV3NanoEngine,
        VOICES_NANO_FALLBACK_URL,
    },
    ort_runtime::{
        KaldiWindow, WinJobObject, build_ort_session_device, cpu_threads,
        detect_music_prob_16k_sync, get_ort_env, has_cuda_onnx_provider, kaldi_fbank,
        resolve_ffmpeg, resolve_onnxruntime_lib,
    },
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const VOICE_MODEL: &str = "pnnbao-ump/VieNeu-TTS-v3-Turbo";
pub const VOICE_REVISION: &str = "61b85e3d937fbbacb387714180e8182823512523";
pub const VOICE_MODEL_ENHANCED: &str = "blaze-voice-ai/vienue-v3-turbo-enhanced";
pub const VOICE_ENHANCED_REVISION: &str = "bb7d6f8e33b464bda42330b57673d82d31d23ede";
pub const VOICE_SAMPLE_RATE: u32 = 48_000;
pub const CODEC_REPO: &str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX";
pub const CODEC_CANDLE_REPO: &str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano";
pub const CODEC_REVISION: &str = "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae";
/// Frames per streaming-codec call when the ONNX backend decodes a whole utterance
/// (same window as Python vieneu 3.8.7, `_DECODE_WINDOW`).
const ONNX_DECODE_WINDOW_FRAMES: usize = 25;

pub const GGUF_Q8_REL_PATH: &str = "gguf/vieneu-v3-turbo-q8_0.gguf";
pub const CODEC_SAMPLES_PER_FRAME: usize = 3840;
pub const ENCODER_PAD_CODE: i64 = 455;
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 20;
const MAX_REF_SECONDS: f64 = 8.0;
const STREAM_LEADIN_FRAMES: usize = 4;
const MAX_STDIN_LINE: usize = 256_000;
const DEFAULT_REP_WINDOW: usize = 64;
const BABBLE_MAX_SYLLABLES: usize = 3;
const BABBLE_MAX_RETRIES: usize = 2;
const BURST_THRESH_DB: f32 = -18.0;
const BURST_MIN_GAP_MS: usize = 60;
const BURST_MIN_MS: usize = 30;
const EDGE_THRESH_DB: f32 = -45.0;
const MAX_FRAMES_PER_PHONE: f64 = 2.0;
const FRAME_CAP_SLACK: usize = 24;
const SINGLE_WORD_MAX_FRAMES: usize = 13;
const SYLLABLE_CAP_PER_EXTRA: usize = 5;
const SYLLABLE_CAP_MAX_SYL: usize = 4;
const SINGLE_WORD_MAX_PHONES: usize = 24;
const CHUNK_TAIL_SLACK: usize = 15;

// ============================================================================
// 1. Standalone Asset & Model Variant Resolution
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendPreference {
    /// Default: prefer Pure-Rust `Candle` (`.safetensors` / `.gguf`) if available,
    /// fall back to dynamic `ORT` (`onnx_update/` / `onnx_int8/`); `v3-Nano` always uses `ORT`.
    #[default]
    Auto,
    /// Force Pure-Rust `Candle` (`.safetensors` or packed `audiocpp` `.gguf`, zero ORT needed).
    Candle,
    /// Force dynamic ONNX Runtime (`onnx_update/`, `onnx_int8/`, or `v3-Nano`).
    Onnx,
}

impl BackendPreference {
    pub fn from_label(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Ok(Self::Auto),
            "candle" | "rust" | "pure-rust" | "safetensors" | "gguf" => Ok(Self::Candle),
            "onnx" | "ort" => Ok(Self::Onnx),
            other => Err(format!(
                "Backend không hợp lệ `{other}` (chọn: `auto` [mặc định ưu tiên Candle thuần Rust], `candle`, hoặc `onnx`)."
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Candle => "candle",
            Self::Onnx => "onnx",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelVariant {
    /// `pnnbao-ump/VieNeu-TTS-v3-Turbo` (open default — Candle safetensors or ONNX)
    Base,
    /// `blaze-voice-ai/vienue-v3-turbo-enhanced` (gated repo — requires HF Accept + HF_TOKEN)
    Enhanced,
    /// Single-file quantized `audiocpp` GGUF (`vieneu-v3-turbo-q8_0.gguf`, 179 MB, Pure-Rust Candle)
    TurboQ8Gguf,
    /// `pnnbao-ump/VieNeu-TTS-v3-Nano` (48M-param 24 kHz flow-matching CPU model via ORT)
    Nano,
    /// Custom local directory (safetensors / GGUF / onnx_update / onnx_int8 / Nano) or `.gguf` file
    Custom(PathBuf),
}

impl Default for ModelVariant {
    fn default() -> Self {
        Self::Base
    }
}

fn is_valid_custom_checkpoint_path(p: &Path) -> bool {
    if p.is_file() {
        return p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    }
    if !p.is_dir() {
        return false;
    }
    p.join("update").join("model.safetensors").is_file()
        || p.join("model.safetensors").is_file()
        || p.join("onnx_update").is_dir()
        || p.join("onnx_int8").is_dir()
        || p.join("vector_estimator.onnx").is_file()
        || find_gguf_in_dir(p).is_some()
}

fn find_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
    for candidate in [dir.to_path_buf(), dir.join("gguf")] {
        if let Ok(entries) = std::fs::read_dir(&candidate) {
            let mut ggufs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                })
                .collect();
            ggufs.sort();
            // Prefer q8_0 when multiple ggufs exist
            if let Some(q8) = ggufs.iter().find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.to_ascii_lowercase().contains("q8"))
            }) {
                return Some(q8.clone());
            }
            if let Some(first) = ggufs.into_iter().next() {
                return Some(first);
            }
        }
    }
    None
}

impl ModelVariant {
    pub fn from_label(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "base" | "b" | "original" | "default" | "v3-turbo" | "turbo" => Ok(Self::Base),
            "enhanced" | "e" | "v3-enhanced" => Ok(Self::Enhanced),
            "q8" | "gguf" | "q8_0" | "turbo-q8" | "v3-turbo-q8" => Ok(Self::TurboQ8Gguf),
            "nano" | "v3-nano" | "v3nano" => Ok(Self::Nano),
            _ => {
                let p = PathBuf::from(trimmed);
                if is_valid_custom_checkpoint_path(&p) {
                    Ok(Self::Custom(p))
                } else {
                    Err(format!(
                        "Model không hợp lệ `{raw}` (hỗ trợ: `base` [mặc định], `q8` [GGUF 179 MB], `nano` [24 kHz siêu nhẹ], `enhanced` [cần Accept + HF_TOKEN], hoặc đường dẫn chứa `.safetensors` / `.gguf` / `onnx_update/`)."
                    ))
                }
            }
        }
    }

    pub fn model_repo_id(&self) -> String {
        match self {
            Self::Base | Self::TurboQ8Gguf => VOICE_MODEL.to_string(),
            Self::Enhanced => VOICE_MODEL_ENHANCED.to_string(),
            Self::Nano => NANO_MODEL_REPO.to_string(),
            Self::Custom(p) => p.to_string_lossy().to_string(),
        }
    }

    pub fn is_nano_path(&self, home: &Path) -> bool {
        match self {
            Self::Nano => true,
            Self::Custom(p) => p.join("vector_estimator.onnx").is_file(),
            _ => {
                let _ = home;
                false
            }
        }
    }

    pub fn resolve_checkpoint_dir(&self, home: &Path) -> PathBuf {
        match self {
            Self::Base => default_base_checkpoint_dir(home),
            Self::Enhanced => default_enhanced_checkpoint_dir(home),
            Self::TurboQ8Gguf => default_q8_gguf_path(home),
            Self::Nano => default_nano_checkpoint_dir(home),
            Self::Custom(p) => p.clone(),
        }
    }
}

/// Converts a Vietnamese voice name (with diacritics & `đ`/`Đ`) into a lowercase ASCII slug
/// joined by `_` (e.g. `"Hải Đăng"` -> `"hai_dang"`, `"Thiền Tâm Đức"` -> `"thien_tam_duc"`).
pub fn vietnamese_to_slug(input: &str) -> String {
    let mut out = String::new();
    let mut last_sep = true;
    for ch in input.trim().chars() {
        let mapped = match ch {
            'đ' | 'Đ' => 'd',
            other => other,
        };
        if mapped.is_ascii_alphanumeric() {
            out.push(mapped.to_ascii_lowercase());
            last_sep = false;
        } else if mapped.is_alphabetic() {
            for decomp in mapped.nfd() {
                if decomp.is_ascii_alphanumeric() {
                    out.push(decomp.to_ascii_lowercase());
                    last_sep = false;
                }
            }
        } else if !last_sep {
            out.push('_');
            last_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

/// Rich metadata for a built-in preset voice entry from `voices_v3_turbo.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetVoiceInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub gender: String,
    pub region: String,
    pub style: String,
    pub featured: Option<u32>,
    pub aliases: Vec<String>,
    pub code_frames: usize,
    pub is_default: bool,
}

fn register_voice_aliases(aliases: &mut HashMap<String, String>, key: &str, canonical: &str) {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return;
    }
    let lower = trimmed.to_lowercase();
    let slug = vietnamese_to_slug(trimmed);
    let dash = slug.replace('_', "-");
    let spaced = slug.replace('_', " ");
    for variant in [trimmed.to_string(), lower, slug, dash, spaced] {
        if !variant.is_empty() {
            aliases
                .entry(variant)
                .or_insert_with(|| canonical.to_string());
        }
    }
}

/// Loads sorted metadata for all preset voices directly from `voices_v3_turbo.json`
/// without initializing ONNX sessions (takes < 2 ms).
pub fn load_preset_voice_infos_from_file(path: &Path) -> Result<Vec<PresetVoiceInfo>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Không đọc được {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
        .map_err(|e| format!("Tệp voices JSON lỗi: {e}"))?;
    let default_name = val.get("default_voice").and_then(Value::as_str);
    let Some(obj) = val.get("presets").and_then(Value::as_object) else {
        return Err("Thiếu trường `presets` trong voices_v3_turbo.json.".to_string());
    };
    let mut infos = Vec::with_capacity(obj.len());
    for (name, v) in obj {
        if v.get("speaker_emb").and_then(Value::as_array).is_none() {
            continue;
        }
        let description = v
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let gender = v
            .get("gender")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let region = v
            .get("region")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let style = v
            .get("style")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let featured = v
            .get("featured")
            .and_then(Value::as_u64)
            .and_then(|n| if n > 0 { Some(n as u32) } else { None });
        let aliases: Vec<String> = v
            .get("aliases")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .filter(|s| !s.is_empty() && *s != name.as_str())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let code_frames = v
            .get("codes")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .or_else(|| v.get("style").and_then(Value::as_array).map(|a| a.len()))
            .unwrap_or(0);
        infos.push(PresetVoiceInfo {
            id: vietnamese_to_slug(name),
            name: name.clone(),
            description,
            gender,
            region,
            style,
            featured,
            aliases,
            code_frames,
            is_default: default_name == Some(name.as_str()),
        });
    }
    infos.sort_by(|a, b| {
        let ra = a.featured.unwrap_or(u32::MAX);
        let rb = b.featured.unwrap_or(u32::MAX);
        ra.cmp(&rb).then_with(|| a.name.cmp(&b.name))
    });
    Ok(infos)
}

pub fn load_preset_voice_catalog(home: &Path) -> Result<Vec<PresetVoiceInfo>, String> {
    let path = resolve_preset_voices_json(home)
        .ok_or_else(|| "Không tìm thấy tệp voices_v3_turbo.json.".to_string())?;
    let mut infos = load_preset_voice_infos_from_file(&path)?;
    let models_voices = home.join("models").join("voices_v3_turbo.json");
    if models_voices.is_file() && models_voices != path {
        if let Ok(extra_infos) = load_preset_voice_infos_from_file(&models_voices) {
            let mut seen_ids: std::collections::HashSet<String> =
                infos.iter().map(|v| v.id.clone()).collect();
            let mut added = false;
            for item in extra_infos {
                if seen_ids.insert(item.id.clone()) {
                    infos.push(item);
                    added = true;
                }
            }
            if added {
                infos.sort_by(|a, b| {
                    let ra = a.featured.unwrap_or(u32::MAX);
                    let rb = b.featured.unwrap_or(u32::MAX);
                    ra.cmp(&rb).then_with(|| a.name.cmp(&b.name))
                });
            }
        }
    }
    Ok(infos)
}

pub fn load_preset_voice_catalog_for_variant(
    home: &Path,
    variant: &ModelVariant,
) -> Result<Vec<PresetVoiceInfo>, String> {
    if variant.is_nano_path(home) {
        let path = resolve_nano_voices_json(home).ok_or_else(|| {
            "Không tìm thấy tệp voices_v3_nano.json (hãy chạy `vieneu download --model nano`)."
                .to_string()
        })?;
        return load_preset_voice_infos_from_file(&path);
    }
    load_preset_voice_catalog(home)
}

pub fn variant_sample_rate(home: &Path, variant: &ModelVariant) -> u32 {
    if variant.is_nano_path(home) {
        NANO_SAMPLE_RATE
    } else {
        VOICE_SAMPLE_RATE
    }
}

fn candidate_sea_g2p_dicts(home: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(env_path) = std::env::var("VIENEU_SEA_G2P_DICT") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }
    out.push(home.join("models").join("sea_g2p.bin"));
    out.push(home.join("sea_g2p.bin"));
    out
}

fn candidate_preset_voices_files(home: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(env_path) = std::env::var("VIENEU_VOICES_JSON") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }
    out.push(home.join("assets").join("voices_v3_turbo.json"));
    out.push(home.join("models").join("voices_v3_turbo.json"));
    out.push(home.join("voices_v3_turbo.json"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("assets").join("voices_v3_turbo.json"));
            out.push(dir.join("models").join("voices_v3_turbo.json"));
        }
    }
    out
}

fn candidate_nano_voices_files(home: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(env_path) = std::env::var("VIENEU_NANO_VOICES_JSON") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            out.push(PathBuf::from(trimmed));
        }
    }
    out.push(default_nano_checkpoint_dir(home).join("voices_v3_nano.json"));
    out.push(home.join("models").join("voices_v3_nano.json"));
    out.push(home.join("assets").join("voices_v3_nano.json"));
    out.push(home.join("voices_v3_nano.json"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("assets").join("voices_v3_nano.json"));
            out.push(dir.join("models").join("voices_v3_nano.json"));
        }
    }
    out
}

pub fn resolve_sea_g2p_dict(home: &Path) -> Option<PathBuf> {
    candidate_sea_g2p_dicts(home)
        .into_iter()
        .find(|p| p.is_file())
}

pub fn resolve_preset_voices_json(home: &Path) -> Option<PathBuf> {
    candidate_preset_voices_files(home)
        .into_iter()
        .find(|p| p.is_file())
}

pub fn resolve_nano_voices_json(home: &Path) -> Option<PathBuf> {
    candidate_nano_voices_files(home)
        .into_iter()
        .find(|p| p.is_file())
}

pub fn has_standalone_voice_assets(home: &Path) -> bool {
    resolve_sea_g2p_dict(home).is_some() && resolve_preset_voices_json(home).is_some()
}

pub fn default_enhanced_checkpoint_dir(home: &Path) -> PathBuf {
    home.join("models").join("vienue-v3-turbo-enhanced")
}

pub fn default_base_checkpoint_dir(home: &Path) -> PathBuf {
    home.join("models").join("vieneu-tts-v3-turbo")
}

pub fn default_q8_gguf_path(home: &Path) -> PathBuf {
    default_base_checkpoint_dir(home)
        .join("gguf")
        .join("vieneu-v3-turbo-q8_0.gguf")
}

pub fn default_nano_checkpoint_dir(home: &Path) -> PathBuf {
    home.join("models").join("vieneu-tts-v3-nano")
}

/// True when the MOSS codec can run under ONNX: either the windowed `decode_step`
/// export (+ its meta) or the one-shot `decode_full` export is on disk.
pub fn onnx_codec_files_ready(codec_dir: &Path) -> bool {
    codec_dir.join("moss_audio_tokenizer_decode_full.onnx").is_file()
        || (codec_dir.join("moss_audio_tokenizer_decode_step.onnx").is_file()
            && codec_dir.join("codec_browser_onnx_meta.json").is_file())
}

pub fn default_codec_dir(home: &Path) -> PathBuf {
    if let Ok(env_dir) = std::env::var("VIENEU_CODEC_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    home.join("models").join("moss-audio-tokenizer-nano")
}

fn has_candle_moss_in_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && (dir.join("model-00001-of-00001.safetensors").is_file()
            || dir.join("model.safetensors").is_file())
}

fn resolve_candle_moss_dir(checkpoint_dir: &Path, codec_dir: &Path) -> Option<PathBuf> {
    if has_candle_moss_in_dir(codec_dir) {
        return Some(codec_dir.to_path_buf());
    }
    let bundled = checkpoint_dir.join("moss_audio_tokenizer_nano");
    if has_candle_moss_in_dir(&bundled) {
        return Some(bundled);
    }
    None
}

fn resolve_onnx_turbo_subdir(checkpoint_dir: &Path) -> Option<PathBuf> {
    for sub in ["onnx_update", "onnx_int8", "onnx"] {
        let d = checkpoint_dir.join(sub);
        if d.join("vieneu_prefill.onnx").is_file() && d.join("vieneu_v3_heads.npz").is_file() {
            return Some(d);
        }
    }
    if checkpoint_dir.join("vieneu_prefill.onnx").is_file()
        && checkpoint_dir.join("vieneu_v3_heads.npz").is_file()
    {
        return Some(checkpoint_dir.to_path_buf());
    }
    None
}

/// Returns true if all required local model assets exist for running `(variant, backend)`
/// without needing `--auto-download`.
pub fn is_variant_ready(home: &Path, variant: &ModelVariant, backend: BackendPreference) -> bool {
    if resolve_sea_g2p_dict(home).is_none() {
        return false;
    }
    let ckpt = variant.resolve_checkpoint_dir(home);
    if variant.is_nano_path(home) {
        return ckpt.join("vector_estimator.onnx").is_file()
            && ckpt.join("codec_decoder.onnx").is_file()
            && ckpt.join("text_encoder.onnx").is_file()
            && ckpt.join("duration_predictor.onnx").is_file()
            && ckpt.join("constants.npz").is_file()
            && resolve_nano_voices_json(home).is_some()
            && resolve_onnxruntime_lib(home).is_some();
    }
    if resolve_preset_voices_json(home).is_none() {
        return false;
    }
    if matches!(variant, ModelVariant::TurboQ8Gguf)
        || (ckpt.is_file()
            && ckpt
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
    {
        return ckpt.is_file();
    }
    let codec_dir = default_codec_dir(home);
    let candle_ready = (ckpt.join("update").join("model.safetensors").is_file()
        || ckpt.join("model.safetensors").is_file())
        && resolve_candle_moss_dir(&ckpt, &codec_dir).is_some();
    let gguf_ready = find_gguf_in_dir(&ckpt).is_some();
    let onnx_ready = resolve_onnx_turbo_subdir(&ckpt).is_some()
        && onnx_codec_files_ready(&codec_dir)
        && resolve_onnxruntime_lib(home).is_some();
    match backend {
        BackendPreference::Candle => candle_ready || gguf_ready,
        BackendPreference::Onnx => onnx_ready,
        BackendPreference::Auto => candle_ready || gguf_ready || onnx_ready,
    }
}

// ============================================================================
// 2. Pure-Rust Vietnamese G2P (`sea_g2p_rs`) & `vieneu_utils` Text Chunking
// ============================================================================

pub struct SeaG2pPipeline {
    normalizer: sea_g2p_rs::lang::vi::Normalizer,
    engine: sea_g2p_rs::g2p::G2PEngine,
}

impl SeaG2pPipeline {
    pub fn open(dict_path: &Path) -> Result<Self, String> {
        let path_str = dict_path
            .to_str()
            .ok_or_else(|| "Đường dẫn sea_g2p.bin không hợp lệ UTF-8.".to_string())?;
        let engine = sea_g2p_rs::g2p::G2PEngine::new(path_str)
            .map_err(|e| format!("Không nạp được từ điển sea_g2p.bin: {e}"))?;
        let normalizer = sea_g2p_rs::lang::vi::Normalizer::new("vi", Some(path_str));
        Ok(Self { normalizer, engine })
    }

    pub fn normalize(&self, text: &str, punc_norm: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        self.normalizer.normalize(text, punc_norm)
    }

    /// Exact port of `sea_g2p.SEAPipeline.run(text, punc_norm)` for `lang="vi"`.
    pub fn run(&self, text: &str, punc_norm: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        let normalized = self.normalizer.normalize(text, punc_norm);
        self.engine.phonemize(&normalized)
    }
}

pub fn apply_punc_norm(text: &str) -> String {
    sea_g2p_rs::punc::apply_punc_norm(text)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapKind {
    Para,
    Sentence,
    Minor,
}

impl GapKind {
    pub fn silence_seconds(self) -> f64 {
        match self {
            GapKind::Para => 0.70,
            GapKind::Sentence => 0.50,
            GapKind::Minor => 0.30,
        }
    }
}

fn is_opener(ch: char) -> bool {
    matches!(
        ch,
        '(' | '[' | '{' | '“' | '‘' | '«' | '‹' | '「' | '『'
    )
}

fn is_closer(ch: char) -> bool {
    matches!(
        ch,
        ')' | ']' | '}' | '”' | '’' | '»' | '›' | '」' | '』'
    )
}

fn is_sent_end(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '…')
}

fn is_trailing_close(ch: char) -> bool {
    is_closer(ch) || matches!(ch, '"' | '\'' | '’' | '”')
}

fn scan_sentences(text: &str, quote_aware: bool) -> (Vec<String>, bool) {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut sentences = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_quote = false;

    while i < n {
        let ch = chars[i];
        if quote_aware && ch == '"' {
            in_quote = !in_quote;
        } else if quote_aware && is_opener(ch) {
            depth += 1;
        } else if quote_aware && is_closer(ch) {
            depth = depth.saturating_sub(1);
        } else if is_sent_end(ch) && depth == 0 && !in_quote {
            let mut j = i + 1;
            while j < n && is_sent_end(chars[j]) {
                j += 1;
            }
            while j < n && is_trailing_close(chars[j]) {
                j += 1;
            }
            if j >= n || chars[j].is_whitespace() {
                let s: String = chars[start..j].iter().collect();
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    sentences.push(trimmed.to_string());
                }
                start = j;
                i = j;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }

    if start < n {
        let s: String = chars[start..n].iter().collect();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            sentences.push(trimmed.to_string());
        }
    }

    (sentences, depth == 0 && !in_quote)
}

pub fn split_into_sentences(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let (sentences, balanced) = scan_sentences(text, true);
    if !balanced {
        scan_sentences(text, false).0
    } else {
        sentences
    }
}

fn tokenize_keep_en(s: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?is)<en>.*?</en>|\S+").unwrap());
    re.find_iter(s).map(|m| m.as_str().to_string()).collect()
}

fn conn_key(token: &str) -> String {
    token
        .trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '“' | '”' | '‘' | '’' | '(' | ')' | '[' | ']' | '«' | '»' | '…'
            )
        })
        .to_lowercase()
}

fn is_conn_word(key: &str) -> bool {
    matches!(
        key,
        "và" | "nhưng" | "hoặc" | "song" | "rồi" | "nên" | "vì" | "nếu" | "khi" | "để" | "do" | "bởi"
    )
}

fn is_conn_pair(a: &str, b: &str) -> bool {
    matches!(
        (a, b),
        ("sau", "khi")
            | ("trước", "khi")
            | ("trong", "khi")
            | ("mỗi", "khi")
            | ("đến", "khi")
            | ("tới", "khi")
            | ("cho", "nên")
            | ("cho", "đến")
            | ("bởi", "vì")
            | ("nếu", "như")
            | ("tuy", "nhiên")
            | ("thế", "nhưng")
            | ("vì", "vậy")
            | ("vì", "thế")
            | ("do", "đó")
            | ("sau", "đó")
    )
}

fn is_number_word(token: &str) -> bool {
    let key = conn_key(token);
    if !key.is_empty() && key.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    matches!(
        key.as_str(),
        "không"
            | "một"
            | "mốt"
            | "hai"
            | "ba"
            | "bốn"
            | "tư"
            | "năm"
            | "lăm"
            | "sáu"
            | "bảy"
            | "tám"
            | "chín"
            | "mười"
            | "mươi"
            | "trăm"
            | "nghìn"
            | "ngàn"
            | "triệu"
            | "tỷ"
            | "tỉ"
            | "linh"
            | "lẻ"
            | "phẩy"
            | "chấm"
    )
}

fn tail_slack(max_chars: usize) -> usize {
    CHUNK_TAIL_SLACK.min(max_chars / 8)
}

fn fits(cur_len: usize, add_len: usize, max_chars: usize) -> bool {
    let total = if cur_len > 0 {
        cur_len + 1 + add_len
    } else {
        add_len
    };
    let slack = tail_slack(max_chars);
    total <= max_chars || (add_len <= slack && total <= max_chars + slack)
}

fn span_len(words: &[String], start: usize, end: usize) -> usize {
    if end <= start {
        return 0;
    }
    let char_sum: usize = words[start..end].iter().map(|w| w.chars().count()).sum();
    char_sum + (end - start - 1)
}

fn balanced_cut(
    words: &[String],
    start: usize,
    target: f64,
    max_chars: usize,
    min_left: usize,
) -> usize {
    let mut best_nat: Option<(f64, usize)> = None;
    let mut best_plain: Option<(f64, usize)> = None;
    let mut end_cap = start + 1;

    for j in (start + 1)..words.len() {
        let left = span_len(words, start, j);
        if left > max_chars {
            break;
        }
        end_cap = j;
        let key = conn_key(&words[j]);
        let prev = conn_key(&words[j - 1]);
        let nxt = if j + 1 < words.len() {
            conn_key(&words[j + 1])
        } else {
            String::new()
        };
        let d = (left as f64 - target).abs();
        let inside_pair = is_conn_pair(&prev, &key);
        let natural = (is_conn_word(&key) || is_conn_pair(&key, &nxt)) && !is_conn_word(&prev);
        if natural
            && !inside_pair
            && left >= min_left
            && best_nat.map(|b| d < b.0).unwrap_or(true)
        {
            best_nat = Some((d, j));
        }
        let plain_ok =
            !inside_pair && !(is_number_word(&words[j - 1]) && is_number_word(&words[j]));
        if plain_ok && best_plain.map(|b| d < b.0).unwrap_or(true) {
            best_plain = Some((d, j));
        }
    }

    if let Some((_, j)) = best_nat {
        return j;
    }
    if let Some((_, j)) = best_plain {
        return j;
    }
    let mut end = end_cap;
    while end > start + 1
        && end < words.len()
        && is_conn_pair(&conn_key(&words[end - 1]), &conn_key(&words[end]))
    {
        end -= 1;
    }
    end
}

fn split_long_part(part: &str, max_chars: usize) -> Vec<String> {
    let words = tokenize_keep_en(part);
    let min_left = max_chars / 3;
    let mut pieces = Vec::new();
    let mut start = 0usize;

    while start < words.len() {
        let rest = span_len(&words, start, words.len());
        if rest <= max_chars {
            pieces.push(words[start..].join(" "));
            break;
        }
        let mut full = start + 1;
        while full < words.len() && span_len(&words, start, full + 1) <= max_chars {
            full += 1;
        }
        if fits(
            span_len(&words, start, full),
            span_len(&words, full, words.len()),
            max_chars,
        ) {
            pieces.push(words[start..].join(" "));
            break;
        }
        let n_pieces = rest.div_ceil(max_chars);
        let end = balanced_cut(&words, start, (rest as f64) / (n_pieces as f64), max_chars, min_left);
        pieces.push(words[start..end].join(" "));
        start = end;
    }
    pieces
}

fn split_minor_punct(sentence: &str) -> Vec<String> {
    // Equivalent to Python `re.compile(r'(?<=[\,\;\:\-\–\—])\s+').split(sentence)`
    let chars: Vec<char> = sentence.chars().collect();
    let n = chars.len();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < n {
        if matches!(chars[i], ',' | ';' | ':' | '-' | '–' | '—') && i + 1 < n && chars[i + 1].is_whitespace() {
            let piece: String = chars[start..=i].iter().collect();
            parts.push(piece);
            i += 1;
            while i < n && chars[i].is_whitespace() {
                i += 1;
            }
            start = i;
            continue;
        }
        i += 1;
    }
    if start < n {
        parts.push(chars[start..n].iter().collect());
    }
    parts
}

pub fn pack_sentences_into_chunks(sentences: &[String], max_chars: usize) -> Vec<String> {
    let mut final_chunks = Vec::new();
    let mut buffer = String::new();

    for sentence in sentences {
        let sentence = sentence.trim();
        if sentence.is_empty() {
            continue;
        }
        let sent_len = sentence.chars().count();
        if sent_len > max_chars {
            if !buffer.is_empty() {
                final_chunks.push(std::mem::take(&mut buffer));
            }
            for raw_part in split_minor_punct(sentence) {
                let part = raw_part.trim();
                if part.is_empty() {
                    continue;
                }
                let buf_len = buffer.chars().count();
                let part_len = part.chars().count();
                if fits(buf_len, part_len, max_chars) {
                    if !buffer.is_empty() {
                        buffer.push(' ');
                    }
                    buffer.push_str(part);
                } else {
                    if !buffer.is_empty() {
                        final_chunks.push(std::mem::take(&mut buffer));
                    }
                    buffer = part.to_string();
                    if buffer.chars().count() > max_chars {
                        let pieces = split_long_part(&buffer, max_chars);
                        if pieces.is_empty() {
                            buffer.clear();
                        } else {
                            for p in &pieces[..pieces.len() - 1] {
                                final_chunks.push(p.clone());
                            }
                            buffer = pieces.last().cloned().unwrap_or_default();
                        }
                    }
                }
            }
        } else {
            let buf_len = buffer.chars().count();
            if !buffer.is_empty() && !fits(buf_len, sent_len, max_chars) {
                final_chunks.push(std::mem::take(&mut buffer));
                buffer = sentence.to_string();
            } else {
                if !buffer.is_empty() {
                    buffer.push(' ');
                }
                buffer.push_str(sentence);
            }
        }
    }
    if !buffer.is_empty() {
        final_chunks.push(buffer);
    }
    final_chunks
        .into_iter()
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect()
}

fn emotion_tag_token(tag: &str) -> Option<String> {
    let t = tag.trim();
    if t.starts_with("<|") {
        return Some(t.to_string());
    }
    if !(t.starts_with('[') && t.ends_with(']') && t.len() >= 2) {
        return None;
    }
    let inner = t[1..t.len() - 1].trim().to_lowercase();
    let k = match inner.as_str() {
        "chuckle" | "cười" | "cuoi" => 1,
        "sigh" | "thở dài" | "tho dai" => 2,
        "clear throat" | "hắng giọng" | "hang giong" => 3,
        _ => return None,
    };
    Some(format!("<|emotion_{k}|>"))
}

fn split_emotion_spans(text: &str) -> Vec<(bool, &str)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\[[^\]]+\]|<\|emotion_\d+\|>").unwrap());
    let mut parts = Vec::new();
    let mut last = 0usize;
    for m in re.find_iter(text) {
        parts.push((false, &text[last..m.start()]));
        parts.push((true, m.as_str()));
        last = m.end();
    }
    parts.push((false, &text[last..]));
    parts
}

fn normalize_sentence_keep_cues(g2p: &SeaG2pPipeline, sentence: &str) -> String {
    if !sentence.contains('[') && !sentence.contains("<|emotion_") {
        return g2p.normalize(sentence, false);
    }
    let mut parts = Vec::new();
    for (is_tag, part) in split_emotion_spans(sentence) {
        if is_tag {
            if let Some(tok) = emotion_tag_token(part) {
                parts.push(tok);
            } else {
                parts.push(part.to_string());
            }
        } else if !part.trim().is_empty() {
            let n = g2p.normalize(part, false);
            if !n.is_empty() {
                parts.push(n);
            }
        }
    }
    parts.join(" ")
}

fn strip_emotion_tokens(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"<\|emotion_\d+\|>").unwrap());
    re.replace_all(s, "").into_owned()
}

fn effective_chunk_len(chunk: &str) -> usize {
    strip_emotion_tokens(chunk).trim().chars().count()
}

fn classify_gap(chunk: &str) -> GapKind {
    let c = chunk.trim_end();
    match c.chars().last() {
        Some('.' | '!' | '?') => GapKind::Sentence,
        _ => GapKind::Minor,
    }
}

fn merge_short_chunks(
    mut chunks: Vec<String>,
    mut gaps: Vec<GapKind>,
    min_chars: usize,
) -> (Vec<String>, Vec<GapKind>) {
    while chunks.len() > 1 {
        let mut shortest: Option<(usize, usize)> = None;
        for (idx, c) in chunks.iter().enumerate() {
            let elen = effective_chunk_len(c);
            if elen < min_chars && shortest.map(|(_, best)| elen < best).unwrap_or(true) {
                shortest = Some((idx, elen));
            }
        }
        let Some((i, _)) = shortest else {
            break;
        };
        let mut best_side: Option<((bool, isize), char)> = None;
        if i + 1 < chunks.len() {
            let prio = (gaps[i] != GapKind::Para, -(chunks[i + 1].chars().count() as isize));
            best_side = Some((prio, 'R'));
        }
        if i > 0 {
            let prio = (
                gaps[i - 1] != GapKind::Para,
                -(chunks[i - 1].chars().count() as isize),
            );
            // Tie breaks in favor of 'R' (already stored first)
            if best_side.map(|(p, _)| prio > p).unwrap_or(true) {
                best_side = Some((prio, 'L'));
            }
        }
        if best_side.map(|(_, s)| s) == Some('R') {
            let next = chunks.remove(i + 1);
            chunks[i].push(' ');
            chunks[i].push_str(&next);
            gaps.remove(i);
        } else {
            let cur = chunks.remove(i);
            chunks[i - 1].push(' ');
            chunks[i - 1].push_str(&cur);
            gaps.remove(i - 1);
        }
    }
    (chunks, gaps)
}

pub fn normalize_to_chunks_v3_with_gaps(
    g2p: &SeaG2pPipeline,
    text: &str,
    max_chars: usize,
    min_chunk_chars: usize,
) -> (Vec<String>, Vec<GapKind>) {
    if text.is_empty() {
        return (Vec::new(), Vec::new());
    }
    static NL_RE: OnceLock<Regex> = OnceLock::new();
    let nl_re = NL_RE.get_or_init(|| Regex::new(r"[\r\n]+").unwrap());

    let keep_cues = text.contains('[') || text.contains("<|emotion_");
    let mut chunks = Vec::new();
    let mut gaps = Vec::new();

    for para in nl_re.split(text) {
        if para.trim().is_empty() {
            continue;
        }
        let raw_sents = split_into_sentences(para);
        if raw_sents.is_empty() {
            continue;
        }
        let norm_sents: Vec<String> = if keep_cues {
            raw_sents
                .iter()
                .map(|s| normalize_sentence_keep_cues(g2p, s))
                .collect()
        } else {
            raw_sents.iter().map(|s| g2p.normalize(s, false)).collect()
        };
        let para_chunks = pack_sentences_into_chunks(&norm_sents, max_chars);
        if para_chunks.is_empty() {
            continue;
        }
        if !chunks.is_empty() {
            gaps.push(GapKind::Para);
        }
        for (j, ch) in para_chunks.into_iter().enumerate() {
            if j > 0 {
                gaps.push(GapKind::Sentence);
            }
            chunks.push(ch);
        }
    }

    let chunks: Vec<String> = chunks.into_iter().map(|c| apply_punc_norm(&c)).collect();
    let gaps: Vec<GapKind> = gaps
        .into_iter()
        .enumerate()
        .map(|(i, g)| if g == GapKind::Para { GapKind::Para } else { classify_gap(&chunks[i]) })
        .collect();
    merge_short_chunks(chunks, gaps, min_chunk_chars)
}

fn is_attaching_punct(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | '!' | '?' | ';' | ':' | '…' | ')' | ']' | '}' | '"' | '\'' | '’' | '”'
    )
}

pub fn phonemize_text_with_emotions(g2p: &SeaG2pPipeline, text: &str) -> String {
    if !text.contains('[') && !text.contains("<|emotion_") {
        return g2p.run(text, true);
    }
    let mut out = String::new();
    for (is_tag, part) in split_emotion_spans(text) {
        if is_tag {
            if let Some(tok) = emotion_tag_token(part) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&tok);
                continue;
            }
        }
        if part.trim().is_empty() {
            continue;
        }
        let ph = g2p.run(part, false);
        if ph.is_empty() {
            continue;
        }
        if out.is_empty() {
            out = ph;
        } else if ph.chars().next().map(is_attaching_punct).unwrap_or(false) {
            out.push_str(&ph);
        } else {
            out.push(' ');
            out.push_str(&ph);
        }
    }
    apply_punc_norm(&out)
}

fn strip_frame_markup(phonemes: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"<\|emotion_\d+\|>|</?en>").unwrap());
    re.replace_all(phonemes, "").into_owned()
}

fn is_ipa_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'y'
            | 'æ'
            | 'ɐ'
            | 'ɑ'
            | 'ɒ'
            | 'ɔ'
            | 'ə'
            | 'ɘ'
            | 'ɛ'
            | 'ɜ'
            | 'ɤ'
            | 'ɯ'
            | 'ɵ'
            | 'ø'
            | 'œ'
            | 'ʉ'
            | 'ʊ'
            | 'ʌ'
            | 'ɪ'
            | 'ɨ'
            | 'ɚ'
            | 'ɝ'
            | 'ᵻ'
            | 'ᵿ'
    )
}

pub fn syllable_count(phonemes: &str) -> usize {
    let stripped = strip_frame_markup(phonemes);
    let mut total = 0usize;
    for tok in stripped.split_whitespace() {
        let mut groups = 0usize;
        let mut in_v = false;
        let mut consonant_seen = true;
        for ch in tok.chars() {
            if is_ipa_vowel(ch) {
                if !in_v && consonant_seen {
                    groups += 1;
                }
                in_v = true;
                consonant_seen = false;
            } else if matches!(ch, 'ː' | 'ˈ' | 'ˌ') || ch.is_numeric() {
                if matches!(ch, 'ˈ' | 'ˌ') && groups > 0 {
                    in_v = false;
                    consonant_seen = true;
                } else {
                    in_v = false;
                }
            } else {
                in_v = false;
                consonant_seen = true;
            }
        }
        if tok.chars().any(char::is_alphabetic) {
            total += groups.max(1);
        }
    }
    total
}

fn is_cue_only(phonemes: &str) -> bool {
    phonemes.contains("<|emotion_")
        && !strip_frame_markup(phonemes)
            .chars()
            .any(char::is_alphabetic)
}

pub fn max_expected_frames(phonemes: &str) -> usize {
    let stripped = strip_frame_markup(phonemes);
    let eff_len = stripped.chars().count();
    let mut cap = FRAME_CAP_SLACK + (MAX_FRAMES_PER_PHONE * (eff_len as f64)).ceil() as usize;
    if is_cue_only(phonemes) {
        return cap.min(SINGLE_WORD_MAX_FRAMES);
    }
    if !phonemes.contains("<|emotion_") {
        let syl = syllable_count(phonemes).max(1);
        if syl <= SYLLABLE_CAP_MAX_SYL && eff_len <= SINGLE_WORD_MAX_PHONES * syl {
            cap = cap.min(SINGLE_WORD_MAX_FRAMES + SYLLABLE_CAP_PER_EXTRA * (syl - 1));
        }
    }
    cap
}

fn count_speech_bursts(wav: &[f32], sr: u32) -> usize {
    let hop = ((sr as f64) * 0.010) as usize;
    let hop = hop.max(1);
    let n = wav.len() / hop;
    if n == 0 {
        return 0;
    }
    let mut env = Vec::with_capacity(n);
    let mut peak = 0.0f32;
    for i in 0..n {
        let s = i * hop;
        let mean_sq: f32 = wav[s..s + hop].iter().map(|&x| x * x).sum::<f32>() / (hop as f32);
        let rms = mean_sq.sqrt();
        if rms > peak {
            peak = rms;
        }
        env.push(rms);
    }
    if peak <= 1e-6 {
        return 0;
    }
    let thresh = peak * 10.0f32.powf(BURST_THRESH_DB / 20.0);
    let min_gap = (BURST_MIN_GAP_MS / 10).max(1);
    let min_len = (BURST_MIN_MS / 10).max(1);
    let mut bursts: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    let mut last_on: usize = 0;
    for (i, &v) in env.iter().enumerate() {
        if v > thresh {
            match start {
                None => start = Some(i),
                Some(s) if i - last_on > min_gap => {
                    bursts.push((s, last_on));
                    start = Some(i);
                }
                _ => {}
            }
            last_on = i;
        }
    }
    if let Some(s) = start {
        bursts.push((s, last_on));
    }
    bursts.into_iter().filter(|(a, b)| (b - a + 1) >= min_len).count()
}

#[derive(Debug, Clone, Copy)]
struct BabbleAssessment {
    suspect: bool,
    bursts: usize,
    n_frames: usize,
}

fn babble_suspect(
    wav: &[f32],
    sr: u32,
    phonemes: &str,
    cap_frames: usize,
    n_frames: usize,
) -> BabbleAssessment {
    if is_cue_only(phonemes) {
        return BabbleAssessment {
            suspect: n_frames >= cap_frames.saturating_sub(1),
            bursts: 0,
            n_frames,
        };
    }
    let syl = syllable_count(phonemes);
    if syl == 0 || syl > BABBLE_MAX_SYLLABLES || phonemes.contains("<|emotion_") {
        return BabbleAssessment {
            suspect: false,
            bursts: 0,
            n_frames: 0,
        };
    }
    let bursts = count_speech_bursts(wav, sr);
    let hit_cap = syl <= 2 && n_frames >= cap_frames.saturating_sub(1);
    BabbleAssessment {
        suspect: bursts > syl || hit_cap,
        bursts,
        n_frames,
    }
}

fn babble_prefer(new: BabbleAssessment, old: BabbleAssessment) -> bool {
    if new.suspect != old.suspect {
        return !new.suspect;
    }
    new.bursts < old.bursts || (new.bursts == old.bursts && new.n_frames < old.n_frames)
}

fn edge_silence(wav: &[f32], sr: u32) -> (usize, usize) {
    let n_samp = wav.len();
    let win = ((0.01 * sr as f64) as usize).max(1);
    let n_win = n_samp / win;
    if n_win == 0 {
        return (n_samp, 0);
    }
    let thresh = 10.0f32.powf(EDGE_THRESH_DB / 20.0);
    let mut first_above: Option<usize> = None;
    let mut last_above: usize = 0;
    for w in 0..n_win {
        let s = w * win;
        let mean_abs = wav[s..s + win].iter().map(|x| x.abs()).sum::<f32>() / (win as f32);
        if mean_abs > thresh {
            if first_above.is_none() {
                first_above = Some(w);
            }
            last_above = w;
        }
    }
    let Some(first) = first_above else {
        return (n_samp, 0);
    };
    (first * win, n_samp.saturating_sub((last_above + 1) * win))
}

fn pause_pad_samples(prev_wav: &[f32], next_wav: &[f32], sr: u32, pause_s: f64) -> usize {
    let (lead_prev, mut tail) = edge_silence(prev_wav, sr);
    if lead_prev == prev_wav.len() {
        tail = prev_wav.len();
    }
    let (lead, _) = edge_silence(next_wav, sr);
    let target = (pause_s * sr as f64) as usize;
    target.saturating_sub(tail.saturating_add(lead))
}

fn join_audio_chunks(chunks: &[Vec<f32>], sr: u32, gaps: &[GapKind]) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    if chunks.len() == 1 {
        return chunks[0].clone();
    }
    let mut out = chunks[0].clone();
    for i in 1..chunks.len() {
        let pause_s = gaps
            .get(i - 1)
            .map(|g| g.silence_seconds())
            .unwrap_or(0.0);
        let pad = pause_pad_samples(&chunks[i - 1], &chunks[i], sr, pause_s);
        if pad > 0 {
            out.resize(out.len() + pad, 0.0);
        }
        out.extend_from_slice(&chunks[i]);
    }
    out
}

pub fn pad_to_codec_frame(wav: &[f32], sr: u32) -> Vec<f32> {
    if sr != VOICE_SAMPLE_RATE || wav.len() % CODEC_SAMPLES_PER_FRAME == 0 {
        return wav.to_vec();
    }
    let pad = CODEC_SAMPLES_PER_FRAME - (wav.len() % CODEC_SAMPLES_PER_FRAME);
    let mut out = Vec::with_capacity(wav.len() + pad);
    out.extend_from_slice(wav);
    out.resize(wav.len() + pad, 0.0);
    out
}

pub fn strip_encoder_pad_frame(mut codes: Vec<Vec<i64>>) -> Vec<Vec<i64>> {
    if codes.len() > 1 && codes.last().and_then(|r| r.first()).copied() == Some(ENCODER_PAD_CODE) {
        codes.pop();
    }
    codes
}

// ============================================================================
// 3. Pure-Rust `.npz` / `.npy` `<f4` Head Loader & GPT-2 ByteLevel BPE Tokenizer
// ============================================================================

struct VieNeuHeads {
    text_emb: Vec<f32>,   // [Vt, H]
    audio_emb: Vec<f32>,  // [n_vq, Va, H]
    text_vocab: usize,
    audio_vocab: usize,
    hidden: usize,
    xvec_w: Option<Vec<f32>>,    // [H, spk_dim]
    xvec_b: Option<Vec<f32>>,    // [H]
    xvec_ln_w: Option<Vec<f32>>, // [H]
    xvec_ln_b: Option<Vec<f32>>, // [H]
    xvec_ln_eps: f32,
    spk_dim: usize,
}

fn parse_npy_f32(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>), String> {
    if bytes.len() < 12 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("Header .npy không hợp lệ.".to_string());
    }
    let major = bytes[6];
    let (hdr_start, hdr_len) = match major {
        1 => (8usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("Header .npy v2 bị cắt.".to_string());
            }
            (
                10usize,
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            )
        }
        _ => return Err(format!("Phiên bản .npy chưa hỗ trợ: {major}")),
    };
    let data_start = hdr_start + 2 * usize::from(major == 1) + 4 * usize::from(major >= 2) + hdr_len;
    // Wait: header length field starts at byte 8 (2 bytes for v1, 4 bytes for v2/3)
    let (hdr_text_start, data_off) = if major == 1 {
        (10usize, 10usize + hdr_len)
    } else {
        (12usize, 12usize + hdr_len)
    };
    let _ = data_start;
    if data_off > bytes.len() {
        return Err("Độ dài header .npy vượt kích thước tệp.".to_string());
    }
    let hdr = std::str::from_utf8(&bytes[hdr_text_start..data_off])
        .map_err(|_| "Header .npy không phải UTF-8.".to_string())?;
    if !hdr.contains("'<f4'") && !hdr.contains("\"<f4\"") {
        return Err(format!("Chỉ hỗ trợ tensor <f4 trong .npz (nhận: {hdr})"));
    }
    if hdr.contains("fortran_order': True") || hdr.contains("fortran_order\": True") {
        return Err("Không hỗ trợ fortran_order=True trong .npz.".to_string());
    }
    static SHAPE_RE: OnceLock<Regex> = OnceLock::new();
    let re = SHAPE_RE.get_or_init(|| Regex::new(r"shape['\x22]\s*:\s*\(([^)]*)\)").unwrap());
    let caps = re
        .captures(hdr)
        .ok_or_else(|| format!("Không phân tích được shape .npy: {hdr}"))?;
    let shape: Vec<usize> = caps[1]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("Shape .npy lỗi: {s}")))
        .collect::<Result<Vec<_>, _>>()?;
    let count: usize = if shape.is_empty() {
        1
    } else {
        shape.iter().product()
    };
    let payload = &bytes[data_off..];
    if payload.len() < count * 4 {
        return Err(format!(
            "Dữ liệu .npy thiếu byte: cần {}, có {}",
            count * 4,
            payload.len()
        ));
    }
    let mut vals = Vec::with_capacity(count);
    for chunk in payload[..count * 4].chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((shape, vals))
}

fn read_npz_stored_entries(path: &Path) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>, String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("Không đọc được {}: {e}", path.display()))?;
    if raw.len() < 22 {
        return Err("Tệp .npz quá nhỏ.".to_string());
    }
    // Locate End of Central Directory signature 0x06054b50 searching backwards from end
    let min_eocd = raw.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for p in (min_eocd..=raw.len() - 22).rev() {
        if &raw[p..p + 4] == b"PK\x05\x06" {
            eocd_pos = Some(p);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "Không tìm thấy ZIP EOCD trong .npz.".to_string())?;
    let total_entries = u16::from_le_bytes([raw[eocd + 10], raw[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        raw[eocd + 16],
        raw[eocd + 17],
        raw[eocd + 18],
        raw[eocd + 19],
    ]) as usize;

    let mut out = HashMap::with_capacity(total_entries);
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if pos + 46 > raw.len() || &raw[pos..pos + 4] != b"PK\x01\x02" {
            return Err("ZIP Central Directory lỗi trong .npz.".to_string());
        }
        let method = u16::from_le_bytes([raw[pos + 10], raw[pos + 11]]);
        let comp_size =
            u32::from_le_bytes([raw[pos + 20], raw[pos + 21], raw[pos + 22], raw[pos + 23]])
                as usize;
        let uncomp_size =
            u32::from_le_bytes([raw[pos + 24], raw[pos + 25], raw[pos + 26], raw[pos + 27]])
                as usize;
        let name_len = u16::from_le_bytes([raw[pos + 28], raw[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([raw[pos + 30], raw[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([raw[pos + 32], raw[pos + 33]]) as usize;
        let local_off =
            u32::from_le_bytes([raw[pos + 42], raw[pos + 43], raw[pos + 44], raw[pos + 45]])
                as usize;

        if pos + 46 + name_len > raw.len() {
            return Err("Tên mục ZIP trong .npz bị cắt.".to_string());
        }
        let name = String::from_utf8_lossy(&raw[pos + 46..pos + 46 + name_len]).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        if method != 0 {
            return Err(format!(
                "Mục {name} trong .npz dùng phương thức nén {method} (chỉ hỗ trợ STORED=0)."
            ));
        }
        if local_off + 30 > raw.len() || &raw[local_off..local_off + 4] != b"PK\x03\x04" {
            return Err(format!("Local header ZIP lỗi cho {name}."));
        }
        let l_name_len = u16::from_le_bytes([raw[local_off + 26], raw[local_off + 27]]) as usize;
        let l_extra_len = u16::from_le_bytes([raw[local_off + 28], raw[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let size = comp_size.max(uncomp_size);
        if data_start + size > raw.len() {
            return Err(format!("Dữ liệu {name} trong .npz vượt ranh giới tệp."));
        }
        let key = name.trim_end_matches(".npy").to_string();
        let parsed = parse_npy_f32(&raw[data_start..data_start + size])?;
        out.insert(key, parsed);
    }
    Ok(out)
}

fn load_vieneu_heads_npz(path: &Path) -> Result<VieNeuHeads, String> {
    let mut map = read_npz_stored_entries(path)?;
    let (t_shape, text_emb) = map
        .remove("text_emb")
        .ok_or_else(|| "Thiếu text_emb trong vieneu_v3_heads.npz".to_string())?;
    let (a_shape, audio_emb) = map
        .remove("audio_emb")
        .ok_or_else(|| "Thiếu audio_emb trong vieneu_v3_heads.npz".to_string())?;
    if t_shape.len() != 2 || a_shape.len() != 3 || t_shape[1] != a_shape[2] {
        return Err(format!(
            "Kích thước embedding không hợp lệ: text={t_shape:?}, audio={a_shape:?}"
        ));
    }
    let text_vocab = t_shape[0];
    let hidden = t_shape[1];
    let audio_vocab = a_shape[1];

    let (xvec_w, xvec_b, xvec_ln_w, xvec_ln_b, xvec_ln_eps, spk_dim) =
        if let Some((xw_shape, xw)) = map.remove("xvec_w") {
            let spk_dim = if xw_shape.len() == 2 { xw_shape[1] } else { 192 };
            let xb = map
                .remove("xvec_b")
                .map(|(_, v)| v)
                .ok_or_else(|| "Thiếu xvec_b trong heads.npz".to_string())?;
            let ln_w = map
                .remove("xvec_ln_w")
                .map(|(_, v)| v)
                .ok_or_else(|| "Thiếu xvec_ln_w trong heads.npz".to_string())?;
            let ln_b = map
                .remove("xvec_ln_b")
                .map(|(_, v)| v)
                .ok_or_else(|| "Thiếu xvec_ln_b trong heads.npz".to_string())?;
            let eps = map
                .remove("xvec_ln_eps")
                .and_then(|(_, v)| v.first().copied())
                .unwrap_or(1e-5);
            (Some(xw), Some(xb), Some(ln_w), Some(ln_b), eps, spk_dim)
        } else {
            (None, None, None, None, 1e-5, 192)
        };

    Ok(VieNeuHeads {
        text_emb,
        audio_emb,
        text_vocab,
        audio_vocab,
        hidden,
        xvec_w,
        xvec_b,
        xvec_ln_w,
        xvec_ln_b,
        xvec_ln_eps,
        spk_dim,
    })
}

fn build_gpt2_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255 {
        let byte = b as u8;
        if !bs.contains(&byte) {
            bs.push(byte);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        table[b as usize] = char::from_u32(c).unwrap();
    }
    table
}

pub struct VieNeuTokenizer {
    vocab: HashMap<String, i64>,
    added_tokens: Vec<(String, i64)>,
    merges: HashMap<(String, String), usize>,
    byte_to_unicode: [char; 256],
    split_re: FancyRegex,
    unk_id: i64,
}

impl VieNeuTokenizer {
    pub fn empty() -> Self {
        let split_re = FancyRegex::new(r"\s+").unwrap();
        Self {
            vocab: HashMap::new(),
            added_tokens: Vec::new(),
            merges: HashMap::new(),
            byte_to_unicode: build_gpt2_byte_to_unicode(),
            split_re,
            unk_id: 0,
        }
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Không đọc được tokenizer.json: {e}"))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let val: Value =
            serde_json::from_str(raw).map_err(|e| format!("tokenizer.json không hợp lệ: {e}"))?;

        let mut vocab = HashMap::new();
        if let Some(obj) = val
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(Value::as_object)
        {
            for (k, v) in obj {
                if let Some(id) = v.as_i64() {
                    vocab.insert(k.clone(), id);
                }
            }
        }
        let mut added_tokens = Vec::new();
        if let Some(arr) = val.get("added_tokens").and_then(Value::as_array) {
            for item in arr {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(Value::as_str),
                    item.get("id").and_then(Value::as_i64),
                ) {
                    added_tokens.push((content.to_string(), id));
                    vocab.entry(content.to_string()).or_insert(id);
                }
            }
        }
        // Sort longest-first so greedy prefix match never splits a longer special token
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        if let Some(arr) = val
            .get("model")
            .and_then(|m| m.get("merges"))
            .and_then(Value::as_array)
        {
            for (rank, item) in arr.iter().enumerate() {
                if let Some(pair) = item.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                } else if let Some(s) = item.as_str() {
                    let mut sp = s.splitn(2, ' ');
                    if let (Some(a), Some(b)) = (sp.next(), sp.next()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let unk_token = val
            .get("model")
            .and_then(|m| m.get("unk_token"))
            .and_then(Value::as_str)
            .unwrap_or("<|unk|>");
        let unk_id = vocab.get(unk_token).copied().unwrap_or(43);

        let split_re = FancyRegex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )
        .map_err(|e| format!("Regex tokenizer lỗi: {e}"))?;

        Ok(Self {
            vocab,
            added_tokens,
            merges,
            byte_to_unicode: build_gpt2_byte_to_unicode(),
            split_re,
            unk_id,
        })
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if syms.len() <= 1 {
            return syms;
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..(syms.len() - 1) {
                if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map(|(br, _)| rank < br).unwrap_or(true) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, idx)) = best else {
                break;
            };
            let merged = format!("{}{}", syms[idx], syms[idx + 1]);
            let left_sym = syms[idx].clone();
            let right_sym = syms[idx + 1].clone();
            let mut next = Vec::with_capacity(syms.len());
            let mut i = 0usize;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == left_sym && syms[i + 1] == right_sym {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = next;
            if syms.len() <= 1 {
                break;
            }
        }
        syms
    }

    fn encode_plain_span(&self, span: &str, out: &mut Vec<i64>) {
        if span.is_empty() {
            return;
        }
        let nfc: String = span.nfc().collect();
        for mat in self.split_re.find_iter(&nfc).flatten() {
            let piece = mat.as_str();
            let byte_mapped: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_unicode[b as usize])
                .collect();
            for tok in self.bpe(&byte_mapped) {
                let id = self.vocab.get(&tok).copied().unwrap_or(self.unk_id);
                out.push(id);
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<i64> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut plain_start = 0usize;

        while cursor < text.len() {
            let rest = &text[cursor..];
            let mut matched: Option<(usize, i64)> = None;
            if rest.starts_with('<') {
                for (tok, id) in &self.added_tokens {
                    if rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((mlen, id)) = matched {
                if plain_start < cursor {
                    self.encode_plain_span(&text[plain_start..cursor], &mut out);
                }
                out.push(id);
                cursor += mlen;
                plain_start = cursor;
            } else {
                let step = rest.chars().next().map(char::len_utf8).unwrap_or(1);
                cursor += step;
            }
        }
        if plain_start < text.len() {
            self.encode_plain_span(&text[plain_start..], &mut out);
        }
        out
    }
}

// ============================================================================
// 4. Audio I/O, Windowed-Sinc Resampler, OnnxDenoiser & OnnxSpeakerEncoder
// ============================================================================

pub fn read_wav_any_mono_f32(root: &Path, path: &Path) -> Result<(Vec<f32>, u32), String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("Không đọc được tệp âm thanh {}: {e}", path.display()))?;
    if raw.len() >= 44 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
        let mut pos = 12usize;
        let mut audio_fmt = 0u16;
        let mut channels = 0u16;
        let mut sample_rate = 0u32;
        let mut bits_per_sample = 0u16;
        let mut sub_fmt = 0u16;
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= raw.len() {
            let id = &raw[pos..pos + 4];
            let size =
                u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                    as usize;
            pos += 8;
            let end = pos.saturating_add(size).min(raw.len());
            if id == b"fmt " && end - pos >= 16 {
                audio_fmt = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
                channels = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);
                sample_rate = u32::from_le_bytes([
                    raw[pos + 4],
                    raw[pos + 5],
                    raw[pos + 6],
                    raw[pos + 7],
                ]);
                bits_per_sample = u16::from_le_bytes([raw[pos + 14], raw[pos + 15]]);
                if audio_fmt == 0xFFFE && end - pos >= 26 {
                    sub_fmt = u16::from_le_bytes([raw[pos + 24], raw[pos + 25]]);
                }
            } else if id == b"data" {
                data_slice = Some(&raw[pos..end]);
                break;
            }
            pos = end + (size % 2);
        }

        let eff_fmt = if audio_fmt == 0xFFFE { sub_fmt } else { audio_fmt };
        if let Some(data) = data_slice {
            if channels > 0 && sample_rate >= 8_000 {
                let ch = channels as usize;
                let mut out = Vec::new();
                if eff_fmt == 1 && bits_per_sample == 16 {
                    let fb = ch * 2;
                    out.reserve(data.len() / fb);
                    for frame in data.chunks_exact(fb) {
                        let mut sum = 0.0f32;
                        for c in 0..ch {
                            let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]) as f32
                                / 32768.0;
                            sum += s;
                        }
                        out.push(sum / ch as f32);
                    }
                    return Ok((out, sample_rate));
                } else if eff_fmt == 1 && bits_per_sample == 24 {
                    let fb = ch * 3;
                    out.reserve(data.len() / fb);
                    for frame in data.chunks_exact(fb) {
                        let mut sum = 0.0f32;
                        for c in 0..ch {
                            let b0 = frame[c * 3] as i32;
                            let b1 = (frame[c * 3 + 1] as i32) << 8;
                            let b2 = (frame[c * 3 + 2] as i8 as i32) << 16;
                            sum += (b0 | b1 | b2) as f32 / 8_388_608.0;
                        }
                        out.push(sum / ch as f32);
                    }
                    return Ok((out, sample_rate));
                } else if eff_fmt == 1 && bits_per_sample == 32 {
                    let fb = ch * 4;
                    out.reserve(data.len() / fb);
                    for frame in data.chunks_exact(fb) {
                        let mut sum = 0.0f32;
                        for c in 0..ch {
                            let v = i32::from_le_bytes([
                                frame[c * 4],
                                frame[c * 4 + 1],
                                frame[c * 4 + 2],
                                frame[c * 4 + 3],
                            ]);
                            sum += v as f32 / 2_147_483_648.0;
                        }
                        out.push(sum / ch as f32);
                    }
                    return Ok((out, sample_rate));
                } else if eff_fmt == 3 && bits_per_sample == 32 {
                    let fb = ch * 4;
                    out.reserve(data.len() / fb);
                    for frame in data.chunks_exact(fb) {
                        let mut sum = 0.0f32;
                        for c in 0..ch {
                            let v = f32::from_le_bytes([
                                frame[c * 4],
                                frame[c * 4 + 1],
                                frame[c * 4 + 2],
                                frame[c * 4 + 3],
                            ]);
                            sum += v;
                        }
                        out.push(sum / ch as f32);
                    }
                    return Ok((out, sample_rate));
                }
            }
        }
    }

    // Fallback to standalone FFmpeg -> 48 kHz mono f32le WAV in temp file
    let ffmpeg = resolve_ffmpeg(root).ok_or_else(|| {
        if cfg!(windows) {
            "Không giải mã được tệp âm thanh tham chiếu (cần WAV hoặc runtime/ffmpeg.exe / ffmpeg trên PATH)."
        } else {
            "Không giải mã được tệp âm thanh tham chiếu (cần WAV hoặc cài đặt ffmpeg, ví dụ: sudo apt install ffmpeg / brew install ffmpeg)."
        }
        .to_string()
    })?;
    let tmp_wav = std::env::temp_dir().join(format!(
        "vieneu-ref-dec-{}.wav",
        uuid::Uuid::new_v4()
    ));
    let job = WinJobObject::new().map_err(|e| format!("JobObject lỗi: {e}"))?;
    let mut cmd = std::process::Command::new(&ffmpeg);
    cmd.args([
        "-y",
        "-i",
        &path.to_string_lossy(),
        "-ac",
        "1",
        "-ar",
        &VOICE_SAMPLE_RATE.to_string(),
        "-c:a",
        "pcm_f32le",
        &tmp_wav.to_string_lossy(),
    ])
    .current_dir(root)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Không chạy được FFmpeg giải mã tham chiếu: {e}"))?;
    let _ = job.assign_std_child(&child);
    let status = child
        .wait()
        .map_err(|e| format!("Lỗi chờ FFmpeg giải mã tham chiếu: {e}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp_wav);
        return Err("FFmpeg không giải mã được tệp tham chiếu.".to_string());
    }
    let decoded = read_wav_any_mono_f32(root, &tmp_wav);
    let _ = std::fs::remove_file(&tmp_wav);
    decoded
}

pub fn write_wav_pcm16_mono(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| format!("Không ghi được {}: {e}", path.display()))
}

/// High-quality pure-Rust anti-aliased windowed-sinc resampler (Blackman-Harris window, 32 taps).
pub fn resample_sinc_mono(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return samples.to_vec();
    }
    let ratio = (dst_sr as f64) / (src_sr as f64);
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0) * 0.95;
    let half_taps = 24usize;
    let half_support = (half_taps as f64) / cutoff;
    let inv_ratio = (src_sr as f64) / (dst_sr as f64);
    let n_in = samples.len() as isize;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) * inv_ratio;
        let k_min = (center - half_support).ceil() as isize;
        let k_max = (center + half_support).floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in k_min..=k_max {
            if k < 0 || k >= n_in {
                continue;
            }
            let x = center - (k as f64);
            let u = x / half_support;
            if u.abs() >= 1.0 {
                continue;
            }
            // Blackman-Harris window on [-1, 1]
            let phase = PI * (u + 1.0);
            let win = 0.35875
                - 0.48829 * phase.cos()
                + 0.14128 * (2.0 * phase).cos()
                - 0.01168 * (3.0 * phase).cos();
            let sx = cutoff * x;
            let sinc = if sx.abs() < 1e-9 {
                1.0
            } else {
                let p = PI * sx;
                p.sin() / p
            };
            let w = sinc * win * cutoff;
            acc += (samples[k as usize] as f64) * w;
            wsum += w;
        }
        let val = if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        };
        out.push(val);
    }
    out
}

/// Port of `V3TurboVieNeuTTS._preclean_reference_audio` (`librosa.effects.trim(top_db=30)` + 8s cap).
fn preclean_reference_audio(wav: &[f32], sr: u32) -> Vec<f32> {
    if wav.is_empty() {
        return Vec::new();
    }
    const FRAME_LEN: usize = 2048;
    const HOP_LEN: usize = 512;
    const TOP_DB: f64 = 30.0;

    let trimmed = if wav.len() >= FRAME_LEN {
        let pad = FRAME_LEN / 2;
        let n_frames = 1 + wav.len() / HOP_LEN;
        let mut rms = Vec::with_capacity(n_frames);
        let mut max_rms = 0.0f64;
        for f in 0..n_frames {
            let center = f * HOP_LEN;
            let mut sum_sq = 0.0f64;
            for j in 0..FRAME_LEN {
                let idx = (center + j) as isize - pad as isize;
                let s = if idx >= 0 && (idx as usize) < wav.len() {
                    wav[idx as usize] as f64
                } else {
                    0.0
                };
                sum_sq += s * s;
            }
            let r = (sum_sq / FRAME_LEN as f64).sqrt();
            if r > max_rms {
                max_rms = r;
            }
            rms.push(r);
        }
        if max_rms > 1e-9 {
            let thresh = max_rms * 10.0f64.powf(-TOP_DB / 20.0);
            let first = rms.iter().position(|&r| r > thresh);
            let last = rms.iter().rposition(|&r| r > thresh);
            if let (Some(a), Some(b)) = (first, last) {
                let start = (a * HOP_LEN).min(wav.len());
                let end = ((b + 1) * HOP_LEN).min(wav.len());
                if end > start {
                    wav[start..end].to_vec()
                } else {
                    wav.to_vec()
                }
            } else {
                wav.to_vec()
            }
        } else {
            wav.to_vec()
        }
    } else {
        let first = wav.iter().position(|x| x.abs() > 1e-5);
        let last = wav.iter().rposition(|x| x.abs() > 1e-5);
        if let (Some(a), Some(b)) = (first, last) {
            let margin = ((0.01 * sr as f64) as usize).max(1);
            let start = a.saturating_sub(margin);
            let end = (b + margin + 1).min(wav.len());
            wav[start..end].to_vec()
        } else {
            wav.to_vec()
        }
    };

    let cap = (MAX_REF_SECONDS * sr as f64) as usize;
    if trimmed.len() > cap {
        trimmed[..cap].to_vec()
    } else {
        trimmed
    }
}

/// Exact port of `vieneu._v3_turbo_engine.onnx_denoiser.OnnxDenoiser` (`denoiser.onnx`).
struct OnnxDenoiser {
    sess: Session,
}

impl OnnxDenoiser {
    const N_FFT: usize = 1680;
    const HOP: usize = 420;
    const WAV_RATE: u32 = 44_100;
    const N_BINS: usize = Self::N_FFT / 2 + 1; // 841

    fn load(root: &Path, onnx_path: &Path, threads: usize) -> Result<Self, String> {
        let sess = build_voice_ort_session(root, onnx_path, false, threads)?;
        Ok(Self { sess })
    }

    fn periodic_hann() -> Vec<f32> {
        (0..Self::N_FFT)
            .map(|n| {
                (0.5 - 0.5 * (2.0 * PI * (n as f64) / (Self::N_FFT as f64)).cos()) as f32
            })
            .collect()
    }

    fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
        let n = x.len();
        let mut out = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            let idx = if n > 1 {
                let period = 2 * (n - 1);
                let m = i % period;
                if m < n { m } else { period - m }
            } else {
                0
            };
            out.push(x[idx]);
        }
        out.extend_from_slice(x);
        for i in 1..=pad {
            let idx = if n > 1 {
                let period = 2 * (n - 1);
                let pos = (n - 1) + i;
                let m = pos % period;
                if m < n { m } else { period - m }
            } else {
                0
            };
            out.push(x[idx]);
        }
        out
    }

    fn denoise(&mut self, wav: &[f32], sr: u32) -> Result<Vec<f32>, String> {
        if wav.is_empty() {
            return Ok(Vec::new());
        }
        let wav_44k = resample_sinc_mono(wav, sr, Self::WAV_RATE);
        let orig_len = wav_44k.len();
        let abs_max = wav_44k
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1e-7);

        let mut w = Vec::with_capacity(orig_len + 441);
        for &v in &wav_44k {
            w.push(v / abs_max);
        }
        w.resize(orig_len + 441, 0.0);

        // `_forward`: normalize -> STFT -> denoiser.onnx -> iSTFT
        let fwd_max = w.iter().fold(0.0f32, |m, &v| m.max(v.abs())) + 1e-7;
        for v in &mut w {
            *v /= fwd_max;
        }

        let win = Self::periodic_hann();
        let pad = Self::N_FFT / 2; // 840
        let xp = Self::reflect_pad(&w, pad);
        if xp.len() < Self::N_FFT {
            return Ok(wav_44k);
        }
        let n_frames_all = 1 + (xp.len() - Self::N_FFT) / Self::HOP;
        if n_frames_all <= 1 {
            return Ok(wav_44k);
        }
        let t_frames = n_frames_all - 1; // drop last frame (matches onnx_denoiser.py)

        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(Self::N_FFT);
        let fft_inv = planner.plan_fft_inverse(Self::N_FFT);

        let mut mag = vec![0.0f32; Self::N_BINS * t_frames];
        let mut cos_arr = vec![0.0f32; Self::N_BINS * t_frames];
        let mut sin_arr = vec![0.0f32; Self::N_BINS * t_frames];
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); Self::N_FFT];

        for t in 0..t_frames {
            let start = t * Self::HOP;
            for k in 0..Self::N_FFT {
                buf[k] = Complex::new(xp[start + k] * win[k], 0.0);
            }
            fft_fwd.process(&mut buf);
            for f in 0..Self::N_BINS {
                let c = buf[f];
                let m = (c.re * c.re + c.im * c.im).sqrt();
                let phi = c.im.atan2(c.re);
                let idx = f * t_frames + t;
                mag[idx] = m;
                cos_arr[idx] = phi.cos();
                sin_arr[idx] = phi.sin();
            }
        }

        let t_mag = Tensor::from_array(([1usize, Self::N_BINS, t_frames], mag))
            .map_err(|e| format!("Tensor mag denoiser lỗi: {e}"))?;
        let t_cos = Tensor::from_array(([1usize, Self::N_BINS, t_frames], cos_arr))
            .map_err(|e| format!("Tensor cos denoiser lỗi: {e}"))?;
        let t_sin = Tensor::from_array(([1usize, Self::N_BINS, t_frames], sin_arr))
            .map_err(|e| format!("Tensor sin denoiser lỗi: {e}"))?;

        let inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
            ("mag", SessionInputValue::from(t_mag)),
            ("cos", SessionInputValue::from(t_cos)),
            ("sin", SessionInputValue::from(t_sin)),
        ];
        let outputs = self
            .sess
            .run(inputs)
            .map_err(|e| format!("Lỗi chạy denoiser.onnx: {e}"))?;
        let (_, sep_mag) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Lỗi đọc sep_mag denoiser: {e}"))?;
        let (_, sep_cos) = outputs[1]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Lỗi đọc sep_cos denoiser: {e}"))?;
        let (_, sep_sin) = outputs[2]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Lỗi đọc sep_sin denoiser: {e}"))?;

        // iSTFT: replicate-pad last frame -> T_istft = t_frames + 1
        let t_istft = t_frames + 1;
        let siglen = Self::N_FFT + Self::HOP * (t_istft - 1);
        let mut out_sig = vec![0.0f64; siglen];
        let mut wsum = vec![0.0f64; siglen];
        let w2: Vec<f64> = win.iter().map(|&v| (v as f64) * (v as f64)).collect();
        let inv_n = 1.0f32 / (Self::N_FFT as f32);

        for t in 0..t_istft {
            let src_t = t.min(t_frames - 1);
            for f in 0..Self::N_BINS {
                let idx = f * t_frames + src_t;
                let m = sep_mag[idx];
                buf[f] = Complex::new(m * sep_cos[idx], m * sep_sin[idx]);
            }
            // Hermitian mirror for bins N_BINS..N_FFT (841..1680)
            for k in 1..(Self::N_FFT / 2) {
                buf[Self::N_FFT - k] = buf[k].conj();
            }
            fft_inv.process(&mut buf);
            let s = t * Self::HOP;
            for k in 0..Self::N_FFT {
                // rustfft inverse is unscaled -> divide by N_FFT (1680.0)
                let sample = (buf[k].re * inv_n) as f64 * (win[k] as f64);
                out_sig[s + k] += sample;
                wsum[s + k] += w2[k];
            }
        }

        let mut clean = Vec::with_capacity(orig_len);
        for i in 0..orig_len {
            let p = pad + i;
            let val = if p < siglen - pad {
                (out_sig[p] / wsum[p].max(1e-11)) as f32
            } else {
                0.0
            };
            clean.push(val * abs_max);
        }
        Ok(clean)
    }
}

/// Exact port of `vieneu._v3_turbo_engine.speaker.onnx_extractor.OnnxSpeakerEncoder`.
struct OnnxSpeakerEncoder {
    sess: Session,
}

impl OnnxSpeakerEncoder {
    fn load(root: &Path, onnx_path: &Path, threads: usize) -> Result<Self, String> {
        let sess = build_voice_ort_session(root, onnx_path, false, threads)?;
        Ok(Self { sess })
    }

    fn embed(&mut self, wav: &[f32], sr: u32) -> Result<Vec<f32>, String> {
        let cap = (30.0 * sr as f64) as usize;
        let capped = if wav.len() > cap { &wav[..cap] } else { wav };
        let wav_16k = resample_sinc_mono(capped, sr, 16_000);
        let (n_frames, mut feats) = kaldi_fbank(&wav_16k, 80, KaldiWindow::Povey);
        if n_frames == 0 {
            return Err("Audio tham chiếu quá ngắn để trích xuất đặc trưng giọng nói.".to_string());
        }
        // Per-mel-bin mean normalization (mean_norm = True)
        let mut means = [0.0f64; 80];
        for t in 0..n_frames {
            for m in 0..80 {
                means[m] += feats[t * 80 + m] as f64;
            }
        }
        for m in 0..80 {
            means[m] /= n_frames as f64;
        }
        for t in 0..n_frames {
            for m in 0..80 {
                feats[t * 80 + m] -= means[m] as f32;
            }
        }
        let inp = Tensor::from_array(([1usize, n_frames, 80], feats))
            .map_err(|e| format!("Tensor speaker_encoder lỗi: {e}"))?;
        let inputs: Vec<(&str, SessionInputValue<'_>)> =
            vec![("input", SessionInputValue::from(inp))];
        let outputs = self
            .sess
            .run(inputs)
            .map_err(|e| format!("Lỗi chạy speaker_encoder.onnx: {e}"))?;
        let (_, emb) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Lỗi đọc output speaker_encoder: {e}"))?;
        Ok(emb.to_vec())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveDenoiseAction {
    Accept,
    Blend,
    Bypass,
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    (dot / denom) as f32
}

/// Evaluates whether `denoiser.onnx` preserved the speaker's vocal formants:
/// - `sim >= 0.94` -> Accept denoised waveform
/// - `0.86 <= sim < 0.94` -> 50/50 Blend with clean original
/// - `sim < 0.86` -> Bypass denoiser to protect timbre/formants (especially male/husky voices)
pub fn decide_adaptive_denoise(emb_raw: &[f32], emb_denoised: &[f32]) -> (AdaptiveDenoiseAction, f32) {
    let sim = cosine_similarity(emb_raw, emb_denoised);
    let action = if sim >= 0.94 {
        AdaptiveDenoiseAction::Accept
    } else if sim >= 0.86 {
        AdaptiveDenoiseAction::Blend
    } else {
        AdaptiveDenoiseAction::Bypass
    };
    (action, sim)
}

// ============================================================================
// 5. Preset Voices, VoiceProfile, RepetitionHistory, Streaming Codec & VieNeuEngine
// ============================================================================

#[derive(Debug, Clone)]
pub struct PresetVoice {
    pub speaker_emb: Vec<f32>,
    pub codes: Option<Vec<Vec<i64>>>,
    pub nano_style: Option<Vec<Vec<f32>>>,
}

/// Reusable serialized zero-shot cloned voice profile (`.json`).
/// Allows enrolling a reference clip once and reusing it across `speak` / `stream`
/// calls with zero re-encoding latency.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub format: u32,
    pub name: String,
    pub model: String,
    pub created_at: String,
    pub speaker_emb: Vec<f32>,
    pub codes: Option<Vec<Vec<i64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nano_style: Option<Vec<Vec<f32>>>,
}

impl VoiceProfile {
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Không đọc được hồ sơ giọng {}: {e}", path.display()))?;
        let profile: Self = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
            .map_err(|e| format!("Tệp hồ sơ giọng không hợp lệ: {e}"))?;
        if profile.speaker_emb.is_empty() {
            return Err("Hồ sơ giọng thiếu speaker_emb.".to_string());
        }
        Ok(profile)
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Không tạo được thư mục đích: {e}"))?;
            }
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Không tuần tự hoá được hồ sơ giọng: {e}"))?;
        std::fs::write(path, body)
            .map_err(|e| format!("Không ghi được hồ sơ giọng {}: {e}", path.display()))
    }
}

#[derive(Debug, Clone)]
pub struct SynthParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub max_new_frames: usize,
    pub max_chars: usize,
    pub use_ref_codes: bool,
    pub denoise: bool,
    pub babble_retries: usize,
    pub frame_cap: bool,
    // v3-Nano flow-matching ODE knobs
    pub nano_steps: usize,
    pub nano_cfg: f32,
    pub nano_sway: f32,
    pub nano_speed: f32,
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 25,
            top_p: 0.95,
            repetition_penalty: 1.2,
            repetition_window: DEFAULT_REP_WINDOW,
            max_new_frames: 300,
            max_chars: 180,
            use_ref_codes: true,
            denoise: true,
            babble_retries: BABBLE_MAX_RETRIES,
            frame_cap: true,
            nano_steps: 16,
            nano_cfg: 3.0,
            nano_sway: 0.0,
            nano_speed: 1.0,
        }
    }
}

struct RepetitionHistory {
    window: usize,
    queues: Vec<VecDeque<i64>>,
    counts: Vec<HashMap<i64, usize>>,
}

impl RepetitionHistory {
    fn new(n_vq: usize, window: usize) -> Self {
        Self {
            window,
            queues: vec![VecDeque::new(); n_vq],
            counts: vec![HashMap::new(); n_vq],
        }
    }

    fn add(&mut self, ch: usize, code: i64) {
        if self.window == 0 {
            let map = &mut self.counts[ch];
            *map.entry(code).or_insert(0) += 1;
            return;
        }
        let q = &mut self.queues[ch];
        let map = &mut self.counts[ch];
        if q.len() >= self.window {
            if let Some(old) = q.pop_front() {
                if let Some(c) = map.get_mut(&old) {
                    *c -= 1;
                    if *c == 0 {
                        map.remove(&old);
                    }
                }
            }
        }
        q.push_back(code);
        *map.entry(code).or_insert(0) += 1;
    }

    fn unique_codes(&self, ch: usize) -> impl Iterator<Item = i64> + '_ {
        self.counts[ch].keys().copied()
    }
}

#[derive(Debug, Clone, Deserialize)]
struct CodecStreamMeta {
    streaming_decode: StreamingDecodeSpec,
}

#[derive(Debug, Clone, Deserialize)]
struct StreamingDecodeSpec {
    transformer_offsets: Vec<TransformerOffsetSpec>,
    attention_caches: Vec<AttentionCacheSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct TransformerOffsetSpec {
    input_name: String,
    output_name: String,
    shape: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct AttentionCacheSpec {
    offset_input_name: String,
    offset_output_name: String,
    cached_keys_input_name: String,
    cached_keys_output_name: String,
    cached_values_input_name: String,
    cached_values_output_name: String,
    cached_positions_input_name: String,
    cached_positions_output_name: String,
    offset_shape: Vec<usize>,
    cache_shape: Vec<usize>,
    positions_shape: Vec<usize>,
}

fn build_voice_ort_session(
    root: &Path,
    model_path: &Path,
    want_cuda: bool,
    threads: usize,
) -> Result<Session, String> {
    if want_cuda && has_cuda_onnx_provider(root) {
        if let Ok((sess, true)) = build_ort_session_device(root, model_path, true, threads) {
            return Ok(sess);
        }
    }
    let env = get_ort_env(root)?;
    let mut builder = Session::builder(env)
        .map_err(|e| format!("Không tạo được ONNX SessionBuilder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("Không cấu hình được opt level ONNX: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("Không cấu hình được inter_threads ONNX: {e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| format!("Không cấu hình được intra_threads ONNX: {e}"))?
        .with_intra_op_spinning(false)
        .map_err(|e| format!("Không cấu hình được allow_spinning ONNX: {e}"))?;
    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("Không nạp được ONNX ({}): {e}", model_path.display()))
}

struct VieNeuConfig {
    n_vq: usize,
    hidden: usize,
    num_layers: usize,
    local_layers: usize,
    local_heads: usize,
    local_head_dim: usize,
    audio_pad: i64,
    tps: i64,
    tpe: i64,
    sgs: i64,
    eos_speech: i64,
    ref_slot: i64,
    default_style_id: i64,
    use_speaker_embedding: bool,
    speaker_encoder_filename: String,
}

impl VieNeuConfig {
    fn empty() -> Self {
        Self {
            n_vq: 16,
            hidden: 768,
            num_layers: 12,
            local_layers: 1,
            local_heads: 8,
            local_head_dim: 96,
            audio_pad: 1024,
            tps: 3,
            tpe: 4,
            sgs: 5,
            eos_speech: 6,
            ref_slot: 7,
            default_style_id: 16,
            use_speaker_embedding: true,
            speaker_encoder_filename: "speaker_encoder.onnx".to_string(),
        }
    }

    fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Không đọc được {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    fn from_json_str(raw: &str) -> Result<Self, String> {
        let c: Value =
            serde_json::from_str(raw).map_err(|e| format!("config.json lỗi JSON: {e}"))?;
        let get_u = |k: &str, d: usize| c.get(k).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(d);
        let get_i = |k: &str, d: i64| c.get(k).and_then(Value::as_i64).unwrap_or(d);
        let hidden = get_u("hidden_size", 768);
        let local_heads = get_u("local_num_attention_heads", 8);
        Ok(Self {
            n_vq: get_u("n_vq", 16),
            hidden,
            num_layers: get_u("num_hidden_layers", 12),
            local_layers: get_u("local_num_hidden_layers", 1),
            local_heads,
            local_head_dim: hidden / local_heads.max(1),
            audio_pad: get_i("audio_pad_token_id", 1024),
            tps: get_i("text_prompt_start_token_id", 3),
            tpe: get_i("text_prompt_end_token_id", 4),
            sgs: get_i("speech_generation_start_token_id", 5),
            eos_speech: get_i("speech_generation_end_token_id", 6),
            ref_slot: get_i("audio_ref_slot_token_id", 7),
            default_style_id: get_i("default_style_token_id", 16),
            use_speaker_embedding: c
                .get("use_speaker_embedding")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            speaker_encoder_filename: c
                .get("speaker_encoder_filename")
                .and_then(Value::as_str)
                .unwrap_or("speaker_encoder.onnx")
                .to_string(),
        })
    }
}

pub type NativeVieNeuEngine = VieNeuEngine;

enum EngineCore {
    CandleTurbo {
        model: Box<CandleV3Turbo>,
        codec: Box<MossAudioCodec>,
    },
    OnnxTurbo {
        sess_pre: Session,
        sess_dec: Session,
        sess_ac: Session,
        /// `decode_full` codec session: only a fallback when the streaming `decode_step`
        /// codec is unavailable, so it is built on first use (saves ~1.3 s and its RAM at load).
        sess_codec_dec: Option<Session>,
        sess_codec_step: Option<Session>,
        codec_stream_spec: Option<StreamingDecodeSpec>,
        sess_codec_enc: Option<Session>,
    },
    OnnxNano {
        nano: Box<OnnxV3NanoEngine>,
    },
}

pub struct VieNeuEngine {
    root: PathBuf,
    checkpoint_dir: PathBuf,
    codec_dir: PathBuf,
    threads: usize,
    want_cuda: bool,
    sample_rate: u32,
    pub backend_label: String,
    cfg: VieNeuConfig,
    heads: VieNeuHeads,
    tokenizer: VieNeuTokenizer,
    g2p: SeaG2pPipeline,
    presets: HashMap<String, PresetVoice>,
    preset_infos: HashMap<String, PresetVoiceInfo>,
    aliases: HashMap<String, String>,
    default_voice: Option<String>,
    core: EngineCore,
    denoiser: Option<OnnxDenoiser>,
    speaker_encoder: Option<OnnxSpeakerEncoder>,
    ref_cache_order: VecDeque<String>,
    ref_cache: HashMap<String, (Vec<f32>, Option<Vec<Vec<i64>>>, Vec<f32>)>,
    last_raw_ref_emb: Option<Vec<f32>>,
}

impl VieNeuEngine {
    pub fn load_variant(
        home: &Path,
        variant: &ModelVariant,
        threads: usize,
        want_cuda: bool,
    ) -> Result<Self, String> {
        Self::load_variant_with_backend(
            home,
            variant,
            BackendPreference::Auto,
            threads,
            want_cuda,
        )
    }

    pub fn load_variant_with_backend(
        home: &Path,
        variant: &ModelVariant,
        backend: BackendPreference,
        threads: usize,
        want_cuda: bool,
    ) -> Result<Self, String> {
        let checkpoint_path = variant.resolve_checkpoint_dir(home);
        let codec_dir = default_codec_dir(home);
        Self::load_with_backend(home, &checkpoint_path, &codec_dir, backend, threads, want_cuda)
    }

    pub fn load(
        root: &Path,
        checkpoint_dir: &Path,
        codec_dir: &Path,
        threads: usize,
        want_cuda: bool,
    ) -> Result<Self, String> {
        Self::load_with_backend(
            root,
            checkpoint_dir,
            codec_dir,
            BackendPreference::Auto,
            threads,
            want_cuda,
        )
    }

    pub fn load_with_backend(
        root: &Path,
        checkpoint_path: &Path,
        codec_dir: &Path,
        backend: BackendPreference,
        threads: usize,
        want_cuda: bool,
    ) -> Result<Self, String> {
        let dict_path = resolve_sea_g2p_dict(root).ok_or_else(|| {
            "Thiếu tệp từ điển sea_g2p.bin trong models/ (chạy `vieneu download`).".to_string()
        })?;
        let g2p = SeaG2pPipeline::open(&dict_path)?;
        let effective_threads = if threads > 0 {
            threads.min(16)
        } else {
            cpu_threads()
        };

        // ── Case 1: VieNeu-TTS-v3-Nano (24 kHz ONNX Flow-Matching) ──────────
        if checkpoint_path.join("vector_estimator.onnx").is_file()
            || checkpoint_path
                .to_string_lossy()
                .to_ascii_lowercase()
                .contains("v3-nano")
        {
            if !checkpoint_path.join("vector_estimator.onnx").is_file() {
                return Err(format!(
                    "Chưa tải model VieNeu-TTS-v3-Nano tại {}. Hãy chạy: vieneu download --model nano",
                    checkpoint_path.display()
                ));
            }
            let voices_path = resolve_nano_voices_json(root).ok_or_else(|| {
                "Thiếu tệp voices_v3_nano.json (hãy chạy `vieneu download --model nano`)."
                    .to_string()
            })?;
            let mut presets = HashMap::new();
            let mut preset_infos = HashMap::new();
            let mut aliases = HashMap::new();
            let mut default_voice = None;
            Self::load_voices_file(
                &voices_path,
                &mut presets,
                &mut preset_infos,
                &mut aliases,
                &mut default_voice,
            )?;
            let nano = OnnxV3NanoEngine::load(root, checkpoint_path, effective_threads)?;
            if want_cuda {
                crate::ort_runtime::emit_gpu_fallback_warning_once(false, true);
            }
            let sr = nano.sample_rate;
            return Ok(Self {
                root: root.to_path_buf(),
                checkpoint_dir: checkpoint_path.to_path_buf(),
                codec_dir: codec_dir.to_path_buf(),
                threads: effective_threads,
                want_cuda: false,
                sample_rate: sr,
                backend_label: "ONNX / CPU / v3-Nano 24kHz".to_string(),
                cfg: VieNeuConfig::empty(),
                heads: VieNeuHeads {
                    text_emb: Vec::new(),
                    audio_emb: Vec::new(),
                    text_vocab: 0,
                    audio_vocab: 0,
                    hidden: 0,
                    xvec_w: None,
                    xvec_b: None,
                    xvec_ln_w: None,
                    xvec_ln_b: None,
                    xvec_ln_eps: 1e-5,
                    spk_dim: 192,
                },
                tokenizer: VieNeuTokenizer::empty(),
                g2p,
                presets,
                preset_infos,
                aliases,
                default_voice,
                core: EngineCore::OnnxNano {
                    nano: Box::new(nano),
                },
                denoiser: None,
                speaker_encoder: None,
                ref_cache_order: VecDeque::new(),
                ref_cache: HashMap::new(),
                last_raw_ref_emb: None,
            });
        }

        // Load Turbo 33 preset voices
        let voices_path = resolve_preset_voices_json(root)
            .ok_or_else(|| "Thiếu tệp voices_v3_turbo.json trong models/ hoặc assets/.".to_string())?;
        let mut presets = HashMap::new();
        let mut preset_infos = HashMap::new();
        let mut aliases = HashMap::new();
        let mut default_voice = None;
        let models_voices = root.join("models").join("voices_v3_turbo.json");
        if models_voices.is_file() && models_voices != voices_path {
            let _ = Self::load_voices_file(
                &models_voices,
                &mut presets,
                &mut preset_infos,
                &mut aliases,
                &mut default_voice,
            );
        }
        Self::load_voices_file(
            &voices_path,
            &mut presets,
            &mut preset_infos,
            &mut aliases,
            &mut default_voice,
        )?;
        let ckpt_dir_for_extras = if checkpoint_path.is_file() {
            checkpoint_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| checkpoint_path.to_path_buf())
        } else {
            checkpoint_path.to_path_buf()
        };
        let repo_voices = ckpt_dir_for_extras.join("voices_v3_turbo.json");
        if repo_voices.is_file() && repo_voices != voices_path && repo_voices != models_voices {
            let _ = Self::load_voices_file(
                &repo_voices,
                &mut presets,
                &mut preset_infos,
                &mut aliases,
                &mut default_voice,
            );
        }

        // ── Case 2: Packed `audiocpp` GGUF single-file (Pure-Rust Candle) ───
        let explicit_gguf_file = checkpoint_path.is_file()
            && checkpoint_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        let is_q8_missing = checkpoint_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            && !checkpoint_path.is_file();
        if is_q8_missing {
            return Err(format!(
                "Chưa tải tệp GGUF tại {}. Hãy chạy: vieneu download --model q8",
                checkpoint_path.display()
            ));
        }

        let has_safetensors = checkpoint_path.join("update").join("model.safetensors").is_file()
            || checkpoint_path.join("model.safetensors").is_file();
        let candle_moss_dir = resolve_candle_moss_dir(&ckpt_dir_for_extras, codec_dir);
        let dir_gguf = if !explicit_gguf_file && !has_safetensors && checkpoint_path.is_dir() {
            find_gguf_in_dir(checkpoint_path)
        } else {
            None
        };
        let onnx_sub = if checkpoint_path.is_dir() {
            resolve_onnx_turbo_subdir(checkpoint_path)
        } else {
            None
        };
        let onnx_codec_ok = onnx_codec_files_ready(&codec_dir);

        let onnx_cuda_ready = want_cuda
            && !crate::candle_v3_turbo::candle_has_compiled_gpu()
            && !explicit_gguf_file
            && dir_gguf.is_none()
            && onnx_sub.is_some()
            && onnx_codec_ok
            && has_cuda_onnx_provider(root);

        let use_candle = match backend {
            BackendPreference::Candle => true,
            BackendPreference::Onnx => false,
            BackendPreference::Auto => {
                if onnx_cuda_ready {
                    false
                } else {
                    explicit_gguf_file
                        || (has_safetensors && candle_moss_dir.is_some())
                        || dir_gguf.is_some()
                        || !(onnx_sub.is_some() && onnx_codec_ok)
                }
            }
        };

        if use_candle {
            let is_gguf = explicit_gguf_file || dir_gguf.is_some();
            let (model, codec, cfg_raw, tok_raw) = if is_gguf {
                let gguf_path = if explicit_gguf_file {
                    checkpoint_path.to_path_buf()
                } else {
                    dir_gguf.unwrap()
                };
                let gguf = AudiocppGguf::from_file(&gguf_path)?;
                let (model, cfg_raw, tok_raw) = CandleV3Turbo::load_from_gguf(&gguf, want_cuda)?;
                let codec = MossAudioCodec::load_from_gguf(&gguf, &model.device)?;
                (model, codec, cfg_raw, tok_raw)
            } else {
                if !has_safetensors {
                    let lower = checkpoint_path.to_string_lossy().to_ascii_lowercase();
                    if lower.contains("enhanced") {
                        return Err(format!(
                            "Chưa tải model Enhanced (.safetensors) tại {}. Model này là Gated Repo — hãy bấm Accept tại https://huggingface.co/{VOICE_MODEL_ENHANCED} rồi chạy: vieneu download --model enhanced --hf-token hf_xxx",
                            checkpoint_path.display()
                        ));
                    }
                    let mut installed_alt: Vec<&str> = Vec::new();
                    if default_nano_checkpoint_dir(root)
                        .join("vector_estimator.onnx")
                        .is_file()
                    {
                        installed_alt.push("nano");
                    }
                    let enh_dir = default_enhanced_checkpoint_dir(root);
                    if enh_dir.join("update").join("model.safetensors").is_file()
                        || enh_dir.join("model.safetensors").is_file()
                        || resolve_onnx_turbo_subdir(&enh_dir).is_some()
                    {
                        installed_alt.push("enhanced");
                    }
                    let alt_hint = if installed_alt.is_empty() {
                        String::new()
                    } else {
                        let first = installed_alt[0];
                        format!(
                            " (Phát hiện trên máy đã có sẵn model `{}` — thêm `--model {first}` hoặc đặt `VIENEU_MODEL={first}` để dùng ngay.)",
                            installed_alt.join("`, `")
                        )
                    };
                    return Err(format!(
                        "Chưa tải model Pure-Rust Candle (.safetensors) tại {}. Hãy chạy: vieneu download (hoặc dùng `--backend onnx` nếu bạn chỉ có bản ONNX cũ).{alt_hint}",
                        checkpoint_path.display()
                    ));
                }
                let moss_dir = candle_moss_dir.ok_or_else(|| {
                    format!(
                        "Thiếu codec MOSS Safetensors tại {} (cần `config.json` và `model-00001-of-00001.safetensors`). Hãy chạy: vieneu download",
                        codec_dir.display()
                    )
                })?;
                let (model, cfg_raw, tok_raw) =
                    CandleV3Turbo::load_from_safetensors_dir(checkpoint_path, want_cuda)?;
                let codec = MossAudioCodec::load_from_dir(&moss_dir, &model.device)?;
                (model, codec, cfg_raw, tok_raw)
            };

            let on_gpu = matches!(
                model.device,
                candle_core::Device::Cuda(_) | candle_core::Device::Metal(_)
            );
            if want_cuda && !on_gpu {
                crate::ort_runtime::emit_gpu_fallback_warning_once(false, false);
            }
            if !on_gpu && !is_gguf {
                crate::ort_runtime::emit_base_env_warnings_once(true, false);
            }

            let cfg = VieNeuConfig::from_json_str(&cfg_raw)?;
            let tokenizer = VieNeuTokenizer::from_json_str(&tok_raw)?;
            let heads = VieNeuHeads {
                text_emb: model.text_emb_f32.clone(),
                audio_emb: model.audio_emb_f32.clone(),
                text_vocab: model.text_vocab,
                audio_vocab: model.audio_vocab,
                hidden: model.cfg.hidden_size,
                xvec_w: model.xvec_w.clone(),
                xvec_b: model.xvec_b.clone(),
                xvec_ln_w: model.xvec_ln_w.clone(),
                xvec_ln_b: model.xvec_ln_b.clone(),
                xvec_ln_eps: 1e-5,
                spk_dim: model.spk_dim,
            };
            let backend_label = model.backend_label.clone();
            let sample_rate = codec.sample_rate;
            return Ok(Self {
                root: root.to_path_buf(),
                checkpoint_dir: ckpt_dir_for_extras,
                codec_dir: codec_dir.to_path_buf(),
                threads: effective_threads,
                want_cuda,
                sample_rate,
                backend_label,
                cfg,
                heads,
                tokenizer,
                g2p,
                presets,
                preset_infos,
                aliases,
                default_voice,
                core: EngineCore::CandleTurbo {
                    model: Box::new(model),
                    codec: Box::new(codec),
                },
                denoiser: None,
                speaker_encoder: None,
                ref_cache_order: VecDeque::new(),
                ref_cache: HashMap::new(),
                last_raw_ref_emb: None,
            });
        }

        // ── Case 3: ONNX Runtime v3-Turbo (`onnx_update/` or `onnx_int8/`) ──
        let Some(onnx_dir) = onnx_sub else {
            let lower = checkpoint_path.to_string_lossy().to_ascii_lowercase();
            if lower.contains("enhanced") {
                return Err(format!(
                    "Chưa tải model Enhanced ONNX tại {}. Hãy bấm Accept tại https://huggingface.co/{VOICE_MODEL_ENHANCED} rồi chạy: vieneu download --model enhanced --backend onnx --hf-token hf_xxx",
                    checkpoint_path.display()
                ));
            }
            return Err(format!(
                "Thiếu thư mục onnx_update/ tại {} (hãy chạy `vieneu download --backend onnx` để tải bản ONNX).",
                checkpoint_path.display()
            ));
        };
        if !onnx_codec_ok {
            return Err(format!(
                "Thiếu codec MOSS ONNX tại {} (hãy chạy `vieneu download --backend onnx`).",
                codec_dir.display()
            ));
        }

        let cfg = VieNeuConfig::from_file(&onnx_dir.join("config.json"))?;
        let heads = load_vieneu_heads_npz(&onnx_dir.join("vieneu_v3_heads.npz"))?;
        let tokenizer = VieNeuTokenizer::from_file(&onnx_dir.join("tokenizer.json"))?;

        let use_cuda = want_cuda && has_cuda_onnx_provider(root);
        if want_cuda && !use_cuda {
            crate::ort_runtime::emit_gpu_fallback_warning_once(true, false);
        }
        if !use_cuda {
            crate::ort_runtime::emit_base_env_warnings_once(true, true);
        }
        let backend_label = if use_cuda {
            "ONNX / CUDA / FP32".to_string()
        } else {
            "ONNX / CPU / FP32".to_string()
        };

        let sess_pre = build_voice_ort_session(
            root,
            &onnx_dir.join("vieneu_prefill.onnx"),
            use_cuda,
            effective_threads,
        )?;
        let sess_dec = build_voice_ort_session(
            root,
            &onnx_dir.join("vieneu_decode_step.onnx"),
            use_cuda,
            effective_threads,
        )?;
        let sess_ac = build_voice_ort_session(
            root,
            &onnx_dir.join("vieneu_acoustic_cached.onnx"),
            use_cuda,
            effective_threads,
        )?;
        let (sess_codec_step, codec_stream_spec) = {
            let meta_path = codec_dir.join("codec_browser_onnx_meta.json");
            let step_path = codec_dir.join("moss_audio_tokenizer_decode_step.onnx");
            if meta_path.is_file() && step_path.is_file() {
                match std::fs::read_to_string(&meta_path)
                    .ok()
                    .and_then(|raw| serde_json::from_str::<CodecStreamMeta>(&raw).ok())
                {
                    Some(meta) => match build_voice_ort_session(
                        root,
                        &step_path,
                        use_cuda,
                        effective_threads,
                    ) {
                        Ok(s) => (Some(s), Some(meta.streaming_decode)),
                        Err(_) => (None, None),
                    },
                    None => (None, None),
                }
            } else {
                (None, None)
            }
        };
        let sess_codec_dec = if sess_codec_step.is_some() && codec_stream_spec.is_some() {
            None
        } else {
            Some(build_voice_ort_session(
                root,
                &codec_dir.join("moss_audio_tokenizer_decode_full.onnx"),
                use_cuda,
                effective_threads,
            )?)
        };

        Ok(Self {
            root: root.to_path_buf(),
            checkpoint_dir: ckpt_dir_for_extras,
            codec_dir: codec_dir.to_path_buf(),
            threads: effective_threads,
            want_cuda: use_cuda,
            sample_rate: VOICE_SAMPLE_RATE,
            backend_label,
            cfg,
            heads,
            tokenizer,
            g2p,
            presets,
            preset_infos,
            aliases,
            default_voice,
            core: EngineCore::OnnxTurbo {
                sess_pre,
                sess_dec,
                sess_ac,
                sess_codec_dec,
                sess_codec_step,
                codec_stream_spec,
                sess_codec_enc: None,
            },
            denoiser: None,
            speaker_encoder: None,
            ref_cache_order: VecDeque::new(),
            ref_cache: HashMap::new(),
            last_raw_ref_emb: None,
        })
    }

    fn load_voices_file(
        path: &Path,
        presets: &mut HashMap<String, PresetVoice>,
        preset_infos: &mut HashMap<String, PresetVoiceInfo>,
        aliases: &mut HashMap<String, String>,
        default_voice: &mut Option<String>,
    ) -> Result<(), String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Không đọc được {}: {e}", path.display()))?;
        let val: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
            .map_err(|e| format!("Tệp voices JSON lỗi: {e}"))?;
        let file_default = val.get("default_voice").and_then(Value::as_str);
        if let Some(obj) = val.get("presets").and_then(Value::as_object) {
            for (name, v) in obj {
                let Some(emb_arr) = v.get("speaker_emb").and_then(Value::as_array) else {
                    continue;
                };
                let speaker_emb: Vec<f32> = emb_arr
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|x| x as f32)
                    .collect();
                let codes = v.get("codes").and_then(Value::as_array).map(|rows| {
                    let raw_codes: Vec<Vec<i64>> = rows
                        .iter()
                        .filter_map(Value::as_array)
                        .map(|r| r.iter().filter_map(Value::as_i64).collect())
                        .collect();
                    strip_encoder_pad_frame(raw_codes)
                });
                let nano_style = v.get("style").and_then(Value::as_array).map(|rows| {
                    rows.iter()
                        .filter_map(Value::as_array)
                        .map(|r| {
                            r.iter()
                                .filter_map(Value::as_f64)
                                .map(|x| x as f32)
                                .collect::<Vec<f32>>()
                        })
                        .collect::<Vec<Vec<f32>>>()
                });
                let code_frames = codes
                    .as_ref()
                    .map(|c| c.len())
                    .or_else(|| nano_style.as_ref().map(|s| s.len()))
                    .unwrap_or(0);
                presets.insert(
                    name.clone(),
                    PresetVoice {
                        speaker_emb,
                        codes,
                        nano_style,
                    },
                );
                let mut voice_aliases = Vec::new();
                register_voice_aliases(aliases, name, name);
                if let Some(al) = v.get("aliases").and_then(Value::as_array) {
                    for a in al.iter().filter_map(Value::as_str) {
                        if !a.is_empty() && a != name {
                            voice_aliases.push(a.to_string());
                            register_voice_aliases(aliases, a, name);
                        }
                    }
                }
                preset_infos.insert(
                    name.clone(),
                    PresetVoiceInfo {
                        id: vietnamese_to_slug(name),
                        name: name.clone(),
                        description: v
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        gender: v
                            .get("gender")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        region: v
                            .get("region")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        style: v
                            .get("style")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        featured: v
                            .get("featured")
                            .and_then(Value::as_u64)
                            .and_then(|n| if n > 0 { Some(n as u32) } else { None }),
                        aliases: voice_aliases,
                        code_frames,
                        is_default: file_default == Some(name.as_str()),
                    },
                );
            }
        }
        if let Some(def) = file_default {
            if presets.contains_key(def) {
                *default_voice = Some(def.to_string());
                for (k, info) in preset_infos.iter_mut() {
                    info.is_default = k == def;
                }
            }
        }
        Ok(())
    }

    pub fn resolve_preset_canonical_name(&self, name: Option<&str>) -> Option<&str> {
        let query = name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(self.default_voice.as_deref())?;
        if let Some((k, _)) = self.presets.get_key_value(query) {
            return Some(k.as_str());
        }
        if let Some(canonical) = self.aliases.get(query) {
            return Some(canonical.as_str());
        }
        let lower = query.to_lowercase();
        if let Some(canonical) = self.aliases.get(&lower) {
            return Some(canonical.as_str());
        }
        let slug = vietnamese_to_slug(query);
        self.aliases.get(&slug).map(String::as_str)
    }

    pub fn resolve_preset_voice(&self, name: Option<&str>) -> Option<&PresetVoice> {
        let canonical = self.resolve_preset_canonical_name(name)?;
        self.presets.get(canonical)
    }

    pub fn has_preset_voice(&self, name: &str) -> bool {
        self.resolve_preset_canonical_name(Some(name)).is_some()
    }

    pub fn list_preset_voices(&self) -> Vec<String> {
        self.list_preset_voice_infos()
            .into_iter()
            .map(|i| i.name)
            .collect()
    }

    pub fn list_preset_voice_infos(&self) -> Vec<PresetVoiceInfo> {
        let mut infos: Vec<PresetVoiceInfo> = self.preset_infos.values().cloned().collect();
        infos.sort_by(|a, b| {
            let ra = a.featured.unwrap_or(u32::MAX);
            let rb = b.featured.unwrap_or(u32::MAX);
            ra.cmp(&rb).then_with(|| a.name.cmp(&b.name))
        });
        infos
    }

    pub fn default_voice_name(&self) -> Option<&str> {
        self.default_voice.as_deref()
    }

    pub fn checkpoint_dir(&self) -> &Path {
        &self.checkpoint_dir
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn is_nano(&self) -> bool {
        matches!(self.core, EngineCore::OnnxNano { .. })
    }

    pub fn encode_phonemes(&self, phonemes: &str) -> Vec<i64> {
        match &self.core {
            EngineCore::OnnxNano { nano } => nano.cfg.encode_phones(phonemes),
            _ => self.tokenizer.encode(phonemes),
        }
    }

    pub fn model_name(&self) -> String {
        if matches!(self.core, EngineCore::OnnxNano { .. }) {
            return NANO_MODEL_REPO.to_string();
        }
        let lower = self.checkpoint_dir.to_string_lossy().to_ascii_lowercase();
        if lower.contains("enhanced") {
            VOICE_MODEL_ENHANCED.to_string()
        } else if lower.contains("vieneu-tts-v3-turbo") {
            VOICE_MODEL.to_string()
        } else {
            self.checkpoint_dir.to_string_lossy().to_string()
        }
    }

    pub fn g2p(&self) -> &SeaG2pPipeline {
        &self.g2p
    }

    pub fn tokenizer(&self) -> &VieNeuTokenizer {
        &self.tokenizer
    }

    /// Enrolls a reference audio clip (`.wav`, `.mp3`, `.m4a`, `.ogg`, etc.) into a
    /// reusable `VoiceProfile` containing its 192-d speaker embedding and optional
    /// 16-codebook MOSS prompt codes (or `[50, 256]` style tokens for `v3-Nano`).
    pub fn enroll_voice_profile(
        &mut self,
        ref_audio_path: &Path,
        name: &str,
        denoise: bool,
        use_ref_codes: bool,
    ) -> Result<VoiceProfile, String> {
        if matches!(self.core, EngineCore::OnnxNano { .. }) {
            let (raw_orig_wav, raw_orig_sr) = read_wav_any_mono_f32(&self.root, ref_audio_path)?;
            let max_s = (30.0 * raw_orig_sr as f64) as usize;
            let mut wav = raw_orig_wav[..raw_orig_wav.len().min(max_s)].to_vec();
            let mut sr = raw_orig_sr;
            let raw_ref_emb = self.ensure_speaker_encoder()?.embed(&wav, sr)?;
            if denoise {
                if let Ok(den) = self.ensure_denoiser() {
                    if let Ok(den_wav) = den.denoise(&wav, sr) {
                        wav = den_wav;
                        sr = OnnxDenoiser::WAV_RATE;
                    }
                }
            }
            let speaker_emb = self.ensure_speaker_encoder()?.embed(&wav, sr)?;
            let wav_24k = resample_sinc_mono(&wav, sr, NANO_SAMPLE_RATE);
            let style = match &mut self.core {
                EngineCore::OnnxNano { nano } => nano.extract_reference_style(&wav_24k)?,
                _ => unreachable!(),
            };
            self.last_raw_ref_emb = Some(raw_ref_emb);
            return Ok(VoiceProfile {
                format: 1,
                name: name.to_string(),
                model: self.model_name(),
                created_at: Utc::now().to_rfc3339(),
                speaker_emb,
                codes: None,
                nano_style: Some(style),
            });
        }

        let (speaker_emb, codes) =
            self.prepare_reference(ref_audio_path, Some(name), denoise, use_ref_codes)?;
        Ok(VoiceProfile {
            format: 1,
            name: name.to_string(),
            model: self.model_name(),
            created_at: Utc::now().to_rfc3339(),
            speaker_emb,
            codes,
            nano_style: None,
        })
    }

    /// Measures Speaker Encoder Cosine Similarity (`SECS`) between a generated waveform
    /// and a target 192-d speaker embedding (or the last prepared raw reference embedding).
    pub fn measure_similarity_to_emb(
        &mut self,
        wav: &[f32],
        sample_rate: u32,
        target_emb: &[f32],
    ) -> Result<f32, String> {
        let emb = self.ensure_speaker_encoder()?.embed(wav, sample_rate)?;
        Ok(cosine_similarity(&emb, target_emb))
    }

    pub fn last_raw_reference_emb(&self) -> Option<&[f32]> {
        self.last_raw_ref_emb.as_deref()
    }

    // ── Speaker anchor & prompt embedding ────────────────────────────────────

    fn speaker_anchor(&self, speaker_emb: &[f32]) -> Result<Option<Vec<f32>>, String> {
        if !self.cfg.use_speaker_embedding {
            return Ok(None);
        }
        let (Some(xw), Some(xb), Some(ln_w), Some(ln_b)) = (
            &self.heads.xvec_w,
            &self.heads.xvec_b,
            &self.heads.xvec_ln_w,
            &self.heads.xvec_ln_b,
        ) else {
            return Err("heads.npz thiếu trọng số xvec_proj.".to_string());
        };
        if speaker_emb.len() != self.heads.spk_dim || !speaker_emb.iter().any(|&v| v != 0.0) {
            return Err("speaker_emb không hợp lệ hoặc toàn số 0.".to_string());
        }
        let h = self.heads.hidden;
        let d = self.heads.spk_dim;
        let mut proj = vec![0.0f32; h];
        for i in 0..h {
            let row = &xw[i * d..(i + 1) * d];
            let mut sum = xb[i];
            for j in 0..d {
                sum += speaker_emb[j] * row[j];
            }
            proj[i] = sum;
        }
        let mean: f64 = proj.iter().map(|&v| v as f64).sum::<f64>() / (h as f64);
        let var: f64 = proj
            .iter()
            .map(|&v| {
                let diff = (v as f64) - mean;
                diff * diff
            })
            .sum::<f64>()
            / (h as f64);
        let inv_std = 1.0 / (var + self.heads.xvec_ln_eps as f64).sqrt();
        let mut anchor = Vec::with_capacity(h);
        for i in 0..h {
            let normed = (((proj[i] as f64) - mean) * inv_std) as f32;
            anchor.push(normed * ln_w[i] + ln_b[i]);
        }
        Ok(Some(anchor))
    }

    fn build_rows(&self, phonemes: &str, ref_codes: Option<&[Vec<i64>]>) -> Vec<Vec<i64>> {
        let phone_ids = self.tokenizer.encode(phonemes);
        let mut text_ids = Vec::with_capacity(phone_ids.len() + 3);
        text_ids.push(self.cfg.default_style_id);
        text_ids.push(self.cfg.tps);
        text_ids.extend_from_slice(&phone_ids);
        text_ids.push(self.cfg.tpe);

        let cols = self.cfg.n_vq + 1;
        let extra = ref_codes.map(|rc| rc.len()).unwrap_or(0);
        let mut rows = Vec::with_capacity(text_ids.len() + extra);
        for tid in text_ids {
            let mut row = vec![self.cfg.audio_pad; cols];
            row[0] = tid;
            rows.push(row);
        }
        if let Some(rc) = ref_codes {
            for frame in rc {
                let mut row = vec![self.cfg.audio_pad; cols];
                row[0] = self.cfg.ref_slot;
                for ch in 0..self.cfg.n_vq.min(frame.len()) {
                    row[ch + 1] = frame[ch];
                }
                rows.push(row);
            }
        }
        rows
    }

    fn embed_rows(&self, rows: &[Vec<i64>], anchor: Option<&[f32]>) -> Vec<f32> {
        let t = rows.len();
        let h = self.heads.hidden;
        let va = self.heads.audio_vocab;
        let mut emb = vec![0.0f32; t * h];
        for (ti, row) in rows.iter().enumerate() {
            let dst = &mut emb[ti * h..(ti + 1) * h];
            let tid = (row[0].max(0) as usize).min(self.heads.text_vocab - 1);
            dst.copy_from_slice(&self.heads.text_emb[tid * h..(tid + 1) * h]);
            for ch in 0..self.cfg.n_vq {
                let code = row[ch + 1];
                if code != self.cfg.audio_pad && code >= 0 && (code as usize) < va {
                    let base = (ch * va + code as usize) * h;
                    let src = &self.heads.audio_emb[base..base + h];
                    for k in 0..h {
                        dst[k] += src[k];
                    }
                }
            }
            if let Some(anc) = anchor {
                for k in 0..h {
                    dst[k] += anc[k];
                }
            }
        }
        emb
    }

    // ── Sampling & Acoustic Frame ────────────────────────────────────────────

    fn sample_logits(
        logits_in: &[f32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        rep_pen: f32,
        hist: Option<&RepetitionHistory>,
        ch: usize,
        rng: &mut StdRng,
    ) -> i64 {
        let _p = crate::prof::scope(crate::prof::Stage::Sampling);
        let v = logits_in.len();
        let mut logits = logits_in.to_vec();
        if (rep_pen - 1.0).abs() > 1e-6 {
            if let Some(h) = hist {
                for idx_i64 in h.unique_codes(ch) {
                    if idx_i64 >= 0 && (idx_i64 as usize) < v {
                        let slot = &mut logits[idx_i64 as usize];
                        if *slot < 0.0 {
                            *slot *= rep_pen;
                        } else {
                            *slot /= rep_pen;
                        }
                    }
                }
            }
        }
        if temperature <= 0.0 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &x) in logits.iter().enumerate() {
                if x > best_v {
                    best_v = x;
                    best_i = i;
                }
            }
            return best_i as i64;
        }
        for x in &mut logits {
            *x /= temperature;
        }

        let mut cand: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        if top_k > 0 && top_k < v {
            cand.select_nth_unstable_by(top_k - 1, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            cand.truncate(top_k);
        }
        cand.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let max_l = cand[0].1;
        let mut probs: Vec<f64> = cand.iter().map(|&(_, l)| ((l - max_l) as f64).exp()).collect();
        let sum_p: f64 = probs.iter().sum();
        if sum_p > 0.0 {
            for p in &mut probs {
                *p /= sum_p;
            }
        }
        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f64;
            let mut renorm = 0.0f64;
            for p in &mut probs {
                let keep = cum < (top_p as f64);
                cum += *p;
                if keep {
                    renorm += *p;
                } else {
                    *p = 0.0;
                }
            }
            if renorm > 0.0 {
                for p in &mut probs {
                    *p /= renorm;
                }
            }
        }

        let u: f64 = rng.r#gen();
        let mut acc = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if u <= acc {
                return cand[i].0 as i64;
            }
        }
        cand[0].0 as i64
    }

    #[inline]
    fn matvec_audio_head(&self, vec: &[f32], ch: usize) -> Vec<f32> {
        let _p = crate::prof::scope(crate::prof::Stage::Heads);
        let va = self.heads.audio_vocab;
        let h = self.heads.hidden;
        let ch_base = ch * va * h;
        let mut logits = vec![0.0f32; va];
        crate::fast_f32::gemv(
            &self.heads.audio_emb[ch_base..ch_base + va * h],
            &vec[..h],
            &mut logits,
        );
        logits
    }

    #[inline]
    fn argmax_text_head(&self, vec: &[f32]) -> i64 {
        let _p = crate::prof::scope(crate::prof::Stage::Heads);
        let vt = self.heads.text_vocab;
        let h = self.heads.hidden;
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for tok in 0..vt {
            let row = &self.heads.text_emb[tok * h..(tok + 1) * h];
            let sum = crate::fast_f32::dot(&vec[..h], row);
            if sum > best_val {
                best_val = sum;
                best_id = tok;
            }
        }
        best_id as i64
    }

    fn acoustic_frame(
        &mut self,
        h_cond: &[f32],
        params: &SynthParams,
        hist: &mut Option<RepetitionHistory>,
        rng: &mut StdRng,
    ) -> Result<(Vec<i64>, bool), String> {
        let h = self.cfg.hidden;
        let sgs_idx = (self.cfg.sgs as usize).min(self.heads.text_vocab - 1);
        let mut tok = Vec::with_capacity(2 * h);
        tok.extend_from_slice(h_cond);
        tok.extend_from_slice(&self.heads.text_emb[sgs_idx * h..(sgs_idx + 1) * h]);

        if matches!(self.core, EngineCore::CandleTurbo { .. }) {
            let mut ac_cache: AcousticKvCache = match &self.core {
                EngineCore::CandleTurbo { model, .. } => model.new_acoustic_cache(),
                _ => unreachable!(),
            };
            let hid0 = match &self.core {
                EngineCore::CandleTurbo { model, .. } => {
                    model.acoustic_forward(&tok, &[0, 1], &mut ac_cache)?
                }
                _ => unreachable!(),
            };
            let slot0 = &hid0[..h];
            let hidden1 = &hid0[h..2 * h];

            let mut codes = Vec::with_capacity(self.cfg.n_vq);
            {
                let logits0 = self.matvec_audio_head(hidden1, 0);
                let c0 = Self::sample_logits(
                    &logits0,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    params.repetition_penalty,
                    hist.as_ref(),
                    0,
                    rng,
                );
                if let Some(hr) = hist.as_mut() {
                    hr.add(0, c0);
                }
                codes.push(c0);
            }

            let va = self.heads.audio_vocab;
            for ch in 1..self.cfg.n_vq {
                let prev_code = (codes[ch - 1].max(0) as usize).min(va - 1);
                let base = ((ch - 1) * va + prev_code) * h;
                let emb = &self.heads.audio_emb[base..base + h];
                let vec_h = match &self.core {
                    EngineCore::CandleTurbo { model, .. } => {
                        model.acoustic_forward(emb, &[(ch + 1) as u32], &mut ac_cache)?
                    }
                    _ => unreachable!(),
                };
                let logits = self.matvec_audio_head(&vec_h[..h], ch);
                let c = Self::sample_logits(
                    &logits,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    params.repetition_penalty,
                    hist.as_ref(),
                    ch,
                    rng,
                );
                if let Some(hr) = hist.as_mut() {
                    hr.add(ch, c);
                }
                codes.push(c);
            }
            let eos = self.argmax_text_head(slot0) == self.cfg.eos_speech;
            return Ok((codes, eos));
        }

        let t_tok = Tensor::from_array(([1usize, 2, h], tok))
            .map_err(|e| format!("Tensor token_emb lỗi: {e}"))?;
        let t_pos = Tensor::from_array(([1usize, 2], vec![0i64, 1i64]))
            .map_err(|e| format!("Tensor position_ids lỗi: {e}"))?;

        let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::with_capacity(2 + 2 * self.cfg.local_layers);
        inputs.push(("token_emb".to_string(), SessionInputValue::from(t_tok)));
        inputs.push(("position_ids".to_string(), SessionInputValue::from(t_pos)));
        for i in 0..self.cfg.local_layers {
            let ek = Tensor::from_array((
                [1usize, self.cfg.local_heads, 0, self.cfg.local_head_dim],
                Vec::<f32>::new(),
            ))
            .map_err(|e| format!("Empty acoustic past_k lỗi: {e}"))?;
            let ev = Tensor::from_array((
                [1usize, self.cfg.local_heads, 0, self.cfg.local_head_dim],
                Vec::<f32>::new(),
            ))
            .map_err(|e| format!("Empty acoustic past_v lỗi: {e}"))?;
            inputs.push((format!("past_k_{i}"), SessionInputValue::from(ek)));
            inputs.push((format!("past_v_{i}"), SessionInputValue::from(ev)));
        }

        let mut out = match &mut self.core {
            EngineCore::OnnxTurbo { sess_ac, .. } => sess_ac
                .run(inputs)
                .map_err(|e| format!("Lỗi chạy vieneu_acoustic_cached step 0: {e}"))?,
            _ => return Err("acoustic_frame chỉ dùng cho v3-Turbo.".to_string()),
        };
        let (slot0, hidden1) = {
            let (_, hid) = out["hidden"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc hidden acoustic 0: {e}"))?;
            (hid[..h].to_vec(), hid[h..2 * h].to_vec())
        };
        let mut pk: Vec<DynValue> = Vec::with_capacity(self.cfg.local_layers);
        let mut pv: Vec<DynValue> = Vec::with_capacity(self.cfg.local_layers);
        for i in 0..self.cfg.local_layers {
            pk.push(
                out.remove(format!("present_k_{i}"))
                    .ok_or_else(|| format!("Thiếu present_k_{i} từ acoustic"))?,
            );
            pv.push(
                out.remove(format!("present_v_{i}"))
                    .ok_or_else(|| format!("Thiếu present_v_{i} từ acoustic"))?,
            );
        }
        drop(out);

        let mut codes = Vec::with_capacity(self.cfg.n_vq);
        {
            let logits0 = self.matvec_audio_head(&hidden1, 0);
            let c0 = Self::sample_logits(
                &logits0,
                params.temperature,
                params.top_k,
                params.top_p,
                params.repetition_penalty,
                hist.as_ref(),
                0,
                rng,
            );
            if let Some(hr) = hist.as_mut() {
                hr.add(0, c0);
            }
            codes.push(c0);
        }

        let va = self.heads.audio_vocab;
        for ch in 1..self.cfg.n_vq {
            let prev_code = (codes[ch - 1].max(0) as usize).min(va - 1);
            let base = ((ch - 1) * va + prev_code) * h;
            let emb = self.heads.audio_emb[base..base + h].to_vec();
            let t_emb = Tensor::from_array(([1usize, 1, h], emb))
                .map_err(|e| format!("Tensor acoustic step {ch} lỗi: {e}"))?;
            let t_pos = Tensor::from_array(([1usize, 1], vec![(ch + 1) as i64]))
                .map_err(|e| format!("Tensor pos acoustic {ch} lỗi: {e}"))?;

            let mut step_inputs: Vec<(String, SessionInputValue<'_>)> =
                Vec::with_capacity(2 + 2 * self.cfg.local_layers);
            step_inputs.push(("token_emb".to_string(), SessionInputValue::from(t_emb)));
            step_inputs.push(("position_ids".to_string(), SessionInputValue::from(t_pos)));
            for i in 0..self.cfg.local_layers {
                step_inputs.push((format!("past_k_{i}"), SessionInputValue::from(&pk[i])));
                step_inputs.push((format!("past_v_{i}"), SessionInputValue::from(&pv[i])));
            }
            let mut step_out = match &mut self.core {
                EngineCore::OnnxTurbo { sess_ac, .. } => sess_ac
                    .run(step_inputs)
                    .map_err(|e| format!("Lỗi chạy vieneu_acoustic_cached ch={ch}: {e}"))?,
                _ => unreachable!(),
            };
            let vec_h = {
                let (_, hid) = step_out["hidden"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Lỗi đọc hidden acoustic {ch}: {e}"))?;
                hid[..h].to_vec()
            };
            let mut next_pk = Vec::with_capacity(self.cfg.local_layers);
            let mut next_pv = Vec::with_capacity(self.cfg.local_layers);
            for i in 0..self.cfg.local_layers {
                next_pk.push(
                    step_out
                        .remove(format!("present_k_{i}"))
                        .ok_or_else(|| format!("Thiếu present_k_{i}"))?,
                );
                next_pv.push(
                    step_out
                        .remove(format!("present_v_{i}"))
                        .ok_or_else(|| format!("Thiếu present_v_{i}"))?,
                );
            }
            drop(step_out);
            pk = next_pk;
            pv = next_pv;

            let logits = self.matvec_audio_head(&vec_h, ch);
            let c = Self::sample_logits(
                &logits,
                params.temperature,
                params.top_k,
                params.top_p,
                params.repetition_penalty,
                hist.as_ref(),
                ch,
                rng,
            );
            if let Some(hr) = hist.as_mut() {
                hr.add(ch, c);
            }
            codes.push(c);
        }

        let eos = self.argmax_text_head(&slot0) == self.cfg.eos_speech;
        Ok((codes, eos))
    }

    // ── Codec Decode (Full & Streaming) & Reference Enrollment ──────────────

    fn decode_codes_full(&mut self, frames: &[Vec<i64>]) -> Result<Vec<f32>, String> {
        let t = frames.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        // ONNX: decode through the streaming codec in fixed windows, as Python vieneu
        // 3.8.7 does (#241). It is bit-exact to `decode_full`, but `decode_full`'s memory
        // grows much faster than the audio and ONNX Runtime keeps it after the call
        // (30 s of audio: 9.4 GB vs 1.45 GB, and slower).
        let onnx_streaming = matches!(
            &self.core,
            EngineCore::OnnxTurbo {
                sess_codec_step: Some(_),
                codec_stream_spec: Some(_),
                ..
            }
        );
        if onnx_streaming {
            let mut state = self.init_stream_codec_state()?;
            let mut wav = Vec::new();
            for window in frames.chunks(ONNX_DECODE_WINDOW_FRAMES) {
                wav.extend(self.decode_codes_stream_step(window, &mut state)?);
            }
            return Ok(wav);
        }
        let root = self.root.clone();
        let codec_dir = self.codec_dir.clone();
        let want_cuda = self.want_cuda;
        let threads = self.threads;
        match &mut self.core {
            EngineCore::CandleTurbo { codec, .. } => {
                let _p = crate::prof::scope(crate::prof::Stage::Codec);
                codec.decode_full(frames)
            }
            EngineCore::OnnxTurbo { sess_codec_dec, .. } => {
                if sess_codec_dec.is_none() {
                    *sess_codec_dec = Some(build_voice_ort_session(
                        &root,
                        &codec_dir.join("moss_audio_tokenizer_decode_full.onnx"),
                        want_cuda,
                        threads,
                    )?);
                }
                let sess_codec_dec = sess_codec_dec.as_mut().unwrap();
                let n_vq = self.cfg.n_vq;
                let mut flat = Vec::with_capacity(t * n_vq);
                for row in frames {
                    for ch in 0..n_vq {
                        flat.push(row[ch] as i32);
                    }
                }
                let t_codes = Tensor::from_array(([1usize, t, n_vq], flat))
                    .map_err(|e| format!("Tensor audio_codes lỗi: {e}"))?;
                let t_lens = Tensor::from_array(([1usize], vec![t as i32]))
                    .map_err(|e| format!("Tensor audio_code_lengths lỗi: {e}"))?;
                let inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
                    ("audio_codes", SessionInputValue::from(t_codes)),
                    ("audio_code_lengths", SessionInputValue::from(t_lens)),
                ];
                let outputs = sess_codec_dec
                    .run(inputs)
                    .map_err(|e| format!("Lỗi chạy moss_audio_tokenizer_decode_full.onnx: {e}"))?;
                let (shape, audio) = outputs["audio"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Lỗi đọc audio từ codec full: {e}"))?;
                let (_, lengths) = outputs["audio_lengths"]
                    .try_extract_tensor::<i32>()
                    .map_err(|e| format!("Lỗi đọc audio_lengths từ codec full: {e}"))?;
                let valid_len = lengths.first().copied().unwrap_or(0).max(0) as usize;
                Ok(mix_codec_stereo_to_mono(&shape, audio, valid_len))
            }
            EngineCore::OnnxNano { .. } => {
                Err("decode_codes_full chỉ dùng cho v3-Turbo.".to_string())
            }
        }
    }

    fn init_stream_codec_state(&self) -> Result<HashMap<String, DynValue>, String> {
        let spec = match &self.core {
            EngineCore::OnnxTurbo {
                codec_stream_spec: Some(spec),
                ..
            } => spec,
            _ => return Err("Thiếu cấu hình streaming_decode.".to_string()),
        };
        let mut state: HashMap<String, DynValue> = HashMap::new();
        for t in &spec.transformer_offsets {
            let n: usize = t.shape.iter().product();
            let val = Tensor::from_array((t.shape.clone(), vec![0i32; n]))
                .map_err(|e| format!("Init transformer_offset lỗi: {e}"))?;
            state.insert(t.input_name.clone(), val.into_dyn());
        }
        for a in &spec.attention_caches {
            let n_off: usize = a.offset_shape.iter().product();
            let v_off = Tensor::from_array((a.offset_shape.clone(), vec![0i32; n_off]))
                .map_err(|e| format!("Init attn_offset lỗi: {e}"))?;
            state.insert(a.offset_input_name.clone(), v_off.into_dyn());

            let n_kv: usize = a.cache_shape.iter().product();
            let v_k = Tensor::from_array((a.cache_shape.clone(), vec![0.0f32; n_kv]))
                .map_err(|e| format!("Init attn_cached_keys lỗi: {e}"))?;
            let v_v = Tensor::from_array((a.cache_shape.clone(), vec![0.0f32; n_kv]))
                .map_err(|e| format!("Init attn_cached_values lỗi: {e}"))?;
            state.insert(a.cached_keys_input_name.clone(), v_k.into_dyn());
            state.insert(a.cached_values_input_name.clone(), v_v.into_dyn());

            // CRITICAL: cached_positions MUST initialize to -1 (empty slot sentinel)
            let n_pos: usize = a.positions_shape.iter().product();
            let v_pos = Tensor::from_array((a.positions_shape.clone(), vec![-1i32; n_pos]))
                .map_err(|e| format!("Init attn_cached_positions lỗi: {e}"))?;
            state.insert(a.cached_positions_input_name.clone(), v_pos.into_dyn());
        }
        Ok(state)
    }

    fn decode_codes_stream_step(
        &mut self,
        frames: &[Vec<i64>],
        state: &mut HashMap<String, DynValue>,
    ) -> Result<Vec<f32>, String> {
        let t = frames.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        let n_vq = self.cfg.n_vq;
        let mut flat = Vec::with_capacity(t * n_vq);
        for row in frames {
            for ch in 0..n_vq {
                flat.push(row[ch] as i32);
            }
        }
        let t_codes = Tensor::from_array(([1usize, t, n_vq], flat))
            .map_err(|e| format!("Tensor stream audio_codes lỗi: {e}"))?;
        let t_lens = Tensor::from_array(([1usize], vec![t as i32]))
            .map_err(|e| format!("Tensor stream audio_code_lengths lỗi: {e}"))?;

        let (sess, spec) = match &mut self.core {
            EngineCore::OnnxTurbo {
                sess_codec_step: Some(sess),
                codec_stream_spec: Some(spec),
                ..
            } => (sess, spec),
            _ => return Err("Streaming codec ONNX không khả dụng.".to_string()),
        };

        let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::with_capacity(2 + state.len());
        inputs.push(("audio_codes".to_string(), SessionInputValue::from(t_codes)));
        inputs.push((
            "audio_code_lengths".to_string(),
            SessionInputValue::from(t_lens),
        ));
        for (k, v) in state.iter() {
            inputs.push((k.clone(), SessionInputValue::from(v)));
        }

        let mut outputs = sess
            .run(inputs)
            .map_err(|e| format!("Lỗi chạy moss_audio_tokenizer_decode_step.onnx: {e}"))?;
        let mono = {
            let (shape, audio) = outputs["audio"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc audio từ codec step: {e}"))?;
            let (_, lengths) = outputs["audio_lengths"]
                .try_extract_tensor::<i32>()
                .map_err(|e| format!("Lỗi đọc audio_lengths từ codec step: {e}"))?;
            let valid_len = lengths.first().copied().unwrap_or(0).max(0) as usize;
            mix_codec_stereo_to_mono(&shape, audio, valid_len)
        };

        let mut next_state: HashMap<String, DynValue> = HashMap::with_capacity(state.len());
        for tspec in &spec.transformer_offsets {
            let v = outputs
                .remove(&tspec.output_name)
                .ok_or_else(|| format!("Thiếu {}", tspec.output_name))?;
            next_state.insert(tspec.input_name.clone(), v);
        }
        for aspec in &spec.attention_caches {
            next_state.insert(
                aspec.offset_input_name.clone(),
                outputs
                    .remove(&aspec.offset_output_name)
                    .ok_or_else(|| format!("Thiếu {}", aspec.offset_output_name))?,
            );
            next_state.insert(
                aspec.cached_keys_input_name.clone(),
                outputs
                    .remove(&aspec.cached_keys_output_name)
                    .ok_or_else(|| format!("Thiếu {}", aspec.cached_keys_output_name))?,
            );
            next_state.insert(
                aspec.cached_values_input_name.clone(),
                outputs
                    .remove(&aspec.cached_values_output_name)
                    .ok_or_else(|| format!("Thiếu {}", aspec.cached_values_output_name))?,
            );
            next_state.insert(
                aspec.cached_positions_input_name.clone(),
                outputs
                    .remove(&aspec.cached_positions_output_name)
                    .ok_or_else(|| format!("Thiếu {}", aspec.cached_positions_output_name))?,
            );
        }
        drop(outputs);
        *state = next_state;
        Ok(mono)
    }

    fn find_auxiliary_onnx(&self, filename: &str) -> Option<PathBuf> {
        let candidates = [
            self.checkpoint_dir.join(filename),
            self.checkpoint_dir
                .parent()
                .map(|p| p.join(filename))
                .unwrap_or_default(),
            default_base_checkpoint_dir(&self.root).join(filename),
            default_enhanced_checkpoint_dir(&self.root).join(filename),
            default_nano_checkpoint_dir(&self.root).join(filename),
            self.root.join("models").join(filename),
        ];
        candidates.into_iter().find(|p| !p.as_os_str().is_empty() && p.is_file())
    }

    fn ensure_denoiser(&mut self) -> Result<&mut OnnxDenoiser, String> {
        if self.denoiser.is_none() {
            let Some(path) = self.find_auxiliary_onnx("denoiser.onnx") else {
                return Err(
                    "Thiếu model denoiser.onnx cho nhân bản giọng nói (hãy chạy: vieneu download --with-clone, hoặc truyền --no-denoise)."
                        .to_string(),
                );
            };
            self.denoiser = Some(OnnxDenoiser::load(&self.root, &path, self.threads)?);
        }
        Ok(self.denoiser.as_mut().unwrap())
    }

    fn ensure_speaker_encoder(&mut self) -> Result<&mut OnnxSpeakerEncoder, String> {
        if self.speaker_encoder.is_none() {
            let Some(path) = self.find_auxiliary_onnx(&self.cfg.speaker_encoder_filename) else {
                return Err(
                    "Tính năng nhân bản giọng mẫu mới (clone) & chấm điểm SECS cần `speaker_encoder.onnx` + ONNX Runtime. Hãy chạy: vieneu download --with-clone"
                        .to_string(),
                );
            };
            if resolve_onnxruntime_lib(&self.root).is_none() {
                return Err(
                    "Tính năng nhân bản giọng mẫu mới (clone) cần thư viện ONNX Runtime (cho speaker_encoder.onnx). Hãy chạy: vieneu download --with-clone"
                        .to_string(),
                );
            }
            self.speaker_encoder = Some(OnnxSpeakerEncoder::load(&self.root, &path, self.threads)?);
        }
        Ok(self.speaker_encoder.as_mut().unwrap())
    }

    fn encode_ref_wav(&mut self, wav: &[f32], sr: u32) -> Result<Vec<Vec<i64>>, String> {
        let wav_48k = resample_sinc_mono(wav, sr, VOICE_SAMPLE_RATE);
        let padded = pad_to_codec_frame(&wav_48k, VOICE_SAMPLE_RATE);
        let n_frames = padded.len() / CODEC_SAMPLES_PER_FRAME;
        if n_frames == 0 {
            return Err("Âm thanh tham chiếu quá ngắn để mã hóa codec.".to_string());
        }
        if let EngineCore::CandleTurbo { codec, .. } = &self.core {
            let codes = codec.encode_wav_48k(&padded)?;
            return Ok(strip_encoder_pad_frame(codes));
        }

        let root = self.root.clone();
        let codec_dir = self.codec_dir.clone();
        let want_cuda = self.want_cuda;
        let threads = self.threads;
        let sess = match &mut self.core {
            EngineCore::OnnxTurbo { sess_codec_enc, .. } => {
                if sess_codec_enc.is_none() {
                    let enc_path = codec_dir.join("moss_audio_tokenizer_encode.onnx");
                    if !enc_path.is_file() {
                        return Err("Thiếu moss_audio_tokenizer_encode.onnx.".to_string());
                    }
                    *sess_codec_enc =
                        Some(build_voice_ort_session(&root, &enc_path, want_cuda, threads)?);
                }
                sess_codec_enc.as_mut().unwrap()
            }
            _ => return Err("encode_ref_wav chỉ dùng cho v3-Turbo.".to_string()),
        };
        let n = padded.len();
        let mut stereo = Vec::with_capacity(2 * n);
        stereo.extend_from_slice(&padded);
        stereo.extend_from_slice(&padded);
        let t_wav = Tensor::from_array(([1usize, 2, n], stereo))
            .map_err(|e| format!("Tensor codec encode waveform lỗi: {e}"))?;
        let t_len = Tensor::from_array(([1usize], vec![n as i32]))
            .map_err(|e| format!("Tensor codec encode input_lengths lỗi: {e}"))?;
        let inputs: Vec<(&str, SessionInputValue<'_>)> = vec![
            ("waveform", SessionInputValue::from(t_wav)),
            ("input_lengths", SessionInputValue::from(t_len)),
        ];
        let outputs = sess
            .run(inputs)
            .map_err(|e| format!("Lỗi chạy moss_audio_tokenizer_encode.onnx: {e}"))?;
        let (shape, raw_codes) = outputs["audio_codes"]
            .try_extract_tensor::<i32>()
            .map_err(|e| format!("Lỗi đọc audio_codes từ codec encode: {e}"))?;
        if shape.len() != 3 {
            return Err(format!("Shape audio_codes không hợp lệ: {shape:?}"));
        }
        let out_t = (shape[1] as usize).min(n_frames);
        let n_vq = shape[2] as usize;
        let mut codes = Vec::with_capacity(out_t);
        for t in 0..out_t {
            let mut row = Vec::with_capacity(n_vq);
            for ch in 0..n_vq {
                row.push(raw_codes[t * n_vq + ch] as i64);
            }
            codes.push(row);
        }
        // Extra safety: also strip trailing 455 if present
        Ok(strip_encoder_pad_frame(codes))
    }

    pub fn prepare_reference(
        &mut self,
        ref_audio_path: &Path,
        scope: Option<&str>,
        denoise: bool,
        use_ref_codes: bool,
    ) -> Result<(Vec<f32>, Option<Vec<Vec<i64>>>), String> {
        let bytes = std::fs::read(ref_audio_path)
            .map_err(|e| format!("Không đọc được tệp giọng mẫu: {e}"))?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let digest = hex::encode(hasher.finalize());
        let cache_key = format!(
            "{}:{}:{}:{}:{}",
            self.backend_label,
            scope.unwrap_or("_"),
            digest,
            denoise,
            use_ref_codes
        );
        if let Some((emb, codes, raw_emb)) = self.ref_cache.get(&cache_key) {
            let out = (emb.clone(), codes.clone());
            self.last_raw_ref_emb = Some(raw_emb.clone());
            return Ok(out);
        }

        let (raw_orig_wav, raw_orig_sr) = read_wav_any_mono_f32(&self.root, ref_audio_path)?;
        let raw_ref_emb = self
            .ensure_speaker_encoder()?
            .embed(&raw_orig_wav, raw_orig_sr)?;
        // Official VieNeu edge-only silence trim (`top_db = 30`, max 8s), preserving
        // natural internal breath pauses and original dynamic contour for MOSS codec.
        let mut wav = preclean_reference_audio(&raw_orig_wav, raw_orig_sr);
        let mut sr = raw_orig_sr;

        let speaker_emb = if denoise {
            // Strip genuine background music via Native Demucs only if AudioSet detects BGM.
            let wav_16k = resample_sinc_mono(&wav, sr, 16_000);
            if let Some(music_prob) = detect_music_prob_16k_sync(&self.root, &wav_16k) {
                if music_prob >= 0.25 {
                    let wav_44k = resample_sinc_mono(&wav, sr, 44_100);
                    if let Ok(vocals_44k) =
                        separate_short_mono_vocals_sync(&self.root, &wav_44k, false)
                    {
                        let v_rms = (vocals_44k
                            .iter()
                            .map(|&x| (x as f64) * (x as f64))
                            .sum::<f64>()
                            / vocals_44k.len().max(1) as f64)
                            .sqrt();
                        if v_rms > 0.003 {
                            wav = preclean_reference_audio(&vocals_44k, 44_100);
                            sr = 44_100;
                        }
                    }
                }
            }
            let emb_raw = self.ensure_speaker_encoder()?.embed(&wav, sr)?;
            let den_wav = self.ensure_denoiser()?.denoise(&wav, sr)?;
            let den_sr = OnnxDenoiser::WAV_RATE;
            let emb_den = self.ensure_speaker_encoder()?.embed(&den_wav, den_sr)?;
            match decide_adaptive_denoise(&emb_raw, &emb_den).0 {
                AdaptiveDenoiseAction::Accept => {
                    wav = den_wav;
                    sr = den_sr;
                    emb_den
                }
                AdaptiveDenoiseAction::Blend => {
                    let clean_at_den = resample_sinc_mono(&wav, sr, den_sr);
                    let n = clean_at_den.len().min(den_wav.len());
                    let mut blended = Vec::with_capacity(n);
                    for i in 0..n {
                        blended.push(0.5 * clean_at_den[i] + 0.5 * den_wav[i]);
                    }
                    wav = blended;
                    sr = den_sr;
                    self.ensure_speaker_encoder()?.embed(&wav, sr)?
                }
                AdaptiveDenoiseAction::Bypass => emb_raw,
            }
        } else {
            self.ensure_speaker_encoder()?.embed(&wav, sr)?
        };
        let ref_codes = if use_ref_codes {
            Some(self.encode_ref_wav(&wav, sr)?)
        } else {
            None
        };

        let result = (speaker_emb.clone(), ref_codes.clone());
        self.last_raw_ref_emb = Some(raw_ref_emb.clone());
        self.ref_cache
            .insert(cache_key.clone(), (speaker_emb, ref_codes, raw_ref_emb));
        self.ref_cache_order.push_back(cache_key);
        while self.ref_cache_order.len() > 16 {
            if let Some(old_k) = self.ref_cache_order.pop_front() {
                self.ref_cache.remove(&old_k);
            }
        }
        Ok(result)
    }

    // ── Autoregressive Single-Chunk Generation ───────────────────────────────

    fn generate_chunk_frames(
        &mut self,
        prompt_embeds: &[f32],
        t_prompt: usize,
        anchor: Option<&[f32]>,
        max_new_frames: usize,
        params: &SynthParams,
        rng: &mut StdRng,
    ) -> Result<Vec<Vec<i64>>, String> {
        let h = self.cfg.hidden;
        let l = self.cfg.num_layers;

        if matches!(self.core, EngineCore::CandleTurbo { .. }) {
            let mut sem_cache: SemanticKvCache = match &self.core {
                EngineCore::CandleTurbo { model, .. } => model.new_semantic_cache(),
                _ => unreachable!(),
            };
            let mut h_cur = match &self.core {
                EngineCore::CandleTurbo { model, .. } => {
                    model.semantic_forward_last(prompt_embeds, t_prompt, &mut sem_cache)?
                }
                _ => unreachable!(),
            };
            let mut hist = if (params.repetition_penalty - 1.0).abs() > 1e-6 {
                Some(RepetitionHistory::new(self.cfg.n_vq, params.repetition_window))
            } else {
                None
            };
            let mut frames = Vec::new();
            for _ in 0..max_new_frames {
                let (codes, eos) = self.acoustic_frame(&h_cur, params, &mut hist, rng)?;
                frames.push(codes.clone());
                if eos {
                    break;
                }
                let mut row = Vec::with_capacity(self.cfg.n_vq + 1);
                row.push(self.cfg.sgs);
                row.extend_from_slice(&codes);
                let se = self.embed_rows(&[row], anchor);
                h_cur = match &self.core {
                    EngineCore::CandleTurbo { model, .. } => {
                        model.semantic_forward_last(&se, 1, &mut sem_cache)?
                    }
                    _ => unreachable!(),
                };
            }
            return Ok(frames);
        }

        let t_pre = Tensor::from_array(([1usize, t_prompt, h], prompt_embeds.to_vec()))
            .map_err(|e| format!("Tensor prefill inputs_embeds lỗi: {e}"))?;
        let mut pre_out = match &mut self.core {
            EngineCore::OnnxTurbo { sess_pre, .. } => sess_pre
                .run(vec![("inputs_embeds", SessionInputValue::from(t_pre))])
                .map_err(|e| format!("Lỗi chạy vieneu_prefill.onnx: {e}"))?,
            _ => return Err("generate_chunk_frames chỉ dùng cho v3-Turbo.".to_string()),
        };
        let mut h_cur = {
            let (_, hid) = pre_out["hidden"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Lỗi đọc hidden prefill: {e}"))?;
            hid[(t_prompt - 1) * h..t_prompt * h].to_vec()
        };
        let mut past_k: Vec<DynValue> = Vec::with_capacity(l);
        let mut past_v: Vec<DynValue> = Vec::with_capacity(l);
        for i in 0..l {
            past_k.push(
                pre_out
                    .remove(format!("present_k_{i}"))
                    .ok_or_else(|| format!("Thiếu present_k_{i} prefill"))?,
            );
            past_v.push(
                pre_out
                    .remove(format!("present_v_{i}"))
                    .ok_or_else(|| format!("Thiếu present_v_{i} prefill"))?,
            );
        }
        drop(pre_out);

        let mut hist = if (params.repetition_penalty - 1.0).abs() > 1e-6 {
            Some(RepetitionHistory::new(self.cfg.n_vq, params.repetition_window))
        } else {
            None
        };
        let mut frames = Vec::new();
        for t in 0..max_new_frames {
            let (codes, eos) = self.acoustic_frame(&h_cur, params, &mut hist, rng)?;
            frames.push(codes.clone());
            if eos {
                break;
            }
            let mut row = Vec::with_capacity(self.cfg.n_vq + 1);
            row.push(self.cfg.sgs);
            row.extend_from_slice(&codes);
            let se = self.embed_rows(&[row], anchor);
            let t_se = Tensor::from_array(([1usize, 1, h], se))
                .map_err(|e| format!("Tensor decode inputs_embeds lỗi: {e}"))?;
            let t_pos = Tensor::from_array(([1usize, 1], vec![(t_prompt + t) as i64]))
                .map_err(|e| format!("Tensor decode position_ids lỗi: {e}"))?;
            let mut feed: Vec<(String, SessionInputValue<'_>)> = Vec::with_capacity(2 + 2 * l);
            feed.push(("inputs_embeds".to_string(), SessionInputValue::from(t_se)));
            feed.push(("position_ids".to_string(), SessionInputValue::from(t_pos)));
            for i in 0..l {
                feed.push((format!("past_k_{i}"), SessionInputValue::from(&past_k[i])));
                feed.push((format!("past_v_{i}"), SessionInputValue::from(&past_v[i])));
            }
            let mut dec_out = match &mut self.core {
                EngineCore::OnnxTurbo { sess_dec, .. } => sess_dec
                    .run(feed)
                    .map_err(|e| format!("Lỗi chạy vieneu_decode_step t={t}: {e}"))?,
                _ => unreachable!(),
            };
            h_cur = {
                let (_, hid) = dec_out["hidden"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Lỗi đọc hidden decode t={t}: {e}"))?;
                hid[..h].to_vec()
            };
            let mut next_k = Vec::with_capacity(l);
            let mut next_v = Vec::with_capacity(l);
            for i in 0..l {
                next_k.push(
                    dec_out
                        .remove(format!("present_k_{i}"))
                        .ok_or_else(|| format!("Thiếu present_k_{i} decode"))?,
                );
                next_v.push(
                    dec_out
                        .remove(format!("present_v_{i}"))
                        .ok_or_else(|| format!("Thiếu present_v_{i} decode"))?,
                );
            }
            drop(dec_out);
            past_k = next_k;
            past_v = next_v;
        }
        Ok(frames)
    }

    fn infer_phoneme_chunk(
        &mut self,
        phonemes: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        params: &SynthParams,
        is_cloning: bool,
        rng: &mut StdRng,
    ) -> Result<Vec<f32>, String> {
        let cap = if params.frame_cap {
            params.max_new_frames.min(max_expected_frames(phonemes))
        } else {
            params.max_new_frames
        };
        let eff_ref = if params.use_ref_codes { ref_codes } else { None };
        let anchor = self.speaker_anchor(speaker_emb)?;
        let rows = self.build_rows(phonemes, eff_ref);
        let t_prompt = rows.len();
        let prompt_embeds = self.embed_rows(&rows, anchor.as_deref());

        let frames = self.generate_chunk_frames(
            &prompt_embeds,
            t_prompt,
            anchor.as_deref(),
            cap,
            params,
            rng,
        )?;
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut best_wav = self.decode_codes_full(&frames)?;
        let mut best_eval = babble_suspect(&best_wav, VOICE_SAMPLE_RATE, phonemes, cap, frames.len());
        if params.babble_retries > 0 && params.frame_cap {
            let mut tries = 0usize;
            while best_eval.suspect && tries < params.babble_retries {
                let f2 = self.generate_chunk_frames(
                    &prompt_embeds,
                    t_prompt,
                    anchor.as_deref(),
                    cap,
                    params,
                    rng,
                )?;
                tries += 1;
                if f2.is_empty() {
                    continue;
                }
                let w2 = self.decode_codes_full(&f2)?;
                let cand = babble_suspect(&w2, VOICE_SAMPLE_RATE, phonemes, cap, f2.len());
                if babble_prefer(cand, best_eval) {
                    best_wav = w2;
                    best_eval = cand;
                }
            }
        }
        // Best-of-4 SECS speaker-similarity reranking at natural temperature scored directly
        // against the original reference speaker embedding (`raw_ref_emb`).
        if is_cloning && cap <= 240 && !best_eval.suspect {
            let target_emb: Vec<f32> = self
                .last_raw_ref_emb
                .clone()
                .unwrap_or_else(|| speaker_emb.to_vec());
            let mut best_sim = self
                .ensure_speaker_encoder()
                .ok()
                .and_then(|enc| enc.embed(&best_wav, VOICE_SAMPLE_RATE).ok())
                .map(|e| cosine_similarity(&target_emb, &e))
                .unwrap_or(-1.0);
            for _ in 0..3 {
                if let Ok(f_alt) = self.generate_chunk_frames(
                    &prompt_embeds,
                    t_prompt,
                    anchor.as_deref(),
                    cap,
                    params,
                    rng,
                ) {
                    if f_alt.is_empty() {
                        continue;
                    }
                    if let Ok(w_alt) = self.decode_codes_full(&f_alt) {
                        let alt_eval =
                            babble_suspect(&w_alt, VOICE_SAMPLE_RATE, phonemes, cap, f_alt.len());
                        if !alt_eval.suspect {
                            if let Ok(enc) = self.ensure_speaker_encoder() {
                                if let Ok(e_alt) = enc.embed(&w_alt, VOICE_SAMPLE_RATE) {
                                    let s_alt = cosine_similarity(&target_emb, &e_alt);
                                    if s_alt > best_sim {
                                        best_sim = s_alt;
                                        best_wav = w_alt;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(best_wav)
    }

    fn resolve_nano_style_fallback(&self, speaker_emb: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        for preset in self.presets.values() {
            if preset.speaker_emb == speaker_emb {
                if let Some(ref st) = preset.nano_style {
                    return Ok(st.clone());
                }
            }
        }
        if let Some(def_name) = self.default_voice.as_deref() {
            if let Some(preset) = self.presets.get(def_name) {
                if let Some(ref st) = preset.nano_style {
                    return Ok(st.clone());
                }
            }
        }
        for preset in self.presets.values() {
            if let Some(ref st) = preset.nano_style {
                return Ok(st.clone());
            }
        }
        Err("Không tìm thấy style token [50, 256] cho giọng v3-Nano.".to_string())
    }

    /// Synthesizes full Vietnamese/bilingual text into a single mono `Vec<f32>`
    /// at [`VieNeuEngine::sample_rate()`] (`48,000 Hz` for Turbo, `24,000 Hz` for Nano).
    pub fn infer_text(
        &mut self,
        text: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        params: &SynthParams,
        is_cloning: bool,
        rng: &mut StdRng,
    ) -> Result<Vec<f32>, String> {
        self.infer_text_with_voice(text, speaker_emb, ref_codes, None, params, is_cloning, rng)
    }

    /// Synthesizes full text accepting both v3-Turbo `ref_codes` and v3-Nano `nano_style`.
    pub fn infer_text_with_voice(
        &mut self,
        text: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        nano_style: Option<&[Vec<f32>]>,
        params: &SynthParams,
        is_cloning: bool,
        rng: &mut StdRng,
    ) -> Result<Vec<f32>, String> {
        let (chunks, gaps) =
            normalize_to_chunks_v3_with_gaps(&self.g2p, text, params.max_chars, 20);
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let sr = self.sample_rate;
        if matches!(self.core, EngineCore::OnnxNano { .. }) {
            let owned_style = match nano_style {
                Some(s) => s.to_vec(),
                None => self.resolve_nano_style_fallback(speaker_emb)?,
            };
            let mut wavs = Vec::with_capacity(chunks.len());
            for chunk in &chunks {
                let ph = phonemize_text_with_emotions(&self.g2p, chunk);
                let w = match &mut self.core {
                    EngineCore::OnnxNano { nano } => nano.infer_chunk(
                        &ph,
                        speaker_emb,
                        &owned_style,
                        params.nano_steps,
                        params.nano_cfg,
                        params.nano_sway,
                        params.nano_speed,
                        rng,
                    )?,
                    _ => unreachable!(),
                };
                wavs.push(w);
            }
            return Ok(join_audio_chunks(&wavs, sr, &gaps));
        }

        let mut wavs = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let ph = phonemize_text_with_emotions(&self.g2p, chunk);
            let w =
                self.infer_phoneme_chunk(&ph, speaker_emb, ref_codes, params, is_cloning, rng)?;
            wavs.push(w);
        }
        Ok(join_audio_chunks(&wavs, sr, &gaps))
    }

    /// Synthesizes pre-computed IPA phonemes directly (bypassing built-in G2P),
    /// enabling external pedagogical phoneme steering (e.g. SGK `/ʒ/` Token 322).
    pub fn infer_phonemes_with_voice(
        &mut self,
        phonemes: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        nano_style: Option<&[Vec<f32>]>,
        params: &SynthParams,
        is_cloning: bool,
        rng: &mut StdRng,
    ) -> Result<Vec<f32>, String> {
        let ph = phonemes.trim();
        if ph.is_empty() {
            return Ok(Vec::new());
        }
        if matches!(self.core, EngineCore::OnnxNano { .. }) {
            let owned_style = match nano_style {
                Some(s) => s.to_vec(),
                None => self.resolve_nano_style_fallback(speaker_emb)?,
            };
            return match &mut self.core {
                EngineCore::OnnxNano { nano } => nano.infer_chunk(
                    ph,
                    speaker_emb,
                    &owned_style,
                    params.nano_steps,
                    params.nano_cfg,
                    params.nano_sway,
                    params.nano_speed,
                    rng,
                ),
                _ => unreachable!(),
            };
        }
        self.infer_phoneme_chunk(ph, speaker_emb, ref_codes, params, is_cloning, rng)
    }

    /// Low-latency native streaming synthesis (Pure-Rust Candle `MossStreamSession`,
    /// ONNX `decode_step`, or chunk-level streaming on `v3-Nano`).
    pub fn infer_stream_text<F>(
        &mut self,
        text: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        params: &SynthParams,
        rng: &mut StdRng,
        on_chunk: F,
    ) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        self.infer_stream_text_with_voice(text, speaker_emb, ref_codes, None, params, rng, on_chunk)
    }

    pub fn infer_stream_text_with_voice<F>(
        &mut self,
        text: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        nano_style: Option<&[Vec<f32>]>,
        params: &SynthParams,
        rng: &mut StdRng,
        mut on_chunk: F,
    ) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        let (chunks, gaps) =
            normalize_to_chunks_v3_with_gaps(&self.g2p, text, params.max_chars, 20);
        if chunks.is_empty() {
            return Ok(());
        }
        let sr = self.sample_rate;
        let mut last_out: Option<Vec<f32>> = None;

        // v3-Nano: non-autoregressive flow-matching yields one finished sentence chunk at a time
        if matches!(self.core, EngineCore::OnnxNano { .. }) {
            let owned_style = match nano_style {
                Some(s) => s.to_vec(),
                None => self.resolve_nano_style_fallback(speaker_emb)?,
            };
            for (ci, chunk) in chunks.iter().enumerate() {
                let ph = phonemize_text_with_emotions(&self.g2p, chunk);
                let wav = match &mut self.core {
                    EngineCore::OnnxNano { nano } => nano.infer_chunk(
                        &ph,
                        speaker_emb,
                        &owned_style,
                        params.nano_steps,
                        params.nano_cfg,
                        params.nano_sway,
                        params.nano_speed,
                        rng,
                    )?,
                    _ => unreachable!(),
                };
                if wav.is_empty() {
                    continue;
                }
                if let Some(ref prev) = last_out {
                    let pause_s = gaps
                        .get(ci.saturating_sub(1))
                        .map(|g| g.silence_seconds())
                        .unwrap_or(0.0);
                    let pad = pause_pad_samples(prev, &wav, sr, pause_s);
                    if pad > 0 {
                        on_chunk(&vec![0.0f32; pad])?;
                    }
                }
                on_chunk(&wav)?;
                last_out = Some(wav);
            }
            return Ok(());
        }

        let is_candle = matches!(self.core, EngineCore::CandleTurbo { .. });
        let can_step = is_candle
            || matches!(
                self.core,
                EngineCore::OnnxTurbo {
                    sess_codec_step: Some(_),
                    codec_stream_spec: Some(_),
                    ..
                }
            );

        for (ci, chunk) in chunks.iter().enumerate() {
            let ph = phonemize_text_with_emotions(&self.g2p, chunk);
            let mut first_in_chunk = true;
            let mut emit_sub = |sub: Vec<f32>| -> Result<(), String> {
                if sub.is_empty() {
                    return Ok(());
                }
                if first_in_chunk {
                    if let Some(ref prev) = last_out {
                        let pause_s = gaps
                            .get(ci.saturating_sub(1))
                            .map(|g| g.silence_seconds())
                            .unwrap_or(0.0);
                        let pad = pause_pad_samples(prev, &sub, sr, pause_s);
                        if pad > 0 {
                            on_chunk(&vec![0.0f32; pad])?;
                        }
                    }
                    first_in_chunk = false;
                }
                on_chunk(&sub)?;
                last_out = Some(sub);
                Ok(())
            };

            if !can_step {
                let wav =
                    self.infer_phoneme_chunk(&ph, speaker_emb, ref_codes, params, false, rng)?;
                emit_sub(wav)?;
                continue;
            }

            let cap = if params.frame_cap {
                params.max_new_frames.min(max_expected_frames(&ph))
            } else {
                params.max_new_frames
            };
            let eff_ref = if params.use_ref_codes { ref_codes } else { None };
            let anchor = self.speaker_anchor(speaker_emb)?;
            let rows = self.build_rows(&ph, eff_ref);
            let t_prompt = rows.len();
            let prompt_embeds = self.embed_rows(&rows, anchor.as_deref());
            let h = self.cfg.hidden;
            let l = self.cfg.num_layers;

            if is_candle {
                let (mut sem_cache, mut moss_sess): (SemanticKvCache, MossStreamSession) =
                    match &self.core {
                        EngineCore::CandleTurbo { model, codec } => {
                            (model.new_semantic_cache(), codec.new_decode_session())
                        }
                        _ => unreachable!(),
                    };
                let mut h_cur = match &self.core {
                    EngineCore::CandleTurbo { model, .. } => {
                        model.semantic_forward_last(&prompt_embeds, t_prompt, &mut sem_cache)?
                    }
                    _ => unreachable!(),
                };
                let mut hist = if (params.repetition_penalty - 1.0).abs() > 1e-6 {
                    Some(RepetitionHistory::new(self.cfg.n_vq, params.repetition_window))
                } else {
                    None
                };
                let mut buffer: Vec<Vec<i64>> = Vec::new();
                let mut emitted_samples = 0usize;
                let mut t_first: Option<Instant> = None;
                let chunk_frames_cap = 25usize;

                for _ in 0..cap {
                    let (codes, eos) = self.acoustic_frame(&h_cur, params, &mut hist, rng)?;
                    buffer.push(codes.clone());
                    if !eos {
                        let mut row = Vec::with_capacity(self.cfg.n_vq + 1);
                        row.push(self.cfg.sgs);
                        row.extend_from_slice(&codes);
                        let se = self.embed_rows(&[row], anchor.as_deref());
                        h_cur = match &self.core {
                            EngineCore::CandleTurbo { model, .. } => {
                                model.semantic_forward_last(&se, 1, &mut sem_cache)?
                            }
                            _ => unreachable!(),
                        };
                    }

                    let target = match t_first {
                        None => chunk_frames_cap.min(STREAM_LEADIN_FRAMES),
                        Some(t0) => {
                            let lead = (emitted_samples as f64) / (sr as f64)
                                - t0.elapsed().as_secs_f64();
                            if lead < 0.20 {
                                chunk_frames_cap.min(STREAM_LEADIN_FRAMES)
                            } else if lead < 0.55 {
                                chunk_frames_cap.min(6)
                            } else if lead < 1.10 {
                                chunk_frames_cap.min(8)
                            } else {
                                chunk_frames_cap
                            }
                        }
                    };
                    if buffer.len() >= target || eos {
                        let wav_chunk = match &self.core {
                            EngineCore::CandleTurbo { codec, .. } => {
                                let _p = crate::prof::scope(crate::prof::Stage::Codec);
                                codec.decode_step(&mut moss_sess, &buffer)?
                            }
                            _ => unreachable!(),
                        };
                        buffer.clear();
                        if !wav_chunk.is_empty() {
                            if t_first.is_none() {
                                t_first = Some(Instant::now());
                            }
                            emitted_samples += wav_chunk.len();
                            emit_sub(wav_chunk)?;
                        }
                    }
                    if eos {
                        break;
                    }
                }
                if !buffer.is_empty() {
                    let wav_chunk = match &self.core {
                        EngineCore::CandleTurbo { codec, .. } => {
                            codec.decode_step(&mut moss_sess, &buffer)?
                        }
                        _ => unreachable!(),
                    };
                    if !wav_chunk.is_empty() {
                        emit_sub(wav_chunk)?;
                    }
                }
                continue;
            }

            let t_pre = Tensor::from_array(([1usize, t_prompt, h], prompt_embeds))
                .map_err(|e| format!("Tensor stream prefill lỗi: {e}"))?;
            let mut pre_out = match &mut self.core {
                EngineCore::OnnxTurbo { sess_pre, .. } => sess_pre
                    .run(vec![("inputs_embeds", SessionInputValue::from(t_pre))])
                    .map_err(|e| format!("Lỗi chạy stream prefill: {e}"))?,
                _ => unreachable!(),
            };
            let mut h_cur = {
                let (_, hid) = pre_out["hidden"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Lỗi đọc hidden stream prefill: {e}"))?;
                hid[(t_prompt - 1) * h..t_prompt * h].to_vec()
            };
            let mut past_k: Vec<DynValue> = Vec::with_capacity(l);
            let mut past_v: Vec<DynValue> = Vec::with_capacity(l);
            for i in 0..l {
                past_k.push(
                    pre_out
                        .remove(format!("present_k_{i}"))
                        .ok_or_else(|| format!("Thiếu present_k_{i}"))?,
                );
                past_v.push(
                    pre_out
                        .remove(format!("present_v_{i}"))
                        .ok_or_else(|| format!("Thiếu present_v_{i}"))?,
                );
            }
            drop(pre_out);

            let mut hist = if (params.repetition_penalty - 1.0).abs() > 1e-6 {
                Some(RepetitionHistory::new(self.cfg.n_vq, params.repetition_window))
            } else {
                None
            };
            let mut codec_state = self.init_stream_codec_state()?;
            let mut buffer: Vec<Vec<i64>> = Vec::new();
            let mut emitted_samples = 0usize;
            let mut t_first: Option<Instant> = None;
            let chunk_frames_cap = 25usize;

            for t in 0..cap {
                let (codes, eos) = self.acoustic_frame(&h_cur, params, &mut hist, rng)?;
                buffer.push(codes.clone());
                if !eos {
                    let mut row = Vec::with_capacity(self.cfg.n_vq + 1);
                    row.push(self.cfg.sgs);
                    row.extend_from_slice(&codes);
                    let se = self.embed_rows(&[row], anchor.as_deref());
                    let t_se = Tensor::from_array(([1usize, 1, h], se))
                        .map_err(|e| format!("Tensor stream decode lỗi: {e}"))?;
                    let t_pos = Tensor::from_array(([1usize, 1], vec![(t_prompt + t) as i64]))
                        .map_err(|e| format!("Tensor stream pos lỗi: {e}"))?;
                    let mut feed: Vec<(String, SessionInputValue<'_>)> = Vec::with_capacity(2 + 2 * l);
                    feed.push(("inputs_embeds".to_string(), SessionInputValue::from(t_se)));
                    feed.push(("position_ids".to_string(), SessionInputValue::from(t_pos)));
                    for i in 0..l {
                        feed.push((format!("past_k_{i}"), SessionInputValue::from(&past_k[i])));
                        feed.push((format!("past_v_{i}"), SessionInputValue::from(&past_v[i])));
                    }
                    let mut dec_out = match &mut self.core {
                        EngineCore::OnnxTurbo { sess_dec, .. } => sess_dec
                            .run(feed)
                            .map_err(|e| format!("Lỗi chạy stream decode t={t}: {e}"))?,
                        _ => unreachable!(),
                    };
                    h_cur = {
                        let (_, hid) = dec_out["hidden"]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| format!("Lỗi đọc hidden stream decode: {e}"))?;
                        hid[..h].to_vec()
                    };
                    let mut next_k = Vec::with_capacity(l);
                    let mut next_v = Vec::with_capacity(l);
                    for i in 0..l {
                        next_k.push(
                            dec_out
                                .remove(format!("present_k_{i}"))
                                .ok_or_else(|| format!("Thiếu present_k_{i}"))?,
                        );
                        next_v.push(
                            dec_out
                                .remove(format!("present_v_{i}"))
                                .ok_or_else(|| format!("Thiếu present_v_{i}"))?,
                        );
                    }
                    drop(dec_out);
                    past_k = next_k;
                    past_v = next_v;
                }

                let target = match t_first {
                    None => chunk_frames_cap.min(STREAM_LEADIN_FRAMES),
                    Some(t0) => {
                        let lead = (emitted_samples as f64) / (sr as f64)
                            - t0.elapsed().as_secs_f64();
                        if lead < 0.20 {
                            chunk_frames_cap.min(STREAM_LEADIN_FRAMES)
                        } else if lead < 0.55 {
                            chunk_frames_cap.min(6)
                        } else if lead < 1.10 {
                            chunk_frames_cap.min(8)
                        } else {
                            chunk_frames_cap
                        }
                    }
                };
                if buffer.len() >= target || eos {
                    let wav_chunk = self.decode_codes_stream_step(&buffer, &mut codec_state)?;
                    buffer.clear();
                    if !wav_chunk.is_empty() {
                        if t_first.is_none() {
                            t_first = Some(Instant::now());
                        }
                        emitted_samples += wav_chunk.len();
                        emit_sub(wav_chunk)?;
                    }
                }
                if eos {
                    break;
                }
            }
            if !buffer.is_empty() {
                let wav_chunk = self.decode_codes_stream_step(&buffer, &mut codec_state)?;
                if !wav_chunk.is_empty() {
                    emit_sub(wav_chunk)?;
                }
            }
        }
        Ok(())
    }
}

fn mix_codec_stereo_to_mono(shape: &[i64], audio: &[f32], valid_len: usize) -> Vec<f32> {
    if shape.len() == 3 {
        let channels = shape[1].max(1) as usize;
        let total_t = shape[2].max(0) as usize;
        let len = if valid_len > 0 {
            valid_len.min(total_t)
        } else {
            total_t
        };
        if channels == 1 {
            return audio[..len.min(audio.len())].to_vec();
        }
        let inv_ch = 1.0f32 / (channels as f32);
        let mut mono = vec![0.0f32; len];
        for c in 0..channels {
            let base = c * total_t;
            for i in 0..len {
                if base + i < audio.len() {
                    mono[i] += audio[base + i] * inv_ch;
                }
            }
        }
        mono
    } else {
        let len = if valid_len > 0 {
            valid_len.min(audio.len())
        } else {
            audio.len()
        };
        audio[..len].to_vec()
    }
}

// ============================================================================
// 6. Native Rust `--voice-worker` Protocol CLI (100% Parity with voice_engine.py)
// ============================================================================

fn emit_json_line(out: &mut std::io::StdoutLock<'_>, val: &Value) {
    if let Ok(line) = serde_json::to_string(val) {
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

fn validate_output_directory(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Missing output directory".to_string());
    }
    let candidate = PathBuf::from(trimmed);
    if !candidate.exists() {
        std::fs::create_dir_all(&candidate)
            .map_err(|e| format!("Cannot create output directory: {e}"))?;
    }
    let meta = std::fs::symlink_metadata(&candidate)
        .map_err(|_| "Missing output directory".to_string())?;
    if meta.file_type().is_symlink() {
        return Err("Output directory cannot be a symlink".to_string());
    }
    let dir = std::fs::canonicalize(&candidate)
        .map_err(|_| "Missing output directory".to_string())?;
    if !dir.is_dir() {
        return Err("Output directory is not a directory".to_string());
    }
    Ok(dir)
}

/// Parse a worker request's `options` on top of the worker's defaults. Knobs use the
/// shared [`crate::synth_opts::SynthOverrides`] names (camelCase or snake_case) and are
/// clamped into range like the CLI and HTTP API. `threads` (0–16) only takes effect on
/// the request that loads the model.
fn validate_and_parse_options(
    options: &Value,
    defaults: &crate::synth_opts::SynthOverrides,
    default_threads: usize,
) -> Result<(SynthParams, usize, Option<u64>), String> {
    let mut merged = defaults.clone();
    let mut threads = default_threads;
    if let Some(obj) = options.as_object() {
        let req: crate::synth_opts::SynthOverrides = serde_json::from_value(options.clone())
            .map_err(|e| format!("Invalid synthesis control: {e}"))?;
        merged.merge(&req);
        if let Some(v) = obj.get("threads").filter(|v| !v.is_null()) {
            let n = v
                .as_u64()
                .ok_or_else(|| "Invalid synthesis control: `threads` must be a non-negative integer".to_string())?;
            threads = (n as usize).min(16);
        }
    }
    Ok((merged.apply(&SynthParams::default()), threads, merged.seed))
}

/// Defaults and runtime settings of the JSON-lines `worker`.
#[derive(Debug, Clone)]
pub struct WorkerOptions {
    pub variant: ModelVariant,
    pub backend: BackendPreference,
    pub want_cuda: bool,
    pub idle_timeout_secs: u64,
    /// CPU threads used when a request does not set `options.threads` (0 = auto).
    pub threads: usize,
    /// Synthesis knobs applied before each request's own `options`.
    pub defaults: crate::synth_opts::SynthOverrides,
}

/// Speaker embedding, reference codes and Nano style of a voice.
type VoiceInputs = (Vec<f32>, Option<Vec<Vec<i64>>>, Option<Vec<Vec<f32>>>);

/// Resolve a voice name for the worker the way the CLI and HTTP API do: OpenAI alias,
/// then built-in preset, then saved cloned voice `<home>/voices/<id>.json`.
fn resolve_worker_voice(engine: &VieNeuEngine, home: &Path, name: &str) -> Result<VoiceInputs, String> {
    let mapped = crate::synth_opts::map_openai_voice_alias(name.trim());
    if let Some(preset) = engine.resolve_preset_voice(Some(mapped)) {
        return Ok((preset.speaker_emb.clone(), preset.codes.clone(), preset.nano_style.clone()));
    }
    if let Some(profile) = crate::synth_opts::load_saved_voice(home, mapped) {
        return Ok((profile.speaker_emb, profile.codes, profile.nano_style));
    }
    Err(format!("Unknown voice: {name}"))
}

fn validate_reference_audio_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Invalid reference audio path".to_string());
    }
    let ref_cand = PathBuf::from(trimmed);
    let ref_meta = std::fs::symlink_metadata(&ref_cand)
        .map_err(|_| format!("Không tìm thấy tệp giọng mẫu: {trimmed}"))?;
    if ref_meta.file_type().is_symlink() || !ref_meta.is_file() {
        return Err("Invalid reference audio path".to_string());
    }
    std::fs::canonicalize(&ref_cand).map_err(|_| "Invalid reference audio path".to_string())
}

fn execute_worker_request(
    root: &Path,
    wopts: &WorkerOptions,
    engine_slot: &mut Option<VieNeuEngine>,
    request: &Value,
    req_id: &str,
    out: &mut std::io::StdoutLock<'_>,
) -> Result<(), String> {
    let dir_raw = request
        .get("directory")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing output directory".to_string())?;
    let directory = validate_output_directory(dir_raw)?;

    let options_val = request.get("options").cloned().unwrap_or_else(|| json!({}));
    let (params, threads, seed) =
        validate_and_parse_options(&options_val, &wopts.defaults, wopts.threads)?;
    let mut rng = match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_entropy(),
    };

    let scenes = request
        .get("scenes")
        .and_then(Value::as_array)
        .ok_or_else(|| "Expected 1-60 narration units".to_string())?;
    if scenes.is_empty() || scenes.len() > 60 {
        return Err("Expected 1-60 narration units".to_string());
    }
    let output_offset = match request.get("outputOffset") {
        None | Some(Value::Null) => 0usize,
        Some(v) if !v.is_boolean() => {
            let n = v
                .as_i64()
                .ok_or_else(|| "Invalid output offset".to_string())?;
            if n < 0 || (n as usize) + scenes.len() > 60 {
                return Err("Invalid output offset".to_string());
            }
            n as usize
        }
        _ => return Err("Invalid output offset".to_string()),
    };

    let ref_audio_opt: Option<PathBuf> = match request.get("referenceAudio").and_then(Value::as_str) {
        Some(raw) if !raw.trim().is_empty() => Some(validate_reference_audio_path(raw)?),
        _ => None,
    };
    let voice_profile_opt: Option<VoiceProfile> =
        match request.get("voiceProfile").and_then(Value::as_str) {
            Some(raw) if !raw.trim().is_empty() => Some(VoiceProfile::load_from_file(Path::new(raw))?),
            _ => None,
        };

    let streaming = request
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if engine_slot.is_none() {
        emit_json_line(out, &json!({ "event": "loading", "id": req_id }));
        let eng = VieNeuEngine::load_variant_with_backend(
            root,
            &wopts.variant,
            wopts.backend,
            threads,
            wopts.want_cuda,
        )?;
        *engine_slot = Some(eng);
    }
    let engine = engine_slot.as_mut().unwrap();
    let sr = engine.sample_rate();
    let model_repo = engine.model_name();
    emit_json_line(
        out,
        &json!({
            "event": "loaded",
            "id": req_id,
            "backend": engine.backend_label,
            "model": model_repo,
            "sampleRate": sr,
        }),
    );

    let cloned_voice: Option<(Vec<f32>, Option<Vec<Vec<i64>>>, Option<Vec<Vec<f32>>>)> =
        if let Some(profile) = voice_profile_opt {
            Some((profile.speaker_emb, profile.codes, profile.nano_style))
        } else if let Some(ref_canon) = ref_audio_opt {
            let scope = request
                .get("referenceScope")
                .and_then(Value::as_str)
                .unwrap_or("clone");
            let prof = engine.enroll_voice_profile(
                &ref_canon,
                scope,
                params.denoise,
                params.use_ref_codes,
            )?;
            Some((prof.speaker_emb, prof.codes, prof.nano_style))
        } else {
            None
        };
    let is_cloning = cloned_voice.is_some();

    let default_voice_name: String = request
        .get("voice")
        .and_then(Value::as_str)
        .or_else(|| engine.default_voice_name())
        .unwrap_or("Hải Đăng")
        .to_string();
    // Resolve every scene's voice up front so a bad name fails before any audio is made.
    // A saved cloned voice counts as cloning, like in the CLI and HTTP API.
    let mut scene_voices: Vec<(VoiceInputs, bool)> = Vec::with_capacity(scenes.len());
    if !is_cloning {
        let mut cache: HashMap<String, (VoiceInputs, bool)> = HashMap::new();
        for scene in scenes {
            let v = scene
                .get("voice")
                .and_then(Value::as_str)
                .unwrap_or(default_voice_name.as_str())
                .to_string();
            if !cache.contains_key(&v) {
                let saved = !engine.has_preset_voice(crate::synth_opts::map_openai_voice_alias(&v));
                cache.insert(v.clone(), (resolve_worker_voice(engine, root, &v)?, saved));
            }
            scene_voices.push(cache[&v].clone());
        }
    }

    let min_samples = (sr as usize) / 10;
    for (index, scene) in scenes.iter().enumerate() {
        let text = scene
            .get("narration")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if text.is_empty()
            || text.chars().count() > 600
            || text.contains("<|")
            || text.contains("|>")
        {
            return Err("Invalid narration".to_string());
        }
        let ((spk_emb, ref_codes, nano_style), scene_cloning) =
            if let Some((ref emb, ref codes, ref style)) = cloned_voice {
                ((emb.clone(), codes.clone(), style.clone()), true)
            } else {
                scene_voices[index].clone()
            };

        let wav_path = directory.join(format!("scene-{}.wav", index + output_offset));
        let started = Instant::now();

        if streaming {
            let mut all_samples: Vec<f32> = Vec::new();
            let mut energy = 0.0f64;
            let mut first_ms: Option<u64> = None;

            engine.infer_stream_text_with_voice(
                text,
                &spk_emb,
                ref_codes.as_deref(),
                nano_style.as_deref(),
                &params,
                &mut rng,
                |chunk| {
                    if chunk.iter().any(|x| !x.is_finite())
                        || all_samples.len() + chunk.len() > (sr as usize) * 240
                    {
                        return Err("Invalid streamed waveform".to_string());
                    }
                    if chunk.is_empty() {
                        return Ok(());
                    }
                    let mut clipped = Vec::with_capacity(chunk.len());
                    for &s in chunk {
                        let c = s.clamp(-0.98, 0.98);
                        energy += (c as f64) * (c as f64);
                        clipped.push(c);
                    }
                    all_samples.extend_from_slice(&clipped);
                    if first_ms.is_none() {
                        first_ms = Some(started.elapsed().as_millis() as u64);
                    }
                    for sub in clipped.chunks(4096) {
                        let mut pcm_bytes = Vec::with_capacity(sub.len() * 2);
                        for &s in sub {
                            let q = (s * 32767.0).clamp(-32768.0, 32767.0) as i16;
                            pcm_bytes.extend_from_slice(&q.to_le_bytes());
                        }
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&pcm_bytes);
                        emit_json_line(
                            out,
                            &json!({
                                "event": "audio",
                                "id": req_id,
                                "index": index,
                                "pcm": b64,
                            }),
                        );
                    }
                    Ok(())
                },
            )?;

            if all_samples.len() < min_samples
                || (energy / all_samples.len() as f64).sqrt() < 0.0001
            {
                return Err("Generated waveform is silent or too short".to_string());
            }
            write_wav_pcm16_mono(&wav_path, &all_samples, sr)?;
            let seconds = (all_samples.len() as f64) / (sr as f64);
            emit_json_line(
                out,
                &json!({
                    "event": "timing",
                    "id": req_id,
                    "index": index,
                    "firstAudioMs": first_ms,
                    "synthesisMs": started.elapsed().as_millis() as u64,
                    "seconds": seconds,
                }),
            );
            emit_json_line(
                out,
                &json!({
                    "event": "scene",
                    "id": req_id,
                    "index": index,
                    "seconds": seconds,
                }),
            );
        } else {
            let mut audio = engine.infer_text_with_voice(
                text,
                &spk_emb,
                ref_codes.as_deref(),
                nano_style.as_deref(),
                &params,
                scene_cloning,
                &mut rng,
            )?;
            if audio.len() < min_samples
                || audio.len() > (sr as usize) * 240
                || audio.iter().any(|x| !x.is_finite())
            {
                return Err("Invalid generated waveform".to_string());
            }
            let rms = (audio.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
                / (audio.len() as f64))
                .sqrt();
            if rms < 0.0001 {
                return Err("Generated waveform is silent".to_string());
            }
            let peak = audio.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            if peak > 0.98 {
                let scale = 0.98 / peak;
                for x in &mut audio {
                    *x *= scale;
                }
            }
            write_wav_pcm16_mono(&wav_path, &audio, sr)?;
            let seconds = (audio.len() as f64) / (sr as f64);
            emit_json_line(
                out,
                &json!({
                    "event": "timing",
                    "id": req_id,
                    "index": index,
                    "synthesisMs": started.elapsed().as_millis() as u64,
                    "seconds": seconds,
                }),
            );
            emit_json_line(
                out,
                &json!({
                    "event": "scene",
                    "id": req_id,
                    "index": index,
                    "seconds": seconds,
                }),
            );
        }
    }

    Ok(())
}

/// Persistent JSON-lines stdio worker daemon (defaults to auto-unloading the model after
/// [`DEFAULT_IDLE_TIMEOUT_SECS`] seconds of inactivity).
pub fn run_worker_stdio(home: &Path, variant: ModelVariant, want_cuda: bool) -> i32 {
    run_worker_stdio_with_options(
        home,
        variant,
        BackendPreference::Auto,
        want_cuda,
        DEFAULT_IDLE_TIMEOUT_SECS,
    )
}

pub fn run_worker_stdio_with_idle_timeout(
    home: &Path,
    variant: ModelVariant,
    want_cuda: bool,
    idle_timeout_secs: u64,
) -> i32 {
    run_worker_stdio_with_options(
        home,
        variant,
        BackendPreference::Auto,
        want_cuda,
        idle_timeout_secs,
    )
}

/// Persistent JSON-lines stdio worker daemon with configurable backend & idle RAM/VRAM release.
pub fn run_worker_stdio_with_options(
    home: &Path,
    variant: ModelVariant,
    backend: BackendPreference,
    want_cuda: bool,
    idle_timeout_secs: u64,
) -> i32 {
    run_worker_stdio_with_config(
        home,
        WorkerOptions {
            variant,
            backend,
            want_cuda,
            idle_timeout_secs,
            threads: 0,
            defaults: Default::default(),
        },
    )
}

/// [`run_worker_stdio_with_options`] with CPU threads and default synthesis knobs.
pub fn run_worker_stdio_with_config(home: &Path, wopts: WorkerOptions) -> i32 {
    let idle_timeout_secs = wopts.idle_timeout_secs;
    enum StdinEvent {
        Line(String),
        TooLong,
    }

    let (tx, rx) = std::sync::mpsc::sync_channel::<StdinEvent>(4);
    std::thread::Builder::new()
        .name("vieneu-stdio-reader".to_string())
        .spawn(move || {
            let stdin = std::io::stdin();
            let mut reader = std::io::BufReader::new(stdin.lock());
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) if n > MAX_STDIN_LINE => {
                        if tx.send(StdinEvent::TooLong).is_err() {
                            break;
                        }
                    }
                    Ok(_) => {
                        if tx.send(StdinEvent::Line(buf.clone())).is_err() {
                            break;
                        }
                    }
                }
            }
        })
        .expect("failed to spawn VieNeu stdio reader thread");

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut engine_slot: Option<VieNeuEngine> = None;

    loop {
        let ev = if engine_slot.is_some() && idle_timeout_secs > 0 {
            match rx.recv_timeout(Duration::from_secs(idle_timeout_secs)) {
                Ok(ev) => ev,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    engine_slot = None;
                    crate::ort_runtime::trim_process_memory();
                    eprintln!(
                        "[vieneu-worker] Đã tự động giải phóng model khỏi RAM/VRAM sau {idle_timeout_secs}s nhàn rỗi."
                    );
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(ev) => ev,
                Err(_) => break,
            }
        };

        let line = match ev {
            StdinEvent::TooLong => {
                emit_json_line(
                    &mut out,
                    &json!({
                        "event": "error",
                        "id": Value::Null,
                        "message": "Request line exceeds limit",
                    }),
                );
                continue;
            }
            StdinEvent::Line(l) => l,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req_val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                emit_json_line(
                    &mut out,
                    &json!({
                        "event": "error",
                        "id": Value::Null,
                        "message": format!("Invalid JSON request: {e}"),
                    }),
                );
                continue;
            }
        };
        let req_id = req_val
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 64)
            .map(str::to_string)
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

        if req_val.get("action").and_then(Value::as_str) == Some("unload") {
            let unloaded = engine_slot.take().is_some();
            if unloaded {
                crate::ort_runtime::trim_process_memory();
            }
            emit_json_line(
                &mut out,
                &json!({
                    "event": "unloaded",
                    "id": req_id,
                    "unloaded": unloaded,
                }),
            );
            emit_json_line(&mut out, &json!({ "event": "complete", "id": req_id }));
            continue;
        }

        match execute_worker_request(
            home,
            &wopts,
            &mut engine_slot,
            &req_val,
            &req_id,
            &mut out,
        ) {
            Ok(()) => {
                emit_json_line(&mut out, &json!({ "event": "complete", "id": req_id }));
            }
            Err(err) => {
                let msg: String = err.chars().take(1000).collect();
                emit_json_line(
                    &mut out,
                    &json!({
                        "event": "error",
                        "id": req_id,
                        "message": msg,
                    }),
                );
            }
        }
    }
    0
}

// ============================================================================
// 7. Native Rust HuggingFace, G2P & ONNX Runtime Downloader (zero Python)
// ============================================================================

const BASE_CANDLE_FILES: &[&str] = &[
    "update/config.json",
    "update/tokenizer.json",
    "update/special_tokens_map.json",
    "update/tokenizer_config.json",
    "update/model.safetensors",
];

const ENHANCED_CANDLE_FILES: &[&str] = &[
    "update/config.json",
    "update/tokenizer.json",
    "update/special_tokens_map.json",
    "update/tokenizer_config.json",
    "update/model.safetensors",
];

const CODEC_CANDLE_FILES: &[&str] = &[
    "config.json",
    "model-00001-of-00001.safetensors",
];

const CLONE_AUX_FILES: &[&str] = &["speaker_encoder.onnx", "denoiser.onnx"];

const BASE_MODEL_FILES: &[&str] = &[
    "config.json",
    "denoiser.onnx",
    "speaker_encoder.onnx",
    "onnx_update/config.json",
    "onnx_update/tokenizer.json",
    "onnx_update/vieneu_acoustic_cached.onnx",
    "onnx_update/vieneu_backbone_shared.data",
    "onnx_update/vieneu_decode_step.onnx",
    "onnx_update/vieneu_prefill.onnx",
    "onnx_update/vieneu_v3_heads.npz",
];

const ENHANCED_MODEL_FILES: &[&str] = &[
    "config.json",
    "SHA256SUMS",
    "denoiser.onnx",
    "speaker_encoder.onnx",
    "onnx_update/config.json",
    "onnx_update/kiem_tra.json",
    "onnx_update/tokenizer.json",
    "onnx_update/vieneu_acoustic_cached.onnx",
    "onnx_update/vieneu_backbone_shared.data",
    "onnx_update/vieneu_decode_step.onnx",
    "onnx_update/vieneu_prefill.onnx",
    "onnx_update/vieneu_v3_heads.npz",
];

const CODEC_MODEL_FILES: &[&str] = &[
    "codec_browser_onnx_meta.json",
    "moss_audio_tokenizer_decode_full.onnx",
    "moss_audio_tokenizer_decode_shared.data",
    "moss_audio_tokenizer_decode_step.onnx",
    "moss_audio_tokenizer_encode.data",
    "moss_audio_tokenizer_encode.onnx",
];

const SEA_G2P_URLS: &[&str] = &[
    "https://github.com/pnnbao97/sea-g2p/releases/download/v0.11.0/sea_g2p.bin",
    "https://raw.githubusercontent.com/pnnbao97/sea-g2p/main/python/sea_g2p/sea_g2p.bin",
];

const VOICES_JSON_FALLBACK_URL: &str =
    "https://raw.githubusercontent.com/vuisme/VieNeu-TTS-Rust/main/assets/voices_v3_turbo.json";

pub const ORT_RELEASE_VERSION: &str = "1.31.1";
pub const ORT_MACOS_X86_64_VERSION: &str = "1.23.2";
pub const ORT_MACOS_COMPAT_VERSION: &str = "1.19.2";
pub const ORT_LINUX_COMPAT_VERSION: &str = "1.19.2";

fn active_ort_release_version() -> &'static str {
    if cfg!(target_os = "macos") {
        let modern = crate::ort_runtime::macos_supports_coreml_14_4(
            crate::ort_runtime::detect_macos_version(),
        );
        if !modern {
            ORT_MACOS_COMPAT_VERSION
        } else if cfg!(target_arch = "x86_64") {
            ORT_MACOS_X86_64_VERSION
        } else {
            ORT_RELEASE_VERSION
        }
    } else if cfg!(target_os = "linux") {
        let modern = crate::ort_runtime::detect_linux_glibc_version()
            .map_or(true, |v| crate::ort_runtime::linux_supports_ort_1_31(Some(v)));
        if modern {
            ORT_RELEASE_VERSION
        } else {
            ORT_LINUX_COMPAT_VERSION
        }
    } else {
        ORT_RELEASE_VERSION
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrtDownloadFlavor {
    None,
    Auto,
    Cpu,
    CudaAuto,
    Cuda12,
    Cuda13,
}

impl OrtDownloadFlavor {
    pub fn from_label(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "skip" | "off" => Ok(Self::None),
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::CudaAuto),
            "cuda12" | "cu12" => Ok(Self::Cuda12),
            "cuda13" | "cu13" => Ok(Self::Cuda13),
            other => Err(format!(
                "Tham số `--ort` không hợp lệ `{other}` (chọn: `none`, `auto`, `cpu`, `cuda`, `cuda12`, `cuda13`)."
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DownloadOptions {
    pub include_enhanced: bool,
    pub include_base: bool,
    pub include_q8_gguf: bool,
    pub include_nano: bool,
    pub include_clone_assets: bool,
    pub backend: BackendPreference,
    pub explicit_ort_requested: bool,
    pub custom_hf_repo: Option<String>,
    pub custom_hf_rev: Option<String>,
    pub hf_endpoint: String,
    pub hf_token: Option<String>,
    pub ort_flavor: OrtDownloadFlavor,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        let hf_endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "https://huggingface.co".to_string());
        let hf_token = std::env::var("HF_TOKEN")
            .ok()
            .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            include_enhanced: false,
            include_base: true,
            include_q8_gguf: false,
            include_nano: false,
            include_clone_assets: false,
            backend: BackendPreference::Auto,
            explicit_ort_requested: false,
            custom_hf_repo: None,
            custom_hf_rev: None,
            hf_endpoint,
            hf_token,
            ort_flavor: OrtDownloadFlavor::Auto,
        }
    }
}

fn sha256_file_hex(path: &Path) -> Result<(u64, String), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Không đọc được kích thước {}: {e}", path.display()))?;
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("Không mở được {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf)
            .map_err(|e| format!("Lỗi tính SHA-256: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok((meta.len(), hex::encode(hasher.finalize())))
}

/// Formats an error together with its whole `source()` chain. `reqwest::Error`'s `Display`
/// only says "error sending request", hiding the real cause (TLS/proxy/DNS/timeout).
fn error_chain(e: &(dyn std::error::Error + 'static)) -> String {
    let mut out = e.to_string();
    let mut cur = e.source();
    while let Some(src) = cur {
        let msg = src.to_string();
        if !out.contains(&msg) {
            out.push_str(" → ");
            out.push_str(&msg);
        }
        cur = src.source();
    }
    out
}

/// Max attempts per file. A dropped connection (common behind corporate/VM proxies) is
/// resumed with an HTTP `Range` request instead of restarting from zero.
const DOWNLOAD_MAX_ATTEMPTS: u32 = 5;

async fn download_url_streaming(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    bearer_token: Option<&str>,
) -> Result<(u64, String), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Không tạo được thư mục đích {}: {e}", parent.display()))?;
    }
    let tmp = dest.with_extension("dl.tmp");
    let _ = std::fs::remove_file(&tmp);
    let mut last_err = String::new();
    // Validator (strong ETag or Last-Modified) of the response the temp file came from;
    // sent as `If-Range` so a file that changed upstream between attempts restarts from 0.
    let mut validator: Option<String> = None;
    for attempt in 1..=DOWNLOAD_MAX_ATTEMPTS {
        match download_attempt(client, url, &tmp, bearer_token, &mut validator).await {
            Ok(AttemptOutcome::Done(written, sha)) => {
                std::fs::rename(&tmp, dest)
                    .map_err(|e| format!("Không hoàn tất tệp {}: {e}", dest.display()))?;
                return Ok((written, sha));
            }
            Ok(AttemptOutcome::Retry(e)) => {
                last_err = e;
                if attempt < DOWNLOAD_MAX_ATTEMPTS {
                    let have = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
                    let wait = 2u64.pow(attempt.min(4));
                    eprintln!(
                        "[download]   lần {attempt}/{DOWNLOAD_MAX_ATTEMPTS} lỗi: {last_err}\n[download]   thử lại sau {wait}s (tiếp tục từ {:.1} MB)...",
                        have as f64 / (1024.0 * 1024.0)
                    );
                    tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
                }
            }
            Err(fatal) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(fatal);
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Err(format!("{last_err}{}", proxy_hint(&last_err)))
}

enum AttemptOutcome {
    Done(u64, String),
    /// Transient failure; partial bytes kept in the temp file for resume.
    Retry(String),
}

fn proxy_hint(err: &str) -> &'static str {
    let lower = err.to_ascii_lowercase();
    if lower.contains("certificate") || lower.contains("unknownissuer") {
        "\nGợi ý: proxy/tường lửa đang chặn TLS bằng chứng chỉ riêng. Hãy cài CA của proxy vào kho chứng chỉ hệ thống, hoặc đặt biến môi trường SSL_CERT_FILE=/đường/dẫn/ca-bundle.crt rồi chạy lại."
    } else if lower.contains("proxy") || lower.contains("connect") || lower.contains("timed out") {
        "\nGợi ý: nếu máy đi Internet qua proxy, đặt HTTPS_PROXY=http://host:port hoặc ALL_PROXY=socks5h://host:port (và NO_PROXY nếu cần). Có thể đổi mirror bằng --hf-endpoint https://hf-mirror.com."
    } else {
        ""
    }
}

async fn download_attempt(
    client: &reqwest::Client,
    url: &str,
    tmp: &Path,
    bearer_token: Option<&str>,
    validator: &mut Option<String>,
) -> Result<AttemptOutcome, String> {
    let mut have = std::fs::metadata(tmp).map(|m| m.len()).unwrap_or(0);
    if have > 0 && validator.is_none() {
        // Nothing to prove the partial bytes match the current upstream file: restart.
        let _ = std::fs::remove_file(tmp);
        have = 0;
    }
    let mut req = client.get(url);
    if let Some(tok) = bearer_token {
        if !tok.is_empty() {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
    }
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
        if let Some(v) = validator.as_deref() {
            req = req.header("If-Range", v);
        }
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("Lỗi kết nối tải {url}: {}", error_chain(&e));
            // A TLS certificate rejection will not fix itself by retrying.
            if msg.contains("certificate") {
                return Err(format!("{msg}{}", proxy_hint(&msg)));
            }
            return Ok(AttemptOutcome::Retry(msg));
        }
    };
    let code = resp.status();
    if !code.is_success() {
        if (code == reqwest::StatusCode::UNAUTHORIZED || code == reqwest::StatusCode::FORBIDDEN)
            && url.contains(VOICE_MODEL_ENHANCED)
        {
            return Err(format!(
                "HTTP {code} khi tải {url}. Model Enhanced là Gated Repo trên HuggingFace — hãy đảm bảo bạn đã: (1) Đăng nhập & bấm Accept tại https://huggingface.co/{VOICE_MODEL_ENHANCED} , (2) Tạo Access Token quyền Read tại https://huggingface.co/settings/tokens , (3) Truyền `--hf-token hf_xxx` hoặc đặt biến môi trường `HF_TOKEN=hf_xxx`."
            ));
        }
        if code == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            // Stale/oversized partial file: start over.
            let _ = std::fs::remove_file(tmp);
            return Ok(AttemptOutcome::Retry(format!("HTTP {code} khi tải {url}")));
        }
        let msg = format!("HTTP {code} khi tải {url}");
        if code.is_server_error() || code == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Ok(AttemptOutcome::Retry(msg));
        }
        return Err(format!("{msg}{}", proxy_hint(&msg)));
    }

    // Resume only if the server honoured the Range request at the right offset;
    // otherwise (incl. 200 because `If-Range` no longer matches) restart from zero.
    let range_ok = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with(&format!("bytes {have}-")));
    let resumed = have > 0 && code == reqwest::StatusCode::PARTIAL_CONTENT && range_ok;
    if !resumed {
        let h = resp.headers();
        *validator = h
            .get(reqwest::header::ETAG)
            .and_then(|v| v.to_str().ok())
            .filter(|v| !v.starts_with("W/"))
            .or_else(|| h.get(reqwest::header::LAST_MODIFIED).and_then(|v| v.to_str().ok()))
            .map(str::to_owned);
    }
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;
    let mut file = if resumed {
        let mut f = std::fs::File::open(tmp)
            .map_err(|e| format!("Không mở được tệp tạm {}: {e}", tmp.display()))?;
        let mut buf = vec![0u8; 1024 * 1024];
        loop {
            let n = std::io::Read::read(&mut f, &mut buf)
                .map_err(|e| format!("Lỗi đọc tệp tạm: {e}"))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            written += n as u64;
        }
        std::fs::OpenOptions::new()
            .append(true)
            .open(tmp)
            .map_err(|e| format!("Không mở được tệp tạm {}: {e}", tmp.display()))?
    } else {
        std::fs::File::create(tmp)
            .map_err(|e| format!("Không tạo được tệp tạm {}: {e}", tmp.display()))?
    };
    let total = resp.content_length().map(|len| len + written);
    let mut stream = resp.bytes_stream();
    let mut next_log: u64 = (written / (32 * 1024 * 1024) + 1) * 32 * 1024 * 1024;
    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                let _ = file.flush();
                return Ok(AttemptOutcome::Retry(format!(
                    "Lỗi đọc luồng tải {url}: {}",
                    error_chain(&e)
                )));
            }
        };
        file.write_all(&chunk)
            .map_err(|e| format!("Lỗi ghi tệp tạm: {e}"))?;
        hasher.update(&chunk);
        written += chunk.len() as u64;
        if written >= next_log {
            if let Some(t) = total {
                eprintln!(
                    "  ... {:.1}/{:.1} MB",
                    written as f64 / (1024.0 * 1024.0),
                    t as f64 / (1024.0 * 1024.0)
                );
            }
            next_log += 32 * 1024 * 1024;
        }
    }
    file.flush()
        .map_err(|e| format!("Lỗi flush tệp tạm: {e}"))?;
    drop(file);
    if let Some(t) = total {
        if written < t {
            return Ok(AttemptOutcome::Retry(format!(
                "Tải {url} bị ngắt giữa chừng ({written}/{t} byte)"
            )));
        }
    }
    Ok(AttemptOutcome::Done(
        written,
        hex::encode(hasher.finalize()),
    ))
}

fn ort_release_asset_for_target(
    target_os: &str,
    target_arch: &str,
    flavor: OrtDownloadFlavor,
    macos_ver: Option<(u32, u32)>,
    linux_glibc_ver: Option<(u32, u32)>,
    cuda_major: Option<u32>,
) -> Result<(&'static str, String), String> {
    if flavor == OrtDownloadFlavor::None {
        return Err("ORT download disabled".to_string());
    }
    match (target_os, target_arch) {
        ("windows", "x86_64") => {
            let ver = ORT_RELEASE_VERSION;
            let name = match flavor {
                OrtDownloadFlavor::Cpu | OrtDownloadFlavor::Auto => {
                    format!("onnxruntime-win-x64-{ver}.zip")
                }
                OrtDownloadFlavor::Cuda12 => format!("onnxruntime-win-x64-gpu_cuda12-{ver}.zip"),
                OrtDownloadFlavor::Cuda13 => format!("onnxruntime-win-x64-gpu_cuda13-{ver}.zip"),
                OrtDownloadFlavor::CudaAuto => {
                    if cuda_major == Some(12) {
                        format!("onnxruntime-win-x64-gpu_cuda12-{ver}.zip")
                    } else {
                        format!("onnxruntime-win-x64-gpu_cuda13-{ver}.zip")
                    }
                }
                OrtDownloadFlavor::None => unreachable!(),
            };
            Ok((ver, name))
        }
        ("linux", "x86_64") => {
            let modern_glibc = linux_glibc_ver
                .map_or(true, |v| crate::ort_runtime::linux_supports_ort_1_31(Some(v)));
            match flavor {
                OrtDownloadFlavor::Cpu | OrtDownloadFlavor::Auto => {
                    let ver = if modern_glibc {
                        ORT_RELEASE_VERSION
                    } else {
                        ORT_LINUX_COMPAT_VERSION
                    };
                    Ok((ver, format!("onnxruntime-linux-x64-{ver}.tgz")))
                }
                OrtDownloadFlavor::Cuda12
                | OrtDownloadFlavor::Cuda13
                | OrtDownloadFlavor::CudaAuto => {
                    if !modern_glibc {
                        return Err(
                            "ONNX Runtime CUDA v1.31.1 trên Linux yêu cầu glibc >= 2.28 (Ubuntu 20.04+); hãy nâng cấp HĐH hoặc dùng `--ort cpu`."
                                .to_string(),
                        );
                    }
                    let ver = ORT_RELEASE_VERSION;
                    let name = match flavor {
                        OrtDownloadFlavor::Cuda12 => {
                            format!("onnxruntime-linux-x64-gpu_cuda12-{ver}.tgz")
                        }
                        OrtDownloadFlavor::Cuda13 => {
                            format!("onnxruntime-linux-x64-gpu_cuda13-{ver}.tgz")
                        }
                        OrtDownloadFlavor::CudaAuto => {
                            if cuda_major == Some(13) {
                                format!("onnxruntime-linux-x64-gpu_cuda13-{ver}.tgz")
                            } else {
                                format!("onnxruntime-linux-x64-gpu_cuda12-{ver}.tgz")
                            }
                        }
                        _ => unreachable!(),
                    };
                    Ok((ver, name))
                }
                OrtDownloadFlavor::None => unreachable!(),
            }
        }
        ("linux", "aarch64") => {
            let modern_glibc = linux_glibc_ver
                .map_or(true, |v| crate::ort_runtime::linux_supports_ort_1_31(Some(v)));
            match flavor {
                OrtDownloadFlavor::Cpu | OrtDownloadFlavor::Auto => {
                    let ver = if modern_glibc {
                        ORT_RELEASE_VERSION
                    } else {
                        ORT_LINUX_COMPAT_VERSION
                    };
                    Ok((ver, format!("onnxruntime-linux-aarch64-{ver}.tgz")))
                }
                OrtDownloadFlavor::Cuda12
                | OrtDownloadFlavor::Cuda13
                | OrtDownloadFlavor::CudaAuto => Err(
                    "Gói ONNX Runtime Linux ARM64 dựng sẵn hiện chỉ hỗ trợ CPU (`--ort auto` / `--ort cpu`); nếu dùng Jetson/ARM64 GPU hãy trỏ `ORT_DYLIB_PATH`."
                        .to_string(),
                ),
                OrtDownloadFlavor::None => unreachable!(),
            }
        }
        ("macos", "aarch64") => match flavor {
            OrtDownloadFlavor::Cpu | OrtDownloadFlavor::Auto => {
                let ver = if crate::ort_runtime::macos_supports_coreml_14_4(macos_ver) {
                    ORT_RELEASE_VERSION
                } else {
                    ORT_MACOS_COMPAT_VERSION
                };
                Ok((ver, format!("onnxruntime-osx-arm64-{ver}.tgz")))
            }
            OrtDownloadFlavor::Cuda12
            | OrtDownloadFlavor::Cuda13
            | OrtDownloadFlavor::CudaAuto => Err(
                "macOS không hỗ trợ gói ONNX Runtime CUDA; hãy dùng `--ort cpu` hoặc `--ort auto`."
                    .to_string(),
            ),
            OrtDownloadFlavor::None => unreachable!(),
        },
        ("macos", "x86_64") => match flavor {
            OrtDownloadFlavor::Cpu | OrtDownloadFlavor::Auto => {
                let ver = if crate::ort_runtime::macos_supports_coreml_14_4(macos_ver) {
                    ORT_MACOS_X86_64_VERSION
                } else {
                    ORT_MACOS_COMPAT_VERSION
                };
                Ok((ver, format!("onnxruntime-osx-x86_64-{ver}.tgz")))
            }
            OrtDownloadFlavor::Cuda12
            | OrtDownloadFlavor::Cuda13
            | OrtDownloadFlavor::CudaAuto => Err(
                "macOS không hỗ trợ gói ONNX Runtime CUDA; hãy dùng `--ort cpu` hoặc `--ort auto`."
                    .to_string(),
            ),
            OrtDownloadFlavor::None => unreachable!(),
        },
        _ => Err(
            "Không có gói ONNX Runtime tự động cho kiến trúc CPU/HĐH này; hãy thiết lập ORT_DYLIB_PATH."
                .to_string(),
        ),
    }
}

fn ort_release_asset(
    home: &Path,
    flavor: OrtDownloadFlavor,
) -> Result<(&'static str, String), String> {
    ort_release_asset_for_target(
        std::env::consts::OS,
        std::env::consts::ARCH,
        flavor,
        crate::ort_runtime::detect_macos_version(),
        crate::ort_runtime::detect_linux_glibc_version(),
        crate::ort_runtime::detect_installed_cuda_major(home),
    )
}

fn is_ort_runtime_file(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    lower.contains("onnxruntime")
        && (lower.ends_with(".dll")
            || lower.ends_with(".so")
            || lower.contains(".so.")
            || lower.ends_with(".dylib"))
}

/// Pure-Rust ZIP extractor (Stored=0 & Deflate=8 via `flate2`) pulling ONNX Runtime
/// shared libraries directly into `runtime_dir` with zero external tools.
fn extract_ort_from_zip(zip_bytes: &[u8], runtime_dir: &Path) -> Result<Vec<String>, String> {
    if zip_bytes.len() < 22 {
        return Err("Tệp ZIP ONNX Runtime bị hỏng (quá ngắn).".to_string());
    }
    let search_start = zip_bytes.len().saturating_sub(65_557);
    let mut eocd_pos: Option<usize> = None;
    for pos in (search_start..=zip_bytes.len() - 22).rev() {
        if &zip_bytes[pos..pos + 4] == b"PK\x05\x06" {
            eocd_pos = Some(pos);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "Không tìm thấy EOCD trong tệp ZIP ONNX Runtime.".to_string())?;
    let total_entries = u16::from_le_bytes([zip_bytes[eocd + 10], zip_bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip_bytes[eocd + 16],
        zip_bytes[eocd + 17],
        zip_bytes[eocd + 18],
        zip_bytes[eocd + 19],
    ]) as usize;

    let mut extracted = Vec::new();
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if pos + 46 > zip_bytes.len() || &zip_bytes[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16::from_le_bytes([zip_bytes[pos + 10], zip_bytes[pos + 11]]);
        let comp_size = u32::from_le_bytes([
            zip_bytes[pos + 20],
            zip_bytes[pos + 21],
            zip_bytes[pos + 22],
            zip_bytes[pos + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([zip_bytes[pos + 28], zip_bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip_bytes[pos + 30], zip_bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([zip_bytes[pos + 32], zip_bytes[pos + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            zip_bytes[pos + 42],
            zip_bytes[pos + 43],
            zip_bytes[pos + 44],
            zip_bytes[pos + 45],
        ]) as usize;
        let name = std::str::from_utf8(&zip_bytes[pos + 46..pos + 46 + name_len])
            .unwrap_or("")
            .to_string();
        pos += 46 + name_len + extra_len + comment_len;

        let base_name = name.rsplit('/').next().unwrap_or("");
        if base_name.is_empty() || !is_ort_runtime_file(base_name) {
            continue;
        }
        if local_off + 30 > zip_bytes.len() || &zip_bytes[local_off..local_off + 4] != b"PK\x03\x04" {
            continue;
        }
        let l_name_len =
            u16::from_le_bytes([zip_bytes[local_off + 26], zip_bytes[local_off + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([zip_bytes[local_off + 28], zip_bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start.saturating_add(comp_size);
        if data_end > zip_bytes.len() {
            return Err(format!("ZIP entry `{base_name}` vượt quá kích thước tệp."));
        }
        let slice = &zip_bytes[data_start..data_end];
        let out_bytes: Vec<u8> = match method {
            0 => slice.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(slice);
                let mut buf = Vec::new();
                std::io::Read::read_to_end(&mut dec, &mut buf)
                    .map_err(|e| format!("Lỗi giải nén DEFLATE `{base_name}`: {e}"))?;
                buf
            }
            other => {
                return Err(format!(
                    "Không hỗ trợ phương thức nén ZIP ({other}) cho `{base_name}`."
                ));
            }
        };
        let dest = runtime_dir.join(base_name);
        std::fs::write(&dest, &out_bytes)
            .map_err(|e| format!("Không ghi được {}: {e}", dest.display()))?;
        extracted.push(base_name.to_string());
    }
    Ok(extracted)
}

fn clean_existing_ort_files(runtime_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(runtime_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if is_ort_runtime_file(name_str) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn extract_ort_from_tgz(tgz_path: &Path, runtime_dir: &Path) -> Result<Vec<String>, String> {
    let file = std::fs::File::open(tgz_path)
        .map_err(|e| format!("Không mở được gói tgz ONNX Runtime: {e}"))?;
    let gz = GzDecoder::new(file);
    let mut archive = tar::Archive::new(gz);
    let mut extracted = Vec::new();
    let entries = archive
        .entries()
        .map_err(|e| format!("Không đọc được mục trong tgz ONNX Runtime: {e}"))?;
    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("Lỗi mục tar ONNX Runtime: {e}"))?;
        let path = entry
            .path()
            .map_err(|e| format!("Lỗi tên tệp trong tar: {e}"))?;
        let lower_path = path.to_string_lossy().to_ascii_lowercase();
        if lower_path.contains(".dsym") || lower_path.contains("testdata") {
            continue;
        }
        let base_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if base_name.is_empty()
            || !is_ort_runtime_file(&base_name)
            || !entry.header().entry_type().is_file()
        {
            continue;
        }
        let dest = runtime_dir.join(&base_name);
        let mut out_file = std::fs::File::create(&dest)
            .map_err(|e| format!("Không tạo được {}: {e}", dest.display()))?;
        std::io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Không giải nén được {}: {e}", dest.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o755));
        }
        extracted.push(base_name);
    }
    #[cfg(target_os = "macos")]
    {
        let link_path = runtime_dir.join("libonnxruntime.dylib");
        if !link_path.exists() {
            if let Some(ver_name) = extracted.iter().find(|n| {
                let l = n.to_ascii_lowercase();
                l.starts_with("libonnxruntime.") && l.ends_with(".dylib") && l != "libonnxruntime.dylib"
            }) {
                let _ = std::fs::remove_file(&link_path);
                let _ = std::os::unix::fs::symlink(ver_name, &link_path);
            }
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(ver_name) = extracted.iter().find(|n| {
            let l = n.to_ascii_lowercase();
            l.starts_with("libonnxruntime.so.") && !l.contains("providers_")
        }) {
            let link_so1 = runtime_dir.join("libonnxruntime.so.1");
            if ver_name != "libonnxruntime.so.1" {
                let _ = std::fs::remove_file(&link_so1);
                let _ = std::os::unix::fs::symlink(ver_name, &link_so1);
            }
            let link_so = runtime_dir.join("libonnxruntime.so");
            let _ = std::fs::remove_file(&link_so);
            let target_for_so = if link_so1.exists() {
                "libonnxruntime.so.1"
            } else {
                ver_name.as_str()
            };
            let _ = std::os::unix::fs::symlink(target_for_so, &link_so);
        }
    }
    Ok(extracted)
}

async fn ensure_ort_runtime_downloaded(
    client: &reqwest::Client,
    home: &Path,
    flavor: OrtDownloadFlavor,
) -> Result<Vec<String>, String> {
    if flavor == OrtDownloadFlavor::None {
        return Ok(Vec::new());
    }
    let (ort_ver, asset) = ort_release_asset(home, flavor)?;
    if flavor == OrtDownloadFlavor::Auto {
        if std::env::var("ORT_DYLIB_PATH")
            .ok()
            .map(|p| PathBuf::from(p.trim()).is_file())
            .unwrap_or(false)
        {
            return Ok(Vec::new());
        }
        if cfg!(target_os = "macos") {
            let expected = home
                .join("runtime")
                .join(format!("libonnxruntime.{ort_ver}.dylib"));
            if expected.is_file() {
                return Ok(Vec::new());
            }
        } else if cfg!(target_os = "linux") {
            let expected = home
                .join("runtime")
                .join(format!("libonnxruntime.so.{ort_ver}"));
            if expected.is_file() {
                return Ok(Vec::new());
            }
        } else if crate::ort_runtime::resolve_onnxruntime_lib(home).is_some() {
            return Ok(Vec::new());
        }
    }
    let runtime_dir = home.join("runtime");
    std::fs::create_dir_all(&runtime_dir)
        .map_err(|e| format!("Không tạo được thư mục runtime/: {e}"))?;
    let url = format!(
        "https://github.com/microsoft/onnxruntime/releases/download/v{ort_ver}/{asset}"
    );
    eprintln!("[download] ONNX Runtime v{ort_ver} :: {asset}");
    let archive_path = runtime_dir.join(format!("{asset}.download"));
    let _ = download_url_streaming(client, &url, &archive_path, None).await?;
    clean_existing_ort_files(&runtime_dir);
    let extracted = if asset.ends_with(".zip") {
        let bytes = std::fs::read(&archive_path)
            .map_err(|e| format!("Không đọc được tệp ZIP tạm: {e}"))?;
        extract_ort_from_zip(&bytes, &runtime_dir)?
    } else {
        extract_ort_from_tgz(&archive_path, &runtime_dir)?
    };
    let _ = std::fs::remove_file(&archive_path);
    if extracted.is_empty() {
        return Err(format!(
            "Không tìm thấy thư viện onnxruntime bên trong gói {asset}."
        ));
    }
    Ok(extracted)
}

async fn discover_custom_hf_repo_files(
    client: &reqwest::Client,
    hf_base: &str,
    repo: &str,
    rev: &str,
    backend: BackendPreference,
    include_clone: bool,
    token: Option<&str>,
) -> Result<(Vec<String>, bool, bool, bool), String> {
    let api_url = format!("{hf_base}/api/models/{repo}/tree/{rev}?recursive=true");
    let mut req = client.get(&api_url);
    if let Some(tok) = token.filter(|s| !s.is_empty()) {
        req = req.header("Authorization", format!("Bearer {tok}"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Lỗi truy vấn HuggingFace API {api_url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "HTTP {} khi truy vấn danh sách tệp của repo `{repo}` (nếu là Gated/Private repo, hãy truyền --hf-token).",
            resp.status()
        ));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| format!("Lỗi đọc phản hồi HF API: {e}"))?;
    let items: Value = serde_json::from_str(&body)
        .map_err(|e| format!("Phản hồi HF API lỗi JSON: {e}"))?;
    let paths: Vec<String> = items
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter(|x| x.get("type").and_then(Value::as_str) == Some("file"))
                .filter_map(|x| x.get("path").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let has = |p: &str| paths.iter().any(|x| x == p);

    // Returns (files_to_download, needs_candle_moss, needs_onnx_moss, needs_ort)
    if has("vector_estimator.onnx") && has("codec_decoder.onnx") {
        let mut files: Vec<String> = NANO_CORE_FILES.iter().map(|s| (*s).to_string()).collect();
        if include_clone {
            for f in NANO_CLONE_FILES {
                if has(f) {
                    files.push((*f).to_string());
                }
            }
        }
        return Ok((files, false, false, true));
    }

    let prefer_onnx = backend == BackendPreference::Onnx;
    if !prefer_onnx {
        if has("update/model.safetensors") {
            let mut files: Vec<String> = BASE_CANDLE_FILES
                .iter()
                .filter(|f| has(f))
                .map(|s| (*s).to_string())
                .collect();
            if !files.iter().any(|f| f == "update/model.safetensors") {
                files.push("update/model.safetensors".to_string());
            }
            if include_clone {
                for f in CLONE_AUX_FILES {
                    if has(f) {
                        files.push((*f).to_string());
                    }
                }
            }
            return Ok((files, true, false, include_clone));
        }
        if has("model.safetensors") {
            let mut files = vec!["model.safetensors".to_string()];
            for f in ["config.json", "tokenizer.json", "special_tokens_map.json", "tokenizer_config.json"] {
                if has(f) {
                    files.push(f.to_string());
                }
            }
            if include_clone {
                for f in CLONE_AUX_FILES {
                    if has(f) {
                        files.push((*f).to_string());
                    }
                }
            }
            return Ok((files, true, false, include_clone));
        }
        if let Some(gguf) = paths
            .iter()
            .find(|p| p.ends_with(".gguf") && p.to_ascii_lowercase().contains("q8"))
            .or_else(|| paths.iter().find(|p| p.ends_with(".gguf")))
        {
            return Ok((vec![gguf.clone()], false, false, include_clone));
        }
    }

    if has("onnx_update/vieneu_prefill.onnx") {
        let files: Vec<String> = BASE_MODEL_FILES
            .iter()
            .filter(|f| has(f))
            .map(|s| (*s).to_string())
            .collect();
        return Ok((files, false, true, true));
    }
    if has("onnx_int8/vieneu_prefill.onnx") {
        let files: Vec<String> = paths
            .iter()
            .filter(|p| p.starts_with("onnx_int8/") || *p == "speaker_encoder.onnx" || *p == "denoiser.onnx")
            .cloned()
            .collect();
        return Ok((files, false, true, true));
    }

    Err(format!(
        "Repo `{repo}` không chứa tệp checkpoint VieNeu hợp lệ (`update/model.safetensors`, `model.safetensors`, `*.gguf`, `onnx_update/`, hoặc `vector_estimator.onnx`)."
    ))
}

/// Downloads VieNeu-TTS checkpoints (`base`, `q8` GGUF, `enhanced`, `nano`, or any custom
/// HuggingFace fine-tune repo), matching MOSS codec, `sea_g2p.bin`, voice catalogs, and
/// ONNX Runtime (ONLY when ONNX / Nano / voice cloning / explicit `--ort` is requested).
pub async fn download_models_with_options(
    home: &Path,
    opts: &DownloadOptions,
) -> Result<Value, String> {
    let models_root = home.join("models");
    std::fs::create_dir_all(&models_root)
        .map_err(|e| format!("Không tạo được thư mục models: {e}"))?;

    let use_onnx_turbo = opts.backend == BackendPreference::Onnx;
    if opts.include_base || opts.include_enhanced {
        crate::ort_runtime::emit_base_env_warnings_once(true, use_onnx_turbo);
    }

    // Guardrail: `enhanced` is a Gated Repo on HuggingFace; require HF_TOKEN if missing locally.
    if opts.include_enhanced {
        let enh_dir = default_enhanced_checkpoint_dir(home);
        let check_files: &[&str] = if use_onnx_turbo {
            ENHANCED_MODEL_FILES
        } else {
            ENHANCED_CANDLE_FILES
        };
        let needs_download = check_files.iter().any(|rel| {
            !enh_dir
                .join(rel.replace('/', std::path::MAIN_SEPARATOR_STR))
                .is_file()
        });
        if needs_download
            && opts
                .hf_token
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
        {
            return Err(format!(
                "Model `enhanced` ({VOICE_MODEL_ENHANCED}) là repo giới hạn quyền truy cập (Gated Repo) trên HuggingFace.\n\
                 Vui lòng thực hiện 3 bước sau:\n\
                 1. Đăng nhập HuggingFace và bấm Accept/Agree tại: https://huggingface.co/{VOICE_MODEL_ENHANCED}\n\
                 2. Tạo Access Token (quyền Read) tại: https://huggingface.co/settings/tokens\n\
                 3. Tải lại bằng: vieneu download --model enhanced --hf-token hf_xxx (hoặc đặt biến môi trường HF_TOKEN=hf_xxx).\n\
                 Hoặc dùng model gốc miễn phí (không cần token): vieneu download --model base"
            ));
        }
    }

    // No total timeout: a 300 MB+ checkpoint over a slow proxy can legitimately take longer
    // than 15 minutes. Stalls are caught by the per-read timeout and then resumed.
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(std::time::Duration::from_secs(120))
        .user_agent("VieNeu-TTS-Rust/0.2")
        .build()
        .map_err(|e| format!("Không khởi tạo HTTP client: {e}"))?;

    let hf_base = opts.hf_endpoint.trim_end_matches('/');

    // Plan checkpoint & codec specs first so we know whether ONNX Runtime is actually needed.
    let mut specs: Vec<(String, String, PathBuf, Vec<String>)> = Vec::new();
    let mut need_candle_moss = false;
    let mut need_onnx_moss = false;
    let mut need_ort = use_onnx_turbo
        || opts.include_nano
        || opts.include_clone_assets
        || opts.explicit_ort_requested;
    let mut need_turbo_voices = opts.include_base
        || opts.include_enhanced
        || opts.include_q8_gguf
        || opts.custom_hf_repo.is_some();

    if opts.include_enhanced {
        if use_onnx_turbo {
            specs.push((
                VOICE_MODEL_ENHANCED.to_string(),
                VOICE_ENHANCED_REVISION.to_string(),
                default_enhanced_checkpoint_dir(home),
                ENHANCED_MODEL_FILES.iter().map(|s| (*s).to_string()).collect(),
            ));
            need_onnx_moss = true;
        } else {
            let mut files: Vec<String> = ENHANCED_CANDLE_FILES
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            if opts.include_clone_assets {
                files.extend(CLONE_AUX_FILES.iter().map(|s| (*s).to_string()));
            }
            specs.push((
                VOICE_MODEL_ENHANCED.to_string(),
                "main".to_string(),
                default_enhanced_checkpoint_dir(home),
                files,
            ));
            need_candle_moss = true;
        }
    }

    if opts.include_base {
        if use_onnx_turbo {
            specs.push((
                VOICE_MODEL.to_string(),
                VOICE_REVISION.to_string(),
                default_base_checkpoint_dir(home),
                BASE_MODEL_FILES.iter().map(|s| (*s).to_string()).collect(),
            ));
            need_onnx_moss = true;
        } else {
            let mut files: Vec<String> = BASE_CANDLE_FILES
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            if opts.include_clone_assets {
                files.extend(CLONE_AUX_FILES.iter().map(|s| (*s).to_string()));
            }
            specs.push((
                VOICE_MODEL.to_string(),
                "main".to_string(),
                default_base_checkpoint_dir(home),
                files,
            ));
            need_candle_moss = true;
        }
    }

    if opts.include_q8_gguf {
        let mut files = vec![GGUF_Q8_REL_PATH.to_string()];
        if opts.include_clone_assets {
            files.extend(CLONE_AUX_FILES.iter().map(|s| (*s).to_string()));
        }
        specs.push((
            VOICE_MODEL.to_string(),
            "main".to_string(),
            default_base_checkpoint_dir(home),
            files,
        ));
    }

    if opts.include_nano {
        let mut files: Vec<String> = NANO_CORE_FILES.iter().map(|s| (*s).to_string()).collect();
        if opts.include_clone_assets {
            files.extend(NANO_CLONE_FILES.iter().map(|s| (*s).to_string()));
        }
        specs.push((
            NANO_MODEL_REPO.to_string(),
            "main".to_string(),
            default_nano_checkpoint_dir(home),
            files,
        ));
    }

    if let Some(ref custom_repo) = opts.custom_hf_repo {
        let rev = opts
            .custom_hf_rev
            .clone()
            .unwrap_or_else(|| "main".to_string());
        let (files, c_moss, o_moss, c_ort) = discover_custom_hf_repo_files(
            &client,
            hf_base,
            custom_repo,
            &rev,
            opts.backend,
            opts.include_clone_assets,
            opts.hf_token.as_deref(),
        )
        .await?;
        let slug = custom_repo.replace('/', "--");
        specs.push((custom_repo.clone(), rev, models_root.join(slug), files));
        need_candle_moss |= c_moss;
        need_onnx_moss |= o_moss;
        need_ort |= c_ort;
        need_turbo_voices = true;
    }

    if need_candle_moss {
        specs.push((
            CODEC_CANDLE_REPO.to_string(),
            "main".to_string(),
            default_codec_dir(home),
            CODEC_CANDLE_FILES.iter().map(|s| (*s).to_string()).collect(),
        ));
    }
    if need_onnx_moss {
        specs.push((
            CODEC_REPO.to_string(),
            CODEC_REVISION.to_string(),
            default_codec_dir(home),
            CODEC_MODEL_FILES.iter().map(|s| (*s).to_string()).collect(),
        ));
    }

    // 1. Ensure ONNX Runtime shared library ONLY when ONNX / Nano / clone / explicit `--ort` is needed
    let ort_extracted = if need_ort && opts.ort_flavor != OrtDownloadFlavor::None {
        ensure_ort_runtime_downloaded(&client, home, opts.ort_flavor).await?
    } else {
        Vec::new()
    };

    // 2. Ensure `models/voices_v3_turbo.json` and/or `models/voices_v3_nano.json`
    if need_turbo_voices {
        let voices_dest = models_root.join("voices_v3_turbo.json");
        let bundled = home.join("assets").join("voices_v3_turbo.json");
        if bundled.is_file() {
            let should_copy = if !voices_dest.is_file() {
                true
            } else {
                let cur_n = load_preset_voice_infos_from_file(&voices_dest)
                    .map(|v| v.len())
                    .unwrap_or(0);
                let bundled_n = load_preset_voice_infos_from_file(&bundled)
                    .map(|v| v.len())
                    .unwrap_or(0);
                bundled_n > cur_n
            };
            if should_copy {
                std::fs::copy(&bundled, &voices_dest).map_err(|e| {
                    format!("Không sao chép được assets/voices_v3_turbo.json: {e}")
                })?;
            }
        } else if !voices_dest.is_file() {
            eprintln!("[download] voices_v3_turbo.json");
            let _ =
                download_url_streaming(&client, VOICES_JSON_FALLBACK_URL, &voices_dest, None)
                    .await?;
        }
    }
    if opts.include_nano {
        let nano_voices_dest = models_root.join("voices_v3_nano.json");
        if !nano_voices_dest.is_file() {
            let bundled = home.join("assets").join("voices_v3_nano.json");
            if bundled.is_file() {
                std::fs::copy(&bundled, &nano_voices_dest)
                    .map_err(|e| format!("Không sao chép được assets/voices_v3_nano.json: {e}"))?;
            } else {
                eprintln!("[download] voices_v3_nano.json");
                let _ = download_url_streaming(
                    &client,
                    VOICES_NANO_FALLBACK_URL,
                    &nano_voices_dest,
                    None,
                )
                .await?;
            }
        }
    }

    // 3. Ensure `models/sea_g2p.bin`
    let g2p_dest = models_root.join("sea_g2p.bin");
    if !g2p_dest.is_file() {
        let mut last_err = String::new();
        let mut ok = false;
        for url in SEA_G2P_URLS {
            eprintln!("[download] sea_g2p.bin <- {url}");
            match download_url_streaming(&client, url, &g2p_dest, None).await {
                Ok(_) => {
                    ok = true;
                    break;
                }
                Err(e) => {
                    eprintln!("[download]   lỗi: {e}");
                    last_err = e;
                }
            }
        }
        if !ok {
            return Err(format!("Không tải được sea_g2p.bin: {last_err}"));
        }
    }

    // 4. Download selected HuggingFace checkpoints + MOSS codec
    let mut manifest_files: Vec<Value> = Vec::new();
    for (repo, rev, target_dir, rel_files) in specs {
        std::fs::create_dir_all(&target_dir)
            .map_err(|e| format!("Không tạo được thư mục model: {e}"))?;
        for rel in rel_files {
            let dest = target_dir.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
            let (bytes_len, digest) = if dest.is_file() {
                sha256_file_hex(&dest)?
            } else {
                let url = format!("{hf_base}/{repo}/resolve/{rev}/{rel}");
                eprintln!("[download] {repo} :: {rel}");
                download_url_streaming(&client, &url, &dest, opts.hf_token.as_deref()).await?
            };
            let rel_to_models = dest
                .strip_prefix(&models_root)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| dest.to_string_lossy().to_string());
            manifest_files.push(json!({
                "repo": repo,
                "revision": rev,
                "path": rel_to_models,
                "bytes": bytes_len,
                "sha256": digest,
            }));
        }
    }

    let manifest = json!({
        "hfEndpoint": hf_base,
        "backend": opts.backend.as_str(),
        "enhancedModel": VOICE_MODEL_ENHANCED,
        "baseModel": VOICE_MODEL,
        "nanoModel": NANO_MODEL_REPO,
        "codecCandleRepo": CODEC_CANDLE_REPO,
        "codecOnnxRepo": CODEC_REPO,
        "ortVersion": active_ort_release_version(),
        "ortExtracted": ort_extracted,
        "sampleRate": if opts.include_nano && !need_turbo_voices { NANO_SAMPLE_RATE } else { VOICE_SAMPLE_RATE },
        "verifiedAt": Utc::now().to_rfc3339(),
        "files": manifest_files,
    });
    let tmp = models_root.join("manifest.tmp");
    let pretty = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, pretty).map_err(|e| format!("Không ghi được manifest.tmp: {e}"))?;
    std::fs::rename(&tmp, models_root.join("manifest.json"))
        .map_err(|e| format!("Không ghi được manifest.json: {e}"))?;
    Ok(manifest)
}

/// Convenience wrapper for [`download_models_with_options`].
pub async fn download_models(
    home: &Path,
    include_enhanced: bool,
    include_base: bool,
) -> Result<Value, String> {
    let opts = DownloadOptions {
        include_enhanced,
        include_base,
        ..DownloadOptions::default()
    };
    download_models_with_options(home, &opts).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ort_runtime::resolve_home;

    fn workspace_home() -> PathBuf {
        resolve_home(None)
    }

    #[test]
    fn test_ci_default_is_base_and_gated_enhanced_requires_token() {
        assert_eq!(ModelVariant::default(), ModelVariant::Base);
        let def = DownloadOptions::default();
        assert!(def.include_base);
        assert!(!def.include_enhanced);

        let empty_home = std::env::temp_dir().join(format!("vieneu-gated-test-{}", uuid::Uuid::new_v4()));
        let opts = DownloadOptions {
            include_enhanced: true,
            include_base: false,
            hf_token: None,
            ort_flavor: OrtDownloadFlavor::None,
            ..DownloadOptions::default()
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt
            .block_on(download_models_with_options(&empty_home, &opts))
            .expect_err("downloading gated enhanced without HF_TOKEN must fail with clear message");
        let _ = std::fs::remove_dir_all(&empty_home);
        assert!(err.contains("Accept") && err.contains("HF_TOKEN"), "unexpected error: {err}");
    }

    #[test]
    fn test_ci_25_preset_voices_metadata_and_unique_slugs() {
        assert_eq!(vietnamese_to_slug("Hải Đăng"), "hai_dang");
        assert_eq!(vietnamese_to_slug("Thiền Tâm Đức"), "thien_tam_duc");
        assert_eq!(vietnamese_to_slug("Đức Trí"), "duc_tri");
        assert_eq!(vietnamese_to_slug("Mỹ Duyên"), "my_duyen");

        let home = workspace_home();
        let catalog = load_preset_voice_catalog(&home).expect("load bundled 33 voices");
        assert_eq!(catalog.len(), 33, "expected 33 built-in voices");
        let mut slugs = std::collections::HashSet::new();
        for info in &catalog {
            assert!(slugs.insert(info.id.clone()), "duplicate voice slug: {}", info.id);
            assert!(!info.region.is_empty(), "missing region on {}", info.name);
            assert!(!info.gender.is_empty(), "missing gender on {}", info.name);
            assert!(!info.style.is_empty(), "missing style on {}", info.name);
            assert!(info.code_frames > 0, "missing RVQ code frames on {}", info.name);
        }
        assert!(catalog[0].featured == Some(1));
        assert!(catalog.iter().any(|v| v.name == "Hải Đăng" && v.is_default));

        let expected_new = [
            ("Bảo Trang", "bao_trang", "baotrang"),
            ("Gia Huy", "gia_huy", "giahuy"),
            ("Hà My", "ha_my", "hamy"),
            ("Hữu Đức", "huu_duc", "huuduc"),
            ("Kim Oanh", "kim_oanh", "kimoanh"),
            ("Mai Chi", "mai_chi", "maichi"),
            ("Quang Minh", "quang_minh", "quangminh"),
            ("Tiến Đạt", "tien_dat", "tiendat"),
        ];
        for (name, slug, alias) in expected_new {
            let found = catalog
                .iter()
                .find(|v| v.name == name)
                .unwrap_or_else(|| panic!("missing new built-in voice: {name}"));
            assert_eq!(found.id, slug, "unexpected slug for {name}");
            assert!(
                found.aliases.iter().any(|a| a == alias),
                "missing alias `{alias}` on {name}"
            );
        }
    }

    #[test]
    fn test_bundled_assets_voices_not_shadowed_by_stale_models_voices() {
        let ws = workspace_home();
        let bundled_src = ws.join("assets").join("voices_v3_turbo.json");
        let temp_home = std::env::temp_dir().join(format!(
            "vieneu_voices_merge_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_home);
        std::fs::create_dir_all(temp_home.join("assets")).expect("create temp assets");
        std::fs::create_dir_all(temp_home.join("models")).expect("create temp models");
        std::fs::copy(
            &bundled_src,
            temp_home.join("assets").join("voices_v3_turbo.json"),
        )
        .expect("copy bundled 33 voices");

        // Write a stale models/voices_v3_turbo.json with only 2 old voices + 1 extra custom voice
        let zero_emb = vec![0.0f32; 192];
        let zero_codes = vec![vec![0i64; 16]];
        let stale_json = serde_json::json!({
            "meta": {"count": 3},
            "default_voice": "Hải Đăng",
            "presets": {
                "Hải Đăng": {
                    "description": "Old stale metadata",
                    "gender": "male",
                    "region": "Bắc",
                    "style": "tu_nhien",
                    "speaker_emb": zero_emb,
                    "codes": zero_codes
                },
                "Trúc Ly": {
                    "description": "Old stale metadata",
                    "gender": "female",
                    "region": "Bắc",
                    "style": "tu_nhien",
                    "speaker_emb": zero_emb,
                    "codes": zero_codes
                },
                "Giọng Tùy Chỉnh": {
                    "description": "Nam · Trung · Phong cách tự nhiên",
                    "gender": "male",
                    "region": "Trung",
                    "style": "tu_nhien",
                    "speaker_emb": zero_emb,
                    "codes": zero_codes
                }
            }
        });
        std::fs::write(
            temp_home.join("models").join("voices_v3_turbo.json"),
            serde_json::to_string(&stale_json).unwrap(),
        )
        .expect("write stale models voices");

        let catalog = load_preset_voice_catalog(&temp_home).expect("load merged catalog");
        let _ = std::fs::remove_dir_all(&temp_home);

        assert_eq!(catalog.len(), 34, "expected 33 bundled + 1 custom extra voice");
        assert!(catalog.iter().any(|v| v.name == "Bảo Trang"));
        assert!(catalog.iter().any(|v| v.name == "Giọng Tùy Chỉnh"));
        let hai_dang = catalog.iter().find(|v| v.name == "Hải Đăng").unwrap();
        assert_ne!(
            hai_dang.description, "Old stale metadata",
            "bundled assets metadata must win over stale models metadata"
        );
    }

    #[test]
    fn test_ci_chunking_emotions_and_frame_caps() {
        let punc = apply_punc_norm("Xin chào — thế giới… “Tuyệt vời”!");
        assert!(punc.contains("Xin chào"));
        let sents = split_into_sentences("Câu thứ nhất rất rõ ràng. Câu thứ hai ngắn gọn! Còn câu thứ ba?");
        assert_eq!(sents.len(), 3);
        let chunks = pack_sentences_into_chunks(&sents, 45);
        assert!(chunks.len() >= 2);

        let ph = "zˈaːɜ ˈɛɜt̪ pˈe nˈam tʃˈam hˈom nˈaj lˌaː2 bˈoɜn ŋˈi2n.";
        assert!(syllable_count(ph) >= 8);
        assert!(max_expected_frames(ph) >= 40);

        let codes = vec![vec![1, 2, 3], vec![ENCODER_PAD_CODE, 0, 0]];
        let stripped = strip_encoder_pad_frame(codes);
        assert_eq!(stripped.len(), 1);
    }

    #[test]
    fn test_ci_bpe_tokenizer_minimal() {
        let tmp = std::env::temp_dir().join(format!("vieneu-tok-ci-{}.json", uuid::Uuid::new_v4()));
        let fixture = json!({
            "model": {
                "vocab": {
                    "a": 1,
                    "b": 2,
                    "ab": 3,
                    "<|emotion_1|>": 10
                },
                "merges": ["a b"]
            },
            "added_tokens": [
                { "id": 10, "content": "<|emotion_1|>", "special": true }
            ]
        });
        std::fs::write(&tmp, fixture.to_string()).expect("write fixture tokenizer");
        let tok = VieNeuTokenizer::from_file(&tmp).expect("load fixture tokenizer");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(tok.encode("ab<|emotion_1|>a"), vec![3, 10, 1]);
    }

    #[test]
    fn test_ci_wav_io_and_resampler_roundtrip() {
        let sr = 16_000u32;
        let samples: Vec<f32> = (0..1600)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32)).sin() * 0.5)
            .collect();
        let tmp = std::env::temp_dir().join(format!("vieneu-wav-ci-{}.wav", uuid::Uuid::new_v4()));
        write_wav_pcm16_mono(&tmp, &samples, sr).expect("write wav");
        let (decoded, dec_sr) =
            read_wav_any_mono_f32(&std::env::temp_dir(), &tmp).expect("read wav");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(dec_sr, sr);
        assert_eq!(decoded.len(), samples.len());
        let max_err = samples
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "PCM16 round-trip error too large: {max_err}");

        let resampled = resample_sinc_mono(&decoded, sr, VOICE_SAMPLE_RATE);
        assert!((resampled.len() as isize - 4800).abs() <= 4);

        let (frames, feats) = kaldi_fbank(&decoded, 80, KaldiWindow::Povey);
        assert!(frames >= 5 && feats.len() == frames * 80);
    }

    #[test]
    fn test_ci_ort_release_asset_and_dylib_discovery() {
        assert_eq!(
            crate::ort_runtime::parse_macos_version_str("11.7.10"),
            Some((11, 7))
        );
        assert_eq!(
            crate::ort_runtime::parse_macos_version_str("13.6.7\n"),
            Some((13, 6))
        );
        assert_eq!(
            crate::ort_runtime::parse_macos_version_str("14.3.1"),
            Some((14, 3))
        );
        assert_eq!(
            crate::ort_runtime::parse_macos_version_str("14.4"),
            Some((14, 4))
        );
        assert_eq!(
            crate::ort_runtime::parse_macos_version_str("15.3.2"),
            Some((15, 3))
        );
        assert_eq!(
            crate::ort_runtime::parse_macos_version_str("26.0"),
            Some((26, 0))
        );
        assert!(!crate::ort_runtime::macos_supports_coreml_14_4(None));
        assert!(!crate::ort_runtime::macos_supports_coreml_14_4(Some((11, 7))));
        assert!(!crate::ort_runtime::macos_supports_coreml_14_4(Some((13, 6))));
        assert!(!crate::ort_runtime::macos_supports_coreml_14_4(Some((14, 3))));
        assert!(crate::ort_runtime::macos_supports_coreml_14_4(Some((14, 4))));
        assert!(crate::ort_runtime::macos_supports_coreml_14_4(Some((15, 3))));
        assert!(crate::ort_runtime::macos_supports_coreml_14_4(Some((26, 0))));

        assert_eq!(
            crate::ort_runtime::parse_glibc_version_str("2.27"),
            Some((2, 27))
        );
        assert_eq!(
            crate::ort_runtime::parse_glibc_version_str("2.35\n"),
            Some((2, 35))
        );
        assert_eq!(
            crate::ort_runtime::parse_glibc_version_str(
                "ldd (Ubuntu GLIBC 2.39-0ubuntu8.13) 2.39"
            ),
            Some((2, 39))
        );
        assert!(!crate::ort_runtime::linux_supports_ort_1_31(None));
        assert!(!crate::ort_runtime::linux_supports_ort_1_31(Some((2, 17))));
        assert!(!crate::ort_runtime::linux_supports_ort_1_31(Some((2, 27))));
        assert!(crate::ort_runtime::linux_supports_ort_1_31(Some((2, 28))));
        assert!(crate::ort_runtime::linux_supports_ort_1_31(Some((2, 31))));
        assert!(crate::ort_runtime::linux_supports_ort_1_31(Some((2, 35))));
        assert!(crate::ort_runtime::linux_supports_ort_1_31(Some((2, 39))));
        assert!(crate::ort_runtime::linux_supports_ort_1_31(Some((2, 43))));

        assert_eq!(
            ort_release_asset_for_target(
                "windows",
                "x86_64",
                OrtDownloadFlavor::Auto,
                None,
                None,
                None
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-win-x64-{ORT_RELEASE_VERSION}.zip")
            )
        );
        assert_eq!(
            ort_release_asset_for_target(
                "windows",
                "x86_64",
                OrtDownloadFlavor::Cuda12,
                None,
                None,
                None
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-win-x64-gpu_cuda12-{ORT_RELEASE_VERSION}.zip")
            )
        );
        assert_eq!(
            ort_release_asset_for_target(
                "windows",
                "x86_64",
                OrtDownloadFlavor::CudaAuto,
                None,
                None,
                Some(12)
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-win-x64-gpu_cuda12-{ORT_RELEASE_VERSION}.zip")
            )
        );
        assert_eq!(
            ort_release_asset_for_target(
                "windows",
                "x86_64",
                OrtDownloadFlavor::CudaAuto,
                None,
                None,
                None
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-win-x64-gpu_cuda13-{ORT_RELEASE_VERSION}.zip")
            )
        );

        // Linux x86_64: glibc >= 2.28 -> 1.31.1; glibc < 2.28 -> 1.19.2 compat
        assert_eq!(
            ort_release_asset_for_target(
                "linux",
                "x86_64",
                OrtDownloadFlavor::Auto,
                None,
                Some((2, 35)),
                None
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-linux-x64-{ORT_RELEASE_VERSION}.tgz")
            )
        );
        assert_eq!(
            ort_release_asset_for_target(
                "linux",
                "x86_64",
                OrtDownloadFlavor::Auto,
                None,
                Some((2, 27)),
                None
            )
            .unwrap(),
            (
                ORT_LINUX_COMPAT_VERSION,
                format!("onnxruntime-linux-x64-{ORT_LINUX_COMPAT_VERSION}.tgz")
            )
        );
        assert_eq!(
            ort_release_asset_for_target(
                "linux",
                "x86_64",
                OrtDownloadFlavor::CudaAuto,
                None,
                Some((2, 35)),
                None
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-linux-x64-gpu_cuda12-{ORT_RELEASE_VERSION}.tgz")
            )
        );
        assert_eq!(
            ort_release_asset_for_target(
                "linux",
                "x86_64",
                OrtDownloadFlavor::CudaAuto,
                None,
                Some((2, 39)),
                Some(13)
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-linux-x64-gpu_cuda13-{ORT_RELEASE_VERSION}.tgz")
            )
        );
        assert!(
            ort_release_asset_for_target(
                "linux",
                "x86_64",
                OrtDownloadFlavor::Cuda12,
                None,
                Some((2, 27)),
                None
            )
            .is_err()
        );

        // Linux ARM64 (aarch64): glibc >= 2.28 -> 1.31.1; glibc < 2.28 -> 1.19.2; CUDA rejected cleanly
        assert_eq!(
            ort_release_asset_for_target(
                "linux",
                "aarch64",
                OrtDownloadFlavor::Auto,
                None,
                Some((2, 35)),
                None
            )
            .unwrap(),
            (
                ORT_RELEASE_VERSION,
                format!("onnxruntime-linux-aarch64-{ORT_RELEASE_VERSION}.tgz")
            )
        );
        assert_eq!(
            ort_release_asset_for_target(
                "linux",
                "aarch64",
                OrtDownloadFlavor::Auto,
                None,
                Some((2, 27)),
                None
            )
            .unwrap(),
            (
                ORT_LINUX_COMPAT_VERSION,
                format!("onnxruntime-linux-aarch64-{ORT_LINUX_COMPAT_VERSION}.tgz")
            )
        );
        assert!(
            ort_release_asset_for_target(
                "linux",
                "aarch64",
                OrtDownloadFlavor::CudaAuto,
                None,
                Some((2, 35)),
                None
            )
            .is_err()
        );

        // macOS ARM64: < 14.4 or unknown -> 1.19.2 safe compat; >= 14.4 -> 1.31.1
        for old_ver in [None, Some((13, 6)), Some((14, 3))] {
            assert_eq!(
                ort_release_asset_for_target(
                    "macos",
                    "aarch64",
                    OrtDownloadFlavor::Auto,
                    old_ver,
                    None,
                    None
                )
                .unwrap(),
                (
                    ORT_MACOS_COMPAT_VERSION,
                    format!("onnxruntime-osx-arm64-{ORT_MACOS_COMPAT_VERSION}.tgz")
                )
            );
        }
        for modern_ver in [Some((14, 4)), Some((15, 2)), Some((26, 0))] {
            assert_eq!(
                ort_release_asset_for_target(
                    "macos",
                    "aarch64",
                    OrtDownloadFlavor::Auto,
                    modern_ver,
                    None,
                    None
                )
                .unwrap(),
                (
                    ORT_RELEASE_VERSION,
                    format!("onnxruntime-osx-arm64-{ORT_RELEASE_VERSION}.tgz")
                )
            );
        }

        // macOS Intel x86_64: < 14.4 or unknown -> 1.19.2 safe compat; >= 14.4 -> 1.23.2
        for old_ver in [None, Some((12, 7)), Some((14, 3))] {
            assert_eq!(
                ort_release_asset_for_target(
                    "macos",
                    "x86_64",
                    OrtDownloadFlavor::Auto,
                    old_ver,
                    None,
                    None
                )
                .unwrap(),
                (
                    ORT_MACOS_COMPAT_VERSION,
                    format!("onnxruntime-osx-x86_64-{ORT_MACOS_COMPAT_VERSION}.tgz")
                )
            );
        }
        for modern_ver in [Some((14, 4)), Some((15, 1))] {
            assert_eq!(
                ort_release_asset_for_target(
                    "macos",
                    "x86_64",
                    OrtDownloadFlavor::Auto,
                    modern_ver,
                    None,
                    None
                )
                .unwrap(),
                (
                    ORT_MACOS_X86_64_VERSION,
                    format!("onnxruntime-osx-x86_64-{ORT_MACOS_X86_64_VERSION}.tgz")
                )
            );
        }

        assert!(ort_release_asset_for_target(
            "macos",
            "x86_64",
            OrtDownloadFlavor::Cuda12,
            Some((15, 0)),
            None,
            None
        )
        .is_err());
        assert!(ort_release_asset_for_target(
            "macos",
            "aarch64",
            OrtDownloadFlavor::CudaAuto,
            Some((15, 0)),
            None,
            None
        )
        .is_err());
        assert!(ort_release_asset_for_target(
            "windows",
            "x86_64",
            OrtDownloadFlavor::None,
            None,
            None,
            None
        )
        .is_err());

        assert_eq!(
            OrtDownloadFlavor::from_label("cuda").unwrap(),
            OrtDownloadFlavor::CudaAuto
        );
        assert_eq!(
            OrtDownloadFlavor::from_label("cuda12").unwrap(),
            OrtDownloadFlavor::Cuda12
        );
        assert_eq!(
            OrtDownloadFlavor::from_label("cuda13").unwrap(),
            OrtDownloadFlavor::Cuda13
        );

        assert!(crate::ort_runtime::is_versioned_unix_ort_lib(
            "libonnxruntime.1.19.2.dylib",
            "macos"
        ));
        assert!(crate::ort_runtime::is_versioned_unix_ort_lib(
            "libonnxruntime.1.23.2.dylib",
            "macos"
        ));
        assert!(crate::ort_runtime::is_versioned_unix_ort_lib(
            "libonnxruntime.so.1.31.1",
            "linux"
        ));
        assert!(!crate::ort_runtime::is_versioned_unix_ort_lib(
            "libonnxruntime_providers_cuda.so",
            "linux"
        ));

        let tmp_home =
            std::env::temp_dir().join(format!("vieneu-ort-discover-{}", uuid::Uuid::new_v4()));
        let rt_dir = tmp_home.join("runtime");
        std::fs::create_dir_all(&rt_dir).expect("create temp runtime dir");
        let dummy_name = if cfg!(target_os = "windows") {
            "onnxruntime.dll"
        } else if cfg!(target_os = "macos") {
            "libonnxruntime.1.19.2.dylib"
        } else {
            "libonnxruntime.so.1.31.1"
        };
        let dummy_lib = rt_dir.join(dummy_name);
        std::fs::write(&dummy_lib, b"stub").expect("write dummy ort lib");
        let resolved = crate::ort_runtime::resolve_onnxruntime_lib(&tmp_home);
        let _ = std::fs::remove_dir_all(&tmp_home);
        assert_eq!(resolved, Some(dummy_lib));
    }

    #[test]
    fn test_ci_resolve_ffmpeg_accepts_dynamic_linux_size_binary() {
        let tmp_home =
            std::env::temp_dir().join(format!("vieneu-ffmpeg-test-{}", uuid::Uuid::new_v4()));
        let rt_dir = tmp_home.join("runtime");
        std::fs::create_dir_all(&rt_dir).expect("create temp runtime dir");
        let bin_name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
        let fake_ffmpeg = rt_dir.join(bin_name);
        // ~300 KB mimics dynamically-linked `/usr/bin/ffmpeg` on Ubuntu 22.04/24.04 (< 1 MB)
        std::fs::write(&fake_ffmpeg, vec![0x7fu8; 301_544]).expect("write fake ffmpeg");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&fake_ffmpeg, std::fs::Permissions::from_mode(0o755))
                .expect("chmod +x fake ffmpeg");
        }
        let resolved = crate::ort_runtime::resolve_ffmpeg(&tmp_home);
        let _ = std::fs::remove_dir_all(&tmp_home);
        assert_eq!(resolved, Some(fake_ffmpeg));
    }

    #[test]
    fn test_sea_g2p_and_tokenizer_parity() {
        let home = workspace_home();
        let Some(dict) = resolve_sea_g2p_dict(&home) else {
            return;
        };
        let tok_path = default_enhanced_checkpoint_dir(&home)
            .join("onnx_update")
            .join("tokenizer.json");
        if !tok_path.is_file() {
            return;
        }
        let g2p = SeaG2pPipeline::open(&dict).expect("open SeaG2pPipeline");

        let sample = "Giá SP500 hôm nay là 4.200,5 điểm. [cười] Tuyệt vời!";
        let (chunks, gaps) = normalize_to_chunks_v3_with_gaps(&g2p, sample, 180, 20);
        assert_eq!(
            chunks,
            vec!["giá ét pê năm trăm hôm nay là bốn nghìn hai trăm phẩy năm điểm. <|emotion_1|> tuyệt vời!"]
        );
        assert!(gaps.is_empty());

        let ph = phonemize_text_with_emotions(&g2p, &chunks[0]);
        assert_eq!(
            ph,
            "zˈaːɜ ˈɛɜt̪ pˈe nˈam tʃˈam hˈom nˈaj lˌaː2 bˈoɜn ŋˈi2n hˈaːj tʃˈam fˈəɪ4 nˈam ɗˈiɛ4m. <|emotion_1|> t̪wˈiɛ6t̪ vˈəː2j!"
        );
        assert!(syllable_count(&ph) >= 8);
        assert!(max_expected_frames(&ph) >= 40);

        let tok = VieNeuTokenizer::from_file(&tok_path).expect("load tokenizer.json");
        let ids = tok.encode(&ph);
        let expected_ids: Vec<i64> = vec![
            166, 325, 141, 327, 311, 76, 325, 310, 311, 160, 330, 355, 325, 145, 353, 325, 141,
            153, 358, 319, 325, 141, 153, 347, 325, 155, 153, 353, 325, 141, 150, 351, 326, 141,
            327, 94, 342, 325, 155, 311, 154, 76, 303, 325, 149, 94, 154, 347, 325, 141, 327, 150,
            358, 319, 325, 141, 153, 346, 325, 308, 314, 96, 353, 325, 141, 153, 76, 307, 325, 149,
            310, 96, 153, 90, 76, 9, 358, 330, 163, 325, 149, 310, 98, 160, 330, 360, 325, 308,
            327, 94, 150, 77,
        ];
        assert_eq!(ids, expected_ids);
    }

    #[test]
    fn test_adaptive_denoise_gate() {
        let raw = vec![1.0f32, 0.0, 0.0, 0.0];
        let close = vec![0.98f32, 0.15, 0.0, 0.0];
        let mid = vec![0.90f32, 0.43, 0.0, 0.0];
        let warped = vec![0.75f32, 0.66, 0.0, 0.0];
        assert_eq!(
            decide_adaptive_denoise(&raw, &close).0,
            AdaptiveDenoiseAction::Accept
        );
        assert_eq!(
            decide_adaptive_denoise(&raw, &mid).0,
            AdaptiveDenoiseAction::Blend
        );
        assert_eq!(
            decide_adaptive_denoise(&raw, &warped).0,
            AdaptiveDenoiseAction::Bypass
        );
    }

    #[test]
    fn test_standalone_enhanced_preset_streaming_and_profile_cloning() {
        let home = workspace_home();
        let ckpt = default_enhanced_checkpoint_dir(&home);
        let codec = default_codec_dir(&home);
        if !ckpt.join("onnx_update").is_dir() || !codec.is_dir() {
            return;
        }
        let mut engine = VieNeuEngine::load_variant(&home, &ModelVariant::Enhanced, 6, true)
            .expect("load Enhanced VieNeuEngine");
        assert!(engine.list_preset_voices().len() >= 20);
        let preset = engine
            .resolve_preset_voice(Some("Hải Đăng"))
            .expect("preset Hải Đăng")
            .clone();
        assert_eq!(preset.speaker_emb.len(), 192);

        let mut rng = StdRng::seed_from_u64(42);
        let params = SynthParams {
            babble_retries: 1,
            ..SynthParams::default()
        };

        // 1. Batch preset synthesis
        let wav = engine
            .infer_text(
                "Xin chào, đây là giọng đọc tiếng Việt chạy hoàn toàn độc lập bằng Rust.",
                &preset.speaker_emb,
                preset.codes.as_deref(),
                &params,
                false,
                &mut rng,
            )
            .expect("batch synthesis");
        let dur_s = wav.len() as f64 / VOICE_SAMPLE_RATE as f64;
        assert!((1.0..=15.0).contains(&dur_s), "unexpected duration: {dur_s:.2}s");
        assert!(wav.iter().all(|x| x.is_finite()));
        let rms = (wav.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / wav.len() as f64)
            .sqrt();
        assert!(rms > 0.005, "preset waveform too quiet: rms={rms}");

        // 2. Streaming synthesis (MOSS decode_step)
        let mut streamed_chunks = 0usize;
        let mut streamed_samples = 0usize;
        let mut rng_s = StdRng::seed_from_u64(42);
        engine
            .infer_stream_text(
                "Xin chào, đây là giọng đọc tiếng Việt chạy hoàn toàn độc lập bằng Rust.",
                &preset.speaker_emb,
                preset.codes.as_deref(),
                &params,
                &mut rng_s,
                |chunk| {
                    if !chunk.is_empty() {
                        streamed_chunks += 1;
                        streamed_samples += chunk.len();
                    }
                    Ok(())
                },
            )
            .expect("streaming synthesis");
        assert!(streamed_chunks >= 2);
        let stream_dur_s = streamed_samples as f64 / VOICE_SAMPLE_RATE as f64;
        assert!((1.0..=15.0).contains(&stream_dur_s));

        // 3. Zero-shot Voice Cloning + VoiceProfile JSON round-trip + SECS check
        let tmp_ref = std::env::temp_dir().join("vieneu-rs-test-ref.wav");
        let tmp_profile = std::env::temp_dir().join("vieneu-rs-test-profile.json");
        write_wav_pcm16_mono(&tmp_ref, &wav, VOICE_SAMPLE_RATE).expect("write temp ref wav");
        let profile = engine
            .enroll_voice_profile(&tmp_ref, "test-profile", true, true)
            .expect("enroll VoiceProfile");
        let _ = std::fs::remove_file(&tmp_ref);
        assert_eq!(profile.speaker_emb.len(), 192);
        assert!(profile.codes.as_ref().map(|c| !c.is_empty()).unwrap_or(false));

        profile.save_to_file(&tmp_profile).expect("save profile");
        let reloaded = VoiceProfile::load_from_file(&tmp_profile).expect("reload profile");
        let _ = std::fs::remove_file(&tmp_profile);
        assert_eq!(reloaded.name, "test-profile");
        assert_eq!(reloaded.speaker_emb.len(), 192);

        let mut rng_c = StdRng::seed_from_u64(19);
        let cloned_wav = engine
            .infer_text(
                "Đây là giọng nhân bản từ hồ sơ giọng nói độc lập.",
                &reloaded.speaker_emb,
                reloaded.codes.as_deref(),
                &params,
                true,
                &mut rng_c,
            )
            .expect("cloned synthesis");
        let secs = engine
            .measure_similarity_to_emb(&cloned_wav, VOICE_SAMPLE_RATE, &reloaded.speaker_emb)
            .expect("compute SECS");
        assert!(
            cloned_wav.len() >= 4800 && secs > 0.50,
            "cloned waveform weak: len={} secs={secs:.3}",
            cloned_wav.len()
        );
    }

    #[test]
    #[ignore = "requires locally downloaded base Candle + ONNX checkpoints"]
    fn test_candle_vs_onnx_numerical_parity() {
        let home = workspace_home();
        let base_dir = default_base_checkpoint_dir(&home);
        let codec_dir = default_codec_dir(&home);
        let gguf_path = default_q8_gguf_path(&home);

        // 1. Load real preset codes ("Hải Đăng") from assets/voices_v3_turbo.json
        let voices_path = resolve_preset_voices_json(&home).expect("voices_v3_turbo.json");
        let raw_v: Value =
            serde_json::from_str(&std::fs::read_to_string(&voices_path).unwrap()).unwrap();
        let raw_codes: Vec<Vec<i64>> = raw_v["presets"]["Hải Đăng"]["codes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap())
                    .collect()
            })
            .collect();
        let codes = strip_encoder_pad_frame(raw_codes);
        let subset = &codes[..codes.len().min(20)];

        // 2. Compare Candle MOSS (safetensors) decode_full vs streaming decode_step vs ONNX MOSS
        let moss_candle =
            MossAudioCodec::load_from_dir(&codec_dir, &candle_core::Device::Cpu).unwrap();
        let wav_candle_full = moss_candle.decode_full(subset).unwrap();
        let mut sess = moss_candle.new_decode_session();
        let mut wav_candle_stream = Vec::new();
        for ch in subset.chunks(4) {
            wav_candle_stream.extend_from_slice(&moss_candle.decode_step(&mut sess, ch).unwrap());
        }
        assert_eq!(wav_candle_full.len(), wav_candle_stream.len());
        let max_stream_diff = wav_candle_full
            .iter()
            .zip(&wav_candle_stream)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let mut onnx_eng = VieNeuEngine::load_variant_with_backend(
            &home,
            &ModelVariant::Base,
            BackendPreference::Onnx,
            4,
            false,
        )
        .unwrap();
        let wav_onnx = onnx_eng.decode_codes_full(subset).unwrap();
        assert_eq!(wav_candle_full.len(), wav_onnx.len());
        let pearson = |a: &[f32], b: &[f32]| -> f64 {
            let n = a.len() as f64;
            let ma: f64 = a.iter().map(|&x| x as f64).sum::<f64>() / n;
            let mb: f64 = b.iter().map(|&x| x as f64).sum::<f64>() / n;
            let mut num = 0.0;
            let mut da = 0.0;
            let mut db = 0.0;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let xa = (x as f64) - ma;
                let yb = (y as f64) - mb;
                num += xa * yb;
                da += xa * xa;
                db += yb * yb;
            }
            num / (da.sqrt() * db.sqrt() + 1e-12)
        };
        let r_moss = pearson(&wav_candle_full, &wav_onnx);

        // Also test GGUF MOSS (F16) vs ONNX MOSS
        let gguf = AudiocppGguf::from_file(&gguf_path).unwrap();
        let moss_gguf = MossAudioCodec::load_from_gguf(&gguf, &candle_core::Device::Cpu).unwrap();
        let wav_gguf = moss_gguf.decode_full(subset).unwrap();
        let r_moss_gguf = pearson(&wav_gguf, &wav_onnx);

        // 3. Compare MOSS Candle encode_wav_48k vs ONNX encode_ref_wav
        let enc_candle = moss_candle.encode_wav_48k(&wav_candle_full).unwrap();
        let enc_onnx = onnx_eng
            .encode_ref_wav(&wav_candle_full, VOICE_SAMPLE_RATE)
            .unwrap();
        let mut exact_match = 0usize;
        let mut total_codes = 0usize;
        for (rc, ro) in enc_candle.iter().zip(enc_onnx.iter()) {
            for (a, b) in rc.iter().zip(ro.iter()) {
                if a == b {
                    exact_match += 1;
                }
                total_codes += 1;
            }
        }
        let enc_acc = exact_match as f64 / total_codes.max(1) as f64;

        // 4. Compare CandleV3Turbo semantic_backbone prefill hidden state vs ONNX vieneu_prefill.onnx
        let (candle_turbo, _, _) =
            CandleV3Turbo::load_from_safetensors_dir(&base_dir, false).unwrap();
        let preset = onnx_eng.resolve_preset_voice(Some("Hải Đăng")).unwrap().clone();
        let ph = phonemize_text_with_emotions(onnx_eng.g2p(), "xin chào từ việt nam.");
        let anchor = onnx_eng.speaker_anchor(&preset.speaker_emb).unwrap();
        let rows = onnx_eng.build_rows(&ph, preset.codes.as_deref());
        let t_prompt = rows.len();
        let prompt_embeds = onnx_eng.embed_rows(&rows, anchor.as_deref());

        let mut sem_cache = candle_turbo.new_semantic_cache();
        let h_candle = candle_turbo
            .semantic_forward_last(&prompt_embeds, t_prompt, &mut sem_cache)
            .unwrap();

        let h_onnx = match &mut onnx_eng.core {
            EngineCore::OnnxTurbo { sess_pre, .. } => {
                let t_pre = Tensor::from_array((
                    [1usize, t_prompt, onnx_eng.cfg.hidden],
                    prompt_embeds.clone(),
                ))
                .unwrap();
                let pre_out = sess_pre
                    .run(vec![("inputs_embeds", SessionInputValue::from(t_pre))])
                    .unwrap();
                let (_, hid) = pre_out["hidden"].try_extract_tensor::<f32>().unwrap();
                hid[(t_prompt - 1) * onnx_eng.cfg.hidden..t_prompt * onnx_eng.cfg.hidden].to_vec()
            }
            _ => unreachable!(),
        };
        let cos_sem = cosine_similarity(&h_candle, &h_onnx);

        // Also compare GGUF Q8_0 semantic_backbone vs ONNX
        let (gguf_turbo, _, _) = CandleV3Turbo::load_from_gguf(&gguf, false).unwrap();
        let mut gguf_cache = gguf_turbo.new_semantic_cache();
        let h_gguf = gguf_turbo
            .semantic_forward_last(&prompt_embeds, t_prompt, &mut gguf_cache)
            .unwrap();
        let cos_sem_gguf = cosine_similarity(&h_gguf, &h_onnx);

        println!(
            "PARITY RESULTS:\n  MOSS Candle full vs stream max_diff = {max_stream_diff:.8}\n  MOSS Candle (safetensors) vs ONNX r = {r_moss:.6}\n  MOSS Candle (GGUF F16) vs ONNX r    = {r_moss_gguf:.6}\n  MOSS encode exact RVQ match         = {:.2}% ({exact_match}/{total_codes})\n  Qwen3 Backbone Candle vs ONNX cos   = {cos_sem:.6}\n  Qwen3 Backbone GGUF Q8 vs ONNX cos  = {cos_sem_gguf:.6}",
            enc_acc * 100.0
        );

        assert!(max_stream_diff < 1e-4, "stream drift: {max_stream_diff}");
        assert!(r_moss > 0.999, "MOSS safetensors correlation too low: {r_moss}");
        assert!(r_moss_gguf > 0.999, "MOSS GGUF correlation too low: {r_moss_gguf}");
        assert!(cos_sem > 0.999, "Qwen3 semantic backbone cosine too low: {cos_sem}");
        assert!(cos_sem_gguf > 0.99, "Qwen3 GGUF Q8 semantic cosine too low: {cos_sem_gguf}");
    }

    /// Host FP32 decode kernels (`fast_f32`) vs the plain Candle graph on the real FP32
    /// checkpoint: same weights, same math, only the summation order differs.
    #[test]
    #[ignore = "requires locally downloaded base Candle checkpoint + MOSS codec"]
    fn test_host_fp32_kernels_match_candle_graph() {
        fn max_abs_and_cos(a: &[f32], b: &[f32]) -> (f32, f64) {
            assert_eq!(a.len(), b.len());
            let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            (max, dot / (na * nb).max(1e-30))
        }

        let home = workspace_home();
        let base_dir = default_base_checkpoint_dir(&home);
        let codec_dir = default_codec_dir(&home);
        let (mut model, _, _) = CandleV3Turbo::load_from_safetensors_dir(&base_dir, false).unwrap();
        let h = model.cfg.hidden_size;
        let (tv, av) = (model.text_vocab, model.audio_vocab);
        let (text_emb, audio_emb) = (model.text_emb_f32.clone(), model.audio_emb_f32.clone());
        let text_row = |i: usize| text_emb[(i % tv) * h..(i % tv + 1) * h].to_vec();
        let audio_row = |ch: usize, i: usize| {
            let base = (ch * av + i % av) * h;
            audio_emb[base..base + h].to_vec()
        };

        // Semantic backbone: 24-token prefill + 8 decode steps.
        let t_prompt = 24usize;
        let prompt: Vec<f32> = (0..t_prompt).flat_map(|i| text_row(7 * i + 3)).collect();
        let steps: Vec<Vec<f32>> = (0..8).map(|i| audio_row(i % 16, 131 * i + 17)).collect();
        let run_semantic = |m: &CandleV3Turbo, token_by_token: bool| -> Vec<f32> {
            let mut cache = m.new_semantic_cache();
            let mut out = Vec::new();
            if token_by_token {
                for tok in prompt.chunks_exact(h) {
                    out = m.semantic_forward_last(tok, 1, &mut cache).unwrap();
                }
            } else {
                out = m.semantic_forward_last(&prompt, t_prompt, &mut cache).unwrap();
            }
            for s in &steps {
                out.extend(m.semantic_forward_last(s, 1, &mut cache).unwrap());
            }
            out
        };
        // Acoustic decoder: one full frame (2-token prefill + 15 codebook steps).
        let ac_first: Vec<f32> = text_row(11).into_iter().chain(text_row(5)).collect();
        let run_acoustic = |m: &CandleV3Turbo| -> Vec<f32> {
            let mut cache = m.new_acoustic_cache();
            let mut out = m.acoustic_forward(&ac_first, &[0, 1], &mut cache).unwrap();
            for ch in 1..m.cfg.n_vq {
                let emb = audio_row(ch - 1, 53 * ch + 9);
                out.extend(m.acoustic_forward(&emb, &[(ch + 1) as u32], &mut cache).unwrap());
            }
            out
        };

        assert!(!model.set_host_kernels(false));
        let sem_ref = run_semantic(&model, false);
        let ac_ref = run_acoustic(&model);
        assert!(model.set_host_kernels(true), "host kernels should be eligible on CPU FP32");
        let sem_host = run_semantic(&model, false); // Candle prefill + host steps
        let sem_host_only = run_semantic(&model, true); // host from an empty cache
        let ac_host = run_acoustic(&model);

        let (d1, c1) = max_abs_and_cos(&sem_ref, &sem_host);
        let (d2, c2) = max_abs_and_cos(&sem_ref, &sem_host_only);
        let (d3, c3) = max_abs_and_cos(&ac_ref, &ac_host);
        let scale = sem_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!("semantic  (prefill+host steps): max|d|={d1:.3e} cos={c1:.9} (max|x|={scale:.2})");
        println!("semantic  (host only)         : max|d|={d2:.3e} cos={c2:.9}");
        println!("acoustic  (host)              : max|d|={d3:.3e} cos={c3:.9}");
        assert!(c1 > 0.999_999 && c2 > 0.999_999 && c3 > 0.999_999);
        assert!(d1 < 2e-3 * scale.max(1.0) && d2 < 2e-3 * scale.max(1.0));

        // MOSS codec decoder: windowed host attention vs Candle masked attention.
        let moss = MossAudioCodec::load_from_dir(&codec_dir, &candle_core::Device::Cpu).unwrap();
        let frames: Vec<Vec<i64>> = (0..70usize)
            .map(|t| (0..16usize).map(|c| ((t * 37 + c * 101 + t * t * 3) % 1024) as i64).collect())
            .collect();
        crate::fast_f32::set_enabled(false);
        let wav_ref = moss.decode_full(&frames).unwrap();
        crate::fast_f32::set_enabled(true);
        let wav_host = moss.decode_full(&frames).unwrap();
        let (d4, c4) = max_abs_and_cos(&wav_ref, &wav_host);
        println!("MOSS decode (host attention)  : max|d|={d4:.3e} cos={c4:.9}");
        assert!(c4 > 0.999_99 && d4 < 1e-3);
    }
}
