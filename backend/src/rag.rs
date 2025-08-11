use candle_core::{Device, Tensor, IndexOp};
use candle_nn::{Activation, VarBuilder};
use candle_transformers::models::mistral::{Config as MistralConfig, Model as MistralModel};
use log::debug;
use std::{error::Error, path::{Path, PathBuf}};
use tokenizers::Tokenizer;

pub struct TokenizerHandle {
    tokenizer: Tokenizer,
}

impl TokenizerHandle {
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Ok(Self {
            tokenizer: Tokenizer::from_file(path)
                .map_err(|e| format!("Tokenizer load error: {e}"))?,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Box<dyn Error + Send + Sync>> {
        Ok(self.tokenizer.encode(text, true)?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, Box<dyn Error + Send + Sync>> {
        Ok(self.tokenizer.decode(ids, true)?)
    }

    pub fn end_id(&self) -> u32 {
        self.tokenizer
            .token_to_id("<|endoftext|>")
            .or_else(|| self.tokenizer.token_to_id("</s>"))
            .unwrap_or(2)
    }
}

pub struct VarBuilderHandle {
    inner: VarBuilder<'static>,
}

impl VarBuilderHandle {
    pub fn load(model_paths: &[PathBuf], device: &Device) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(model_paths, candle_core::DType::BF16, device)?
        };
        Ok(Self { inner: vb })
    }
    pub fn inner(&self) -> VarBuilder<'static> {
        self.inner.clone()
    }
}

pub struct MistralModelHandle {
    model: MistralModel,
    device: Device,
}

impl MistralModelHandle {
    pub fn init(vb: &VarBuilderHandle, device: &Device) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let config = MistralConfig {
            vocab_size: 32_768,
            hidden_size: 4096,
            intermediate_size: 14_336,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            max_position_embeddings: 32_768,
            rms_norm_eps: 1e-5,
            rope_theta: 1e4,
            head_dim: Some(128),
            hidden_act: Activation::Silu,
            sliding_window: None,
            use_flash_attn: false,
        };
        Ok(Self {
            model: MistralModel::new(&config, vb.inner())?,
            device: device.clone(),
        })
    }

    pub fn forward(&mut self, tokens: &Tensor, seq_len_offset: usize) -> Result<Tensor, Box<dyn Error + Send + Sync>> {
        Ok(self.model.forward(tokens, seq_len_offset)?)
    }

    /// Vide le cache KV avant une nouvelle requête pour éviter les mismatches
    pub fn clear_kv_cache(&mut self) {
        self.model.clear_kv_cache();
    }
}

pub fn pick_device() -> Device {
    Device::cuda_if_available(0).unwrap_or(Device::Cpu)
}

// ==================================================
// ================= RAG principal ==================
// ==================================================

use crate::index::IndexHandle;

const MAX_PROMPT_TOKENS: usize = 512;
const MAX_GENERATION_TOKENS: usize = 128; // réponse courte

/// Construit le prompt sous forme d'INST avec contexte & question
fn build_prompt(context: &[String], question: &str) -> String {
    format!(
        "<s>[INST] Voici des dossiers patients.
Tu es assistant médical francophone, réponds précisément et de manière concise à la question SANS rien inventer, cite uniquement le contexte.
Quand tu présentes une date (ex : 2025-07-06T15:32:20.000Z ou 2024-12-01), convertis-la toujours en format lisible pour un humain francophone, par exemple '6 juillet 2025'.
Contexte : {}
Question : {}
Réponse : [/INST]",
        context.join("\n"),
        question
    )
}

/// Pipeline complet : recherche, construction de prompt, génération
pub fn query_rag(
    query: &str,
    idx: &IndexHandle,
    mdl: &mut MistralModelHandle,
    tok: &TokenizerHandle,
) -> Result<String, Box<dyn Error + Send + Sync>> {
    debug!("Début de query_rag pour : {}", query);

    // Reset le cache pour une nouvelle séquence
    mdl.clear_kv_cache();

    // Recherche contextuelle
    let mut context_chunks = idx.search(query)?;
    debug!("Contexte récupéré : {} éléments", context_chunks.len());

    if context_chunks.is_empty() {
        return Ok("Aucun résultat trouvé.".into());
    }

    // Sélection de context selon budget tokens
    let mut kept: Vec<String> = Vec::new();
    for chunk in context_chunks.drain(..) {
        kept.push(chunk);
        let prompt_candidate = build_prompt(&kept, query);
        let tk_count = tok.encode(&prompt_candidate)?.len();
        if tk_count > MAX_PROMPT_TOKENS {
            kept.pop(); // retire celui qui fait dépasser
            break;
        }
    }
    let prompt = build_prompt(&kept, query);

    // ===== Génération =====
    let ids = tok.encode(&prompt)?;
    debug!("Prompt encodé, {} tokens", ids.len());

    let mut current = Tensor::from_vec(ids.clone(), (1, ids.len()), &mdl.device)?;
    let mut seq_len_offset = 0usize;

    // Première passe
    let _ = mdl.forward(&current, seq_len_offset)?;
    seq_len_offset += current.dim(1)?;

    current = Tensor::from_vec(vec![*ids.last().unwrap()], (1, 1), &mdl.device)?;

    let mut output_ids = Vec::<u32>::new();
    let end_id = tok.end_id();

    for _ in 0..MAX_GENERATION_TOKENS {
        let logits = mdl.forward(&current, seq_len_offset)?;
        let last = logits.i((logits.dim(0)? - 1, ..))?.squeeze(0)?;
        let next_id = last.argmax(0usize)?.to_scalar::<u32>()?;
        output_ids.push(next_id);

        if next_id == end_id {
            break;
        }

        seq_len_offset += 1;
        current = Tensor::from_vec(vec![next_id], (1, 1), &mdl.device)?;
    }

    let decoded = tok.decode(&output_ids)?.trim().to_string();
    Ok(decoded)
}
