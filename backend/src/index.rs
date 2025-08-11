use crate::rag_doc::PreparedDoc;
use log::{debug, error, info};
use parking_lot::Mutex;
use rayon::prelude::*;
use rust_bert::pipelines::sentence_embeddings::{SentenceEmbeddingsBuilder, SentenceEmbeddingsModel, SentenceEmbeddingsModelType};
use std::{error::Error, path::{Path, PathBuf}, sync::Arc};
use tantivy::{
    collector::TopDocs, doc, query::QueryParser, schema::{NamedFieldDocument, OwnedValue, Schema, SchemaBuilder, STORED, STRING, TEXT}, Document, Index, ReloadPolicy, TantivyDocument
};

pub fn emb_model() -> &'static Mutex<SentenceEmbeddingsModel> {
    use once_cell::sync::Lazy;
    static MODEL: Lazy<Mutex<SentenceEmbeddingsModel>> = Lazy::new(|| {
        let model = SentenceEmbeddingsBuilder::remote(SentenceEmbeddingsModelType::AllMiniLmL12V2)
            .create_model()
            .expect("download model");
        Mutex::new(model)
    });
    &MODEL
}

#[derive(Clone)]
pub struct IndexHandle {
    pub index: Index,
    pub schema: Schema,
    pub index_path: PathBuf,
}

pub fn create_schema() -> Schema {
    let mut b = SchemaBuilder::default();
    b.add_text_field("id", STRING | STORED);
    b.add_text_field("patientId", STRING | STORED); // ajouté
    b.add_text_field("patientName", STRING | STORED);
    b.add_text_field("resourceType", STRING | STORED);
    b.add_text_field("summary", TEXT | STORED);
    b.add_text_field("loincCode", STRING | STORED); // ajouté
    b.add_f64_field("valueNum", STORED | tantivy::schema::FAST); // ajouté
    b.add_text_field("unit", STRING | STORED); // ajouté
    b.add_text_field("birthDate", STRING | STORED);
    b.add_text_field("date", STRING | STORED);
    b.add_text_field("dateMonth", STRING | STORED);
    b.add_text_field("dateDay", STRING | STORED);
    b.add_text_field("raw", STORED);
    b.build()
}

impl IndexHandle {
    pub fn load_or_create(dir: &str) -> tantivy::Result<Self> {
        let p = Path::new(dir).to_path_buf();
        let schema = create_schema();
        let index = if p.join("meta.json").exists() {
            Index::open_in_dir(&p)?
        } else {
            std::fs::create_dir_all(&p)?;
            Index::create_in_dir(&p, schema.clone())?
        };
        Ok(Self { index, schema, index_path: p })
    }

    pub fn add_documents(&self, docs: &[PreparedDoc]) -> tantivy::Result<()> {
        if docs.is_empty() { return Ok(()); }
        info!("Indexation {} documents…", docs.len());

        let g = |n| self.schema.get_field(n).unwrap();
        let mut w = self.index.writer(50_000_000)?;
        docs.par_iter().for_each(|d| {
            if let Err(e) = w.add_document(doc!(
                g("id")          => d.id.as_str(),
                g("patientId")   => d.patient_id.as_deref().unwrap_or(""),
                g("patientName") => d.patient_name.as_str(),
                g("resourceType")=> d.resource_type.as_str(),
                g("summary")     => d.summary.as_str(),
                g("loincCode")   => d.loinc_code.as_deref().unwrap_or(""),
                g("valueNum")    => d.value_num.unwrap_or(-1.0),
                g("unit")        => d.unit.as_deref().unwrap_or(""),
                g("birthDate")   => d.birth.as_deref().unwrap_or(""),
                g("date")        => d.date.as_deref().unwrap_or(""),
                g("dateMonth")   => d.date_month.as_deref().unwrap_or(""),
                g("dateDay")     => d.date_day.as_deref().unwrap_or(""),
                g("raw")         => d.raw.as_str()
            )) { error!("add_document: {e}"); }
        });
        w.commit()?;
        Ok(())
    }
    /// Search intelligent : filtre patient si trouvé, rerank par BM25 puis embeddings
    pub fn search(&self, q: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        use regex::Regex;
        debug!("Recherche BM25 : {q}");
        let reader   = self.index.reader_builder()
                          .reload_policy(ReloadPolicy::Manual).try_into()?;
        let searcher = reader.searcher();

        // Recherche nom patient
        let re_nom = Regex::new(r"([A-Z][a-z]+ [A-Z][a-z]+)").ok();
        let patient_name = re_nom.as_ref()
            .and_then(|re| re.captures(q))
            .and_then(|cap| cap.get(1))
            .map(|m| m.as_str().to_string());

        // Recherche année
        let re_annee = Regex::new(r"(20[0-9]{2})").ok();
        let year = re_annee.as_ref()
            .and_then(|re| re.captures(q))
            .and_then(|cap| cap.get(1))
            .map(|m| m.as_str().to_string());

        let fields = vec!["summary", "patientName", "birthDate", "dateDay", "dateMonth", "id", "loincCode"];
        let qp_fields = fields.iter().map(|&n| self.schema.get_field(n).unwrap()).collect();
        let qp   = QueryParser::for_index(&self.index, qp_fields);

        // Nettoie la query pour éviter les erreurs Tantivy (optionnel mais utile)
        fn clean_query(q: &str) -> String {
            q.replace("'", " ").replace("?", " ").replace("\"", " ")
        }
        let cleaned_query = clean_query(q);

        let q_bm = qp.parse_query(&cleaned_query)?;
        let hits = searcher.search(&q_bm, &TopDocs::with_limit(25))?;

        let mut cand_txt = Vec::<String>::new();
        for (_, addr) in hits {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let named = doc.to_named_doc(&self.schema);

            // Filtrage patient nom (si on en a un)
            if let Some(ref nom) = patient_name {
                let doc_name = named.0.get("patientName").and_then(|v| v.first()).and_then(|v| match v { OwnedValue::Str(s) => Some(s), _ => None });
                if doc_name != Some(nom) { continue; }
            }
            // Filtrage année (si on en a une)
            if let Some(ref y) = year {
                // Laisse passer si summary contient l’année recherchée
                let doc_summary = named.0.get("summary").and_then(|v| v.first()).and_then(|v| match v { OwnedValue::Str(s) => Some(s), _ => None });
                if let Some(txt) = doc_summary {
                    if !txt.contains(y) { continue; }
                }
            }

            if let Some(OwnedValue::Str(s)) = named.0.get("summary").and_then(|v| v.first()) {
                cand_txt.push(s.clone());
            }
        }
        if cand_txt.is_empty() { return Ok(vec![]); }

        // Affichage debug du contexte récupéré
        debug!("🟢 context_chunks: {:?}", cand_txt);

        // Embeddings batch & cosine
        let model      = emb_model();
        let q_emb      = model.lock().encode(&[q])?[0].clone();
        let cand_embs  = model.lock().encode(&cand_txt)?;

        let mut scored: Vec<(f32,String)> = cand_txt.into_iter()
            .zip(cand_embs.into_iter())
            .map(|(text, emb)| (q_emb.iter().zip(emb).map(|(a,b)| a*b).sum(), text))
            .collect();

        scored.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap());
        Ok(scored.into_iter().take(5).map(|(_,s)| s).collect())
    }
}

// Regex simple pour extraire “patient-X”
fn extract_patient_id(q: &str) -> Option<String> {
    let re = regex::Regex::new(r"patient-([A-Za-z0-9]+)").ok()?;
    re.captures(q).and_then(|cap| cap.get(1)).map(|m| format!("patient-{}", m.as_str()))
}

pub type SharedIndex = Arc<Mutex<IndexHandle>>;
