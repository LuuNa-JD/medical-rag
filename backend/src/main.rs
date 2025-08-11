//! src/main.rs
mod fhir;
mod index;
mod rag;
mod rag_doc;

use actix_cors::Cors;
use actix_web::{web, App, HttpResponse, HttpServer, Responder};
use chrono::{DateTime, Utc};
use fhir::fetch_resources;
use index::{IndexHandle, SharedIndex};
use log::{debug, error, info, warn};
use parking_lot::Mutex;
use rag::{pick_device, query_rag, MistralModelHandle, TokenizerHandle, VarBuilderHandle};
use rag_doc::{resource_to_doc, PreparedDoc};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

/// ----------- DTO ---------------------
#[derive(Deserialize)]
struct QueryRequest {
    query: String,
}
#[derive(Serialize)]
struct PromptResponse {
    output: String,
}

/// ----------- State -------------------
struct AppState {
    last_sync: Arc<Mutex<DateTime<Utc>>>,
    model:     Arc<Mutex<MistralModelHandle>>,
    tokenizer: Arc<TokenizerHandle>,
    index:     SharedIndex,
}

fn snapshot_index(idx: &SharedIndex) -> IndexHandle { idx.lock().clone() }

/// ----------- /query ------------------
async fn query(
    req: web::Json<QueryRequest>,
    state: web::Data<AppState>,
) -> impl Responder {
    debug!("Requête : {}", req.query);

    let idx_snapshot = snapshot_index(&state.index);           // verrou bref

    // inférence dans le même thread → contexte CUDA préservé
    let answer = {
        let mut mdl = state.model.lock();
        query_rag(&req.query, &idx_snapshot, &mut *mdl, &state.tokenizer)
            .unwrap_or_else(|e| {
                error!("query_rag error: {e}");
                format!("Erreur : {e}")
            })
    };

    HttpResponse::Ok().json(PromptResponse { output: answer })
}

/// ----------- main --------------------
#[actix_web::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("debug"),
    )
    .init();

    println!("🔹 Téléchargement / chargement BGE-small en cours…");
    let _ = index::emb_model();
    println!("✅ BGE prêt");
    // 1. -------- Modèle & tokenizer ----
    let model_paths: Vec<PathBuf> = (1..=3)
        .map(|i| format!("models/model-0000{}-of-00003.safetensors", i).into())
        .collect();
    let tokenizer_path: PathBuf = "models/tokenizer.json".into();

    let device = pick_device();
    info!("GPU PICKED  : {:?}", device);

    let vb        = VarBuilderHandle::load(&model_paths, &device)?;
    let mut model = MistralModelHandle::init(&vb, &device)?;
    let tokenizer = Arc::new(TokenizerHandle::load(&tokenizer_path)?);

    // warm-up
    let dummy = IndexHandle::load_or_create("dummy")?;
    let _     = query_rag("ping", &dummy, &mut model, &tokenizer);
    let model = Arc::new(Mutex::new(model));

    // 2. -------- Index initial ----------
    let index: SharedIndex = Arc::new(Mutex::new(IndexHandle::load_or_create("index")?));
    let mut patient_map = HashMap::<String, String>::new();
    let initial_json = fetch_resources(None).await?;
    let mut docs     = Vec::<PreparedDoc>::new();
    for v in initial_json {
        if let Some(d) = resource_to_doc(&v, &mut patient_map) { docs.push(d); }
    }
    index.lock().add_documents(&docs)?;
    let last_sync = Arc::new(Mutex::new(Utc::now()));

    // 3. -------- Hot-sync 5 min ---------
    {
        let index_bg  = index.clone();
        let last_bg   = last_sync.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(300));
            loop {
                interval.tick().await;
                let since = *last_bg.lock();
                match fetch_resources(Some(since)).await {
                    Ok(jsons) if !jsons.is_empty() => {
                        *last_bg.lock() = Utc::now();

                        // -------- préparation des docs (pas de mutex) --
                        let mut pmap = HashMap::<String, String>::new();
                        let mut docs = Vec::<PreparedDoc>::new();
                        for v in jsons {
                            if let Some(d) = resource_to_doc(&v, &mut pmap) { docs.push(d); }
                        }

                        // -------- clone de l’index HORS verrou ----------
                        let idx_clone = {
                            let guard = index_bg.lock();   // verrou ultra-court
                            guard.clone()
                        };

                        info!("⏳ commit {} docs…", docs.len());
                        if let Err(e) = idx_clone.add_documents(&docs) {
                            warn!("Index update error: {e}");
                        } else {
                            info!("✅ Hot-sync : {} docs indexés", docs.len());
                        }
                    }
                    Ok(_) => {}             // rien de nouveau
                    Err(e) => warn!("Hot-sync fetch error: {e}"),
                }
            }
        });
    }

    // 4. -------- API web ----------------
    let state = web::Data::new(AppState {
        last_sync,
        model,
        tokenizer,
        index,
    });

    info!("➡  API sur http://localhost:8081");
    HttpServer::new(move || {
        App::new()
            .wrap(Cors::permissive())
            .app_data(state.clone())
            .route("/query", web::post().to(query))
    })
    .bind(("127.0.0.1", 8081))?
    .run()
    .await?;

    Ok(())
}
