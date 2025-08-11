use chrono::{DateTime, Utc};
use reqwest::Client;
use serde_json::Value;
use std::error::Error;

const FHIR_SERVER: &str = "http://localhost:8080/fhir";
const PAGE_SIZE: usize = 100;

async fn fetch_page(client: &Client, url: String) -> Result<(Vec<Value>, Option<String>), Box<dyn Error + Send + Sync>> {
    let resp = client
        .get(&url)
        .header("Accept", "application/fhir+json")
        .send()
        .await?
        .json::<Value>()
        .await?;

    let mut out = Vec::new();
    if let Some(entries) = resp["entry"].as_array() {
        for e in entries { out.push(e["resource"].clone()); }
    }
    let next = resp["link"].as_array()
        .and_then(|l| l.iter().find(|l| l["relation"] == "next"))
        .and_then(|l| l["url"].as_str())
        .map(|s| s.to_string());
    Ok((out, next))
}

pub const RES_TYPES: &[&str] = &["Patient", "Observation", "Condition", "Encounter", "MedicationRequest"];

pub async fn fetch_resources(since: Option<DateTime<Utc>>) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
    let client = Client::new();
    let mut all = Vec::new();
    for &t in RES_TYPES {
        let mut url = if let Some(ts) = since {
            format!("{FHIR_SERVER}/{t}?_since={}&_count={PAGE_SIZE}", ts.to_rfc3339())
        } else {
            format!("{FHIR_SERVER}/{t}?_count={PAGE_SIZE}")
        };
        loop {
            let (page, next) = fetch_page(&client, url).await?;
            all.extend(page);
            if let Some(n) = next { url = n; } else { break; }
        }
    }
    Ok(all)
}
