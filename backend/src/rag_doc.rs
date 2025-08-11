use serde_json::Value;
use std::collections::HashMap;

#[derive(Clone)]
pub struct PreparedDoc {
    pub id: String,
    pub patient_id: Option<String>,
    pub patient_name: String,
    pub resource_type: String,
    pub summary: String,
    pub loinc_code: Option<String>,
    pub value_num: Option<f64>,
    pub unit: Option<String>,
    pub birth: Option<String>,
    pub date: Option<String>,
    pub date_month: Option<String>,
    pub date_day: Option<String>,
    pub raw: String,
}

static OBS_SYNONYMS: &[(&str, &str, &str)] = &[
    ("85354-9", "Blood pressure", "tension artérielle (TA)"),
    ("39156-5", "BMI", "indice IMC"),
    ("8867-4", "Heart rate", "fréquence cardiaque (FC)"),
    ("4548-4", "HbA1c", "hémoglobine glyquée (HbA1c)"),
    ("2093-3", "Cholesterol", "cholestérol total"),
];

fn ym(date: &str) -> Option<String> { date.get(..7).map(|s| s.to_string()) }
fn ymd(date: &str) -> Option<String> { date.get(..10).map(|s| s.to_string()) }

pub fn resource_to_doc(
    v: &Value,
    patient_map: &mut HashMap<String, String>,
) -> Option<PreparedDoc> {
    let rt = v["resourceType"].as_str()?.to_string();
    let id = v["id"].as_str().unwrap_or("unknown").to_string();
    let raw = serde_json::to_string(v).ok()?;

    // Patient
    if rt == "Patient" {
        let fam = v.pointer("/name/0/family").and_then(|x| x.as_str()).unwrap_or("");
        let giv = v.pointer("/name/0/given/0").and_then(|x| x.as_str()).unwrap_or("");
        let full = format!("{giv} {fam}").trim().to_string();
        patient_map.insert(id.clone(), full.clone());

        return Some(PreparedDoc {
            id: id.clone(),
            patient_id: Some(id.clone()),
            patient_name: full.clone(),
            resource_type: rt,
            summary: format!("Patient | {full} | id {id} | sexe {} | date de naissance {}",
                v["gender"].as_str().unwrap_or(""),
                v["birthDate"].as_str().unwrap_or("")),
            loinc_code: None,
            value_num: None,
            unit: None,
            birth: v["birthDate"].as_str().map(|s| s.to_string()),
            date: None,
            date_month: None,
            date_day: None,
            raw,
        });
    }

    // Extraction patient
    let subj = v.pointer("/subject/reference").and_then(|x| x.as_str());
    let (pid, pname) = if let Some(subj) = subj {
        let pid = subj.strip_prefix("Patient/").unwrap_or(subj);
        let pname = patient_map.get(pid).cloned().unwrap_or_else(|| pid.to_string());
        (pid.to_string(), pname)
    } else {
        ("unknown".to_string(), "Patient inconnu".to_string())
    };

    let loinc = v.pointer("/code/coding/0/code").and_then(|x| x.as_str()).map(|s| s.to_string());
    let value_num = v.pointer("/valueQuantity/value").and_then(|x| x.as_f64());
    let unit = v.pointer("/valueQuantity/unit").and_then(|x| x.as_str()).map(|s| s.to_string());
    let unit_str = unit.clone().unwrap_or_else(|| "".to_string());
    let dt = v["effectiveDateTime"].as_str().unwrap_or("");

    let summary = match rt.as_str() {
        "Observation" => {
            let code = loinc.as_deref().unwrap_or("");
            let disp_fr = OBS_SYNONYMS.iter()
                .find(|(c, _, _)| *c == code)
                .map(|&(_, _, fr)| fr)
                .unwrap_or_else(|| v.pointer("/code/coding/0/display").and_then(|x| x.as_str()).unwrap_or("observation"));
            let val = value_num.map(|f| format!("{:.1}", f)).unwrap_or_default();
            format!(
                "Résultat biologique | {pname} | {disp_fr} | LOINC {code} | valeur {val} {unit_str} | date {dt}"
            )
        }
        "Condition" => {
            let diag = v.pointer("/code/coding/0/display").and_then(|x| x.as_str()).unwrap_or("");
            let onset = v.pointer("/onsetDateTime").and_then(|x| x.as_str()).unwrap_or("");
            format!("Antécédent médical | {pname} | pathologie : {diag} | début {onset}")
        }
        "MedicationRequest" => format!(
            "Traitement en cours | {pname} | {} | actif",
            v.pointer("/medicationCodeableConcept/coding/0/display").and_then(|x| x.as_str()).unwrap_or("")
        ),
        "AllergyIntolerance" => format!(
            "Allergie connue | {pname} | {}",
            v.pointer("/code/text").and_then(|x| x.as_str()).unwrap_or("")
        ),
        "Procedure" => format!(
            "Acte médical | {pname} | {} | date {}",
            v.pointer("/code/text").and_then(|x| x.as_str()).unwrap_or(""),
            v.pointer("/performedDateTime").and_then(|x| x.as_str()).unwrap_or("")
        ),
        "Encounter" => format!(
            "Consultation médicale | {pname} | type {} | début {}",
            v.pointer("/class/code").and_then(|x| x.as_str()).unwrap_or(""),
            v.pointer("/period/start").and_then(|x| x.as_str()).unwrap_or("")
        ),
        _ => format!("{rt} | {pname} | id {id}"),
    };

    let date_iso = v.pointer("/effectiveDateTime")
        .or_else(|| v.pointer("/performedDateTime"))
        .or_else(|| v.pointer("/period/start"))
        .or_else(|| v.pointer("/onsetDateTime"))
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());

    Some(PreparedDoc {
        id,
        patient_id: Some(pid.clone()),
        patient_name: pname,
        resource_type: rt,
        summary,
        loinc_code: loinc,
        value_num,
        unit,
        birth: None,
        date: date_iso.clone(),
        date_month: date_iso.as_ref().and_then(|d| ym(d)),
        date_day: date_iso.as_ref().and_then(|d| ymd(d)),
        raw,
    })
}
