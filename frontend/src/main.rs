use yew::prelude::*;
use reqwasm::http::Request;
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use web_sys::{KeyboardEvent, MouseEvent, HtmlElement};

/// ----- structures échangées -----
#[derive(Serialize, Deserialize)]
struct QueryRequest { query: String } // Matches back-end expectation

#[derive(Serialize, Deserialize)]
struct PromptResponse { output: String } // Matches back-end response

/// ----- un message de chat -----
#[derive(Clone, PartialEq)]
struct ChatMessage { sender: String, content: String }

/// ----- state + reducer -----
#[derive(Clone, PartialEq)]
struct ChatState { messages: Vec<ChatMessage> }

enum ChatAction { Add(ChatMessage) }

impl Reducible for ChatState {
    type Action = ChatAction;
    fn reduce(self: Rc<Self>, action: Self::Action) -> Rc<Self> {
        match action {
            ChatAction::Add(msg) => {
                let mut next = (*self).clone();
                next.messages.push(msg);
                Rc::new(next)
            }
        }
    }
}

/// ----- composant racine -----
#[function_component(App)]
fn app() -> Html {
    let prompt = use_state(|| String::new());
    let chat = use_reducer(|| ChatState { messages: Vec::new() });

    // ref vers le conteneur pour l’auto-scroll
    let chat_ref = use_node_ref();

    /* --- auto-scroll quand messages change --- */
    {
        let chat_ref = chat_ref.clone();
        let list = chat.messages.clone();
        use_effect_with(list, move |_| {
            if let Some(div) = chat_ref.cast::<HtmlElement>() {
                div.set_scroll_top(div.scroll_height());
            }
            || ()
        });
    }

    /* --- mise à jour du champ --- */
    let on_prompt_change = {
        let prompt = prompt.clone();
        Callback::from(move |e: InputEvent| {
            let input: web_sys::HtmlInputElement = e.target_unchecked_into();
            prompt.set(input.value());
        })
    };

    /* --- fonction d’envoi (clic) --- */
    let send_prompt = {
        let prompt = prompt.clone();
        let chat = chat.clone();

        Callback::from(move |_e: MouseEvent| {
            let txt = (*prompt).trim().to_string();
            if txt.is_empty() { return; }

            chat.dispatch(ChatAction::Add(ChatMessage { sender: "Vous".into(), content: txt.clone() }));
            prompt.set(String::new());

            let chat_async = chat.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let req = QueryRequest { query: txt };
                let api_url = option_env!("API_URL").unwrap_or("http://localhost:8081");
                let url = format!("{}/query", api_url);
                let reply = match Request::post(&url)
                    .header("Content-Type", "application/json")
                    .body(serde_json::to_string(&req).unwrap())
                    .send()
                    .await
                {
                    Ok(r) => r.json::<PromptResponse>().await.map(|d| d.output).unwrap_or("❗ Parse error".into()),
                    Err(e) => format!("⚠️ Network error: {:?}", e), // More detailed error
                };
                chat_async.dispatch(ChatAction::Add(ChatMessage { sender: "Medical-Bot".into(), content: reply }));
            });
        })
    };

    /* --- touche Enter = clic --- */
    let on_enter = {
        let send = send_prompt.clone();
        Callback::from(move |e: KeyboardEvent| {
            if e.key() == "Enter" {
                send.emit(MouseEvent::new("click").unwrap());
            }
        })
    };

    /* -------- vue -------- */
    html! {
        <div class="chat-root">
            <div class="title-bar">{ "Medical-Bot by OrbitNet" }</div>

            <div class="chat-container" ref={chat_ref}>
                { for chat.messages.iter().map(|m| {
                    let class = if m.sender == "Vous" { "message user" } else { "message bot" };
                    html!{ <div class={class}><strong>{ format!("{}:", m.sender) }</strong><p>{ &m.content }</p></div> }
                })}
            </div>

            <div class="input-area">
                <input
                    type="text"
                    value={(*prompt).clone()}
                    placeholder="Posez votre question..."
                    oninput={on_prompt_change}
                    onkeypress={on_enter}
                />
                <button onclick={send_prompt}>{ "Envoi" }</button>
            </div>
        </div>
    }
}

/// point d’entrée
fn main() {
    yew::Renderer::<App>::new().render();
}
