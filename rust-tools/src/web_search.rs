use crate::security::validate_and_resolve_public_url;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::OnceLock;
use std::time::Duration;

pub const ALLOWED_SEARCH_HOSTS: &[&str] = &[
    "www.bing.com",
    "fr.wikipedia.org",
    "en.wikipedia.org",
    "developer.mozilla.org",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebSearchOutput {
    pub query: String,
    pub strategy: String,
    pub engines_used: Vec<String>,
    pub results: Vec<SearchResultItem>,
    pub warnings: Vec<String>,
    pub rate_limited: bool,
}

pub fn is_allowed_search_host(host: &str) -> bool {
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    ALLOWED_SEARCH_HOSTS.contains(&h.as_str())
}

pub fn looks_like_bot_gate(status: u16, body: &str) -> bool {
    if matches!(status, 202 | 403 | 429) {
        return true;
    }
    let low = body.to_ascii_lowercase();
    let markers = [
        "are you a robot",
        "verify you are human",
        "unusual traffic",
        "challenge-platform",
        "captcha",
        "anomaly-modal",
    ];
    markers.iter().any(|m| low.contains(m))
}

fn extract_clean_keywords(query: &str) -> String {
    let stopwords = [
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou", "en", "au", "aux",
        "ce", "cet", "cette", "ces", "qu", "que", "qui", "quoi", "est", "sont", "c", "sur", "dans",
        "par", "pour", "avec", "sans", "moi", "toi", "nous", "vous", "leurs", "leur", "ses", "son",
        "sa", "mon", "ma", "mes", "ton", "ta", "tes", "peux", "tu", "cherche", "recherche", "trouve",
        "donne", "cite", "sources", "source", "liens", "lien", "web", "internet", "explique", "dis",
        "what", "is", "are", "the", "a", "an", "and", "of", "for", "with", "about", "search", "find",
    ];
    let normalized: String = query
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '.' || c == '-' || c == '+' { c } else { ' ' })
        .collect();
    let kept: Vec<&str> = normalized
        .split_whitespace()
        .filter(|w| {
            let low = w.to_ascii_lowercase();
            low.len() >= 2 && !stopwords.contains(&low.as_str())
        })
        .take(6)
        .collect();
    if kept.is_empty() {
        query.trim().to_string()
    } else {
        kept.join(" ")
    }
}

fn is_dictionary_noise(url: &str, raw_query: &str) -> bool {
    let ql = raw_query.to_ascii_lowercase();
    if ql.contains("définition") || ql.contains("definition") || ql.contains("dictionnaire") {
        return false;
    }
    let ul = url.to_ascii_lowercase();
    [
        "wiktionary.org",
        "larousse.fr/dictionnaires",
        "dictionnaire.lerobert.com",
        "lalanguefrancaise.com/dictionnaire",
    ]
    .iter()
    .any(|d| ul.contains(d))
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub fn unescape_html(input: &str) -> String {
    let mut s = input
        .replace("<![CDATA[", "")
        .replace("]]>", "")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ");
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    let re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());
    s = re.replace_all(&s, " ").to_string();
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn extract_rss_items(xml: &str, source: &str, limit: usize) -> Vec<SearchResultItem> {
    static ITEM_RE: OnceLock<Regex> = OnceLock::new();
    static TITLE_RE: OnceLock<Regex> = OnceLock::new();
    static LINK_RE: OnceLock<Regex> = OnceLock::new();
    static DESC_RE: OnceLock<Regex> = OnceLock::new();

    let item_re = ITEM_RE.get_or_init(|| Regex::new(r"(?is)<item\b[^>]*>(.*?)</item>").unwrap());
    let title_re = TITLE_RE.get_or_init(|| Regex::new(r"(?is)<title\b[^>]*>(.*?)</title>").unwrap());
    let link_re = LINK_RE.get_or_init(|| Regex::new(r"(?is)<link\b[^>]*>(.*?)</link>").unwrap());
    let desc_re =
        DESC_RE.get_or_init(|| Regex::new(r"(?is)<description\b[^>]*>(.*?)</description>").unwrap());

    let mut out = Vec::new();
    for cap in item_re.captures_iter(xml) {
        if out.len() >= limit {
            break;
        }
        let block = &cap[1];
        let title = title_re
            .captures(block)
            .map(|c| unescape_html(&c[1]))
            .unwrap_or_default();
        let url = link_re
            .captures(block)
            .map(|c| unescape_html(&c[1]))
            .unwrap_or_default();
        let snippet = desc_re
            .captures(block)
            .map(|c| unescape_html(&c[1]))
            .unwrap_or_default();
        if title.is_empty() || (!url.starts_with("https://") && !url.starts_with("http://")) {
            continue;
        }
        out.push(SearchResultItem {
            title: title.chars().take(140).collect(),
            url: url.chars().take(400).collect(),
            snippet: snippet.chars().take(280).collect(),
            source: source.to_string(),
        });
    }
    out
}

async fn fetch_whitelisted(raw_url: &str, accept: &str, ua: &str) -> Result<(u16, String), String> {
    let (parsed, host, addrs) = validate_and_resolve_public_url(raw_url)
        .await
        .map_err(|st| format!("SSRF/URL bloqué ({st})"))?;
    if !is_allowed_search_host(&host) {
        return Err(format!("Hôte hors whitelist recherche: {host}"));
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .redirect(reqwest::redirect::Policy::none())
        .resolve_to_addrs(&host, &addrs)
        .user_agent(ua)
        .build()
        .map_err(|e| format!("client build: {e}"))?;

    let resp = client
        .get(parsed)
        .header("Accept", accept)
        .header("Accept-Language", "fr-FR,fr;q=0.9,en;q=0.7")
        .send()
        .await
        .map_err(|e| format!("requête échouée: {e}"))?;
    let status = resp.status().as_u16();
    let bytes = resp.bytes().await.map_err(|e| format!("lecture corps: {e}"))?;
    let capped = &bytes[..bytes.len().min(131_072)];
    let text = String::from_utf8_lossy(capped).to_string();
    Ok((status, text))
}

async fn query_bing_rss(url: &str, label: &str, limit: usize) -> (Vec<SearchResultItem>, Option<String>, bool) {
    let ua = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0";
    match fetch_whitelisted(url, "application/rss+xml, application/xml, text/xml", ua).await {
        Ok((status, body)) => {
            if looks_like_bot_gate(status, &body) {
                return (
                    Vec::new(),
                    Some(format!("{label}: rate-limit ou défi anti-bot détecté (HTTP {status})")),
                    true,
                );
            }
            if status != 200 {
                return (Vec::new(), Some(format!("{label}: HTTP {status}")), false);
            }
            (extract_rss_items(&body, label, limit), None, false)
        }
        Err(e) => (Vec::new(), Some(format!("{label}: {e}")), false),
    }
}

async fn query_wikipedia(lang: &str, enc_q: &str, limit: usize) -> (Vec<SearchResultItem>, Option<String>, bool) {
    let host = if lang == "en" { "en.wikipedia.org" } else { "fr.wikipedia.org" };
    let label = if lang == "en" { "wikipedia-en" } else { "wikipedia-fr" };
    let url = format!(
        "https://{host}/w/api.php?action=query&list=search&srsearch={enc_q}&format=json&srlimit={limit}"
    );
    match fetch_whitelisted(&url, "application/json", "Nova-Tools/0.8.0 (+https://localhost)").await {
        Ok((status, body)) => {
            if looks_like_bot_gate(status, &body) {
                return (Vec::new(), Some(format!("{label}: rate-limit HTTP {status}")), true);
            }
            if status != 200 {
                return (Vec::new(), Some(format!("{label}: HTTP {status}")), false);
            }
            let Ok(v) = serde_json::from_str::<Value>(&body) else {
                return (Vec::new(), Some(format!("{label}: JSON invalide")), false);
            };
            let mut out = Vec::new();
            if let Some(arr) = v["query"]["search"].as_array() {
                for item in arr.iter().take(limit) {
                    let title = item["title"].as_str().unwrap_or("").trim();
                    if title.is_empty() {
                        continue;
                    }
                    let slug = percent_encode(&title.replace(' ', "_"));
                    let snippet = unescape_html(item["snippet"].as_str().unwrap_or(""));
                    out.push(SearchResultItem {
                        title: title.to_string(),
                        url: format!("https://{host}/wiki/{slug}"),
                        snippet: snippet.chars().take(280).collect(),
                        source: label.to_string(),
                    });
                }
            }
            (out, None, false)
        }
        Err(e) => (Vec::new(), Some(format!("{label}: {e}")), false),
    }
}

async fn query_mdn(enc_q: &str, limit: usize) -> (Vec<SearchResultItem>, Option<String>, bool) {
    let url = format!("https://developer.mozilla.org/api/v1/search?q={enc_q}&size={limit}");
    match fetch_whitelisted(&url, "application/json", "Nova-Tools/0.8.0 (+https://localhost)").await {
        Ok((status, body)) => {
            if looks_like_bot_gate(status, &body) {
                return (Vec::new(), Some(format!("mdn: rate-limit HTTP {status}")), true);
            }
            if status != 200 {
                return (Vec::new(), Some(format!("mdn: HTTP {status}")), false);
            }
            let Ok(v) = serde_json::from_str::<Value>(&body) else {
                return (Vec::new(), Some("mdn: JSON invalide".into()), false);
            };
            let mut out = Vec::new();
            if let Some(arr) = v["documents"].as_array() {
                for doc in arr.iter().take(limit) {
                    let title = doc["title"].as_str().unwrap_or("").trim();
                    let rel = doc["mdn_url"].as_str().unwrap_or("").trim();
                    if title.is_empty() || !rel.starts_with('/') {
                        continue;
                    }
                    let summary = unescape_html(doc["summary"].as_str().unwrap_or(""));
                    out.push(SearchResultItem {
                        title: title.to_string(),
                        url: format!("https://developer.mozilla.org{rel}"),
                        snippet: summary.chars().take(280).collect(),
                        source: "mdn".to_string(),
                    });
                }
            }
            (out, None, false)
        }
        Err(e) => (Vec::new(), Some(format!("mdn: {e}")), false),
    }
}

pub async fn search_web_free(raw_query: &str, max_results: usize, lang: &str) -> WebSearchOutput {
    let query: String = raw_query.trim().chars().take(200).collect();
    let cap = max_results.clamp(1, 8);
    if query.is_empty() {
        return WebSearchOutput {
            query,
            strategy: "option_a_rust_tools".to_string(),
            engines_used: Vec::new(),
            results: Vec::new(),
            warnings: vec!["Requête vide.".to_string()],
            rate_limited: false,
        };
    }

    let clean_kw = extract_clean_keywords(&query);
    let enc = percent_encode(&clean_kw);
    let low = query.to_ascii_lowercase();
    let is_news = [
        "actualité", "actualite", "news", "lancement", "aujourd", "dernière", "derniere", "2026", "2025", "sortie",
    ]
    .iter()
    .any(|k| low.contains(k));
    let is_webdev = [
        "html", "css", "javascript", "iframe", "sandbox", "csp", "svg", "fetch", "dom", "mdn", "web", "http",
    ]
    .iter()
    .any(|k| low.contains(k));

    let bing_web_url = format!(
        "https://www.bing.com/search?format=rss&q={enc}&setlang={}",
        if lang == "en" { "en" } else { "fr" }
    );
    let bing_news_url = format!(
        "https://www.bing.com/news/search?format=rss&q={enc}&setlang={}",
        if lang == "en" { "en" } else { "fr" }
    );

    let (bing_res, wiki_fr_res, extra_res) = tokio::join!(
        query_bing_rss(&bing_web_url, "bing-rss", 5),
        query_wikipedia("fr", &enc, 3),
        async {
            if is_news {
                query_bing_rss(&bing_news_url, "bing-news-rss", 4).await
            } else if is_webdev {
                query_mdn(&enc, 3).await
            } else {
                query_wikipedia("en", &enc, 3).await
            }
        }
    );

    let mut warnings = Vec::new();
    let mut rate_limited = false;
    let mut engines_used = Vec::new();
    let mut merged = Vec::new();

    // Order priority: news first when news query, MDN/wiki+bing otherwise
    type EngineBatch = (Vec<SearchResultItem>, Option<String>, bool);
    let batches: Vec<(&str, EngineBatch)> = if is_news {
        vec![("bing-news-rss", extra_res), ("bing-rss", bing_res), ("wikipedia-fr", wiki_fr_res)]
    } else if is_webdev {
        vec![("mdn", extra_res), ("bing-rss", bing_res), ("wikipedia-fr", wiki_fr_res)]
    } else {
        vec![("bing-rss", bing_res), ("wikipedia-fr", wiki_fr_res), ("wikipedia-en", extra_res)]
    };

    let mut filtered_batches: Vec<(String, Vec<SearchResultItem>)> = Vec::new();
    for (eng, (items, warn, rl)) in batches {
        if rl {
            rate_limited = true;
        }
        if let Some(w) = warn {
            warnings.push(w);
        }
        let clean_items: Vec<SearchResultItem> = items
            .into_iter()
            .filter(|it| !is_dictionary_noise(&it.url, &query))
            .collect();
        if !clean_items.is_empty() {
            engines_used.push(eng.to_string());
            filtered_batches.push((eng.to_string(), clean_items));
        }
    }

    // Round-robin merge across engines for diverse, high-relevance sources
    let mut seen_urls = HashSet::new();
    for round in 0..cap {
        for (_, items) in &filtered_batches {
            if let Some(it) = items.get(round) {
                let norm = it.url.trim_end_matches('/').to_ascii_lowercase();
                if seen_urls.insert(norm) {
                    merged.push(it.clone());
                    if merged.len() >= cap {
                        break;
                    }
                }
            }
        }
        if merged.len() >= cap {
            break;
        }
    }

    WebSearchOutput {
        query,
        strategy: "option_a_rust_tools".to_string(),
        engines_used,
        results: merged,
        warnings,
        rate_limited,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_allowed_search_hosts_and_bot_detection() {
        assert!(is_allowed_search_host("www.bing.com"));
        assert!(is_allowed_search_host("fr.wikipedia.org"));
        assert!(is_allowed_search_host("developer.mozilla.org"));
        assert!(!is_allowed_search_host("127.0.0.1"));
        assert!(!is_allowed_search_host("litellm"));
        assert!(!is_allowed_search_host("evil.example.com"));

        assert!(looks_like_bot_gate(202, "<html></html>"));
        assert!(looks_like_bot_gate(429, "Too Many Requests"));
        assert!(looks_like_bot_gate(200, "Please verify you are human"));
        assert!(!looks_like_bot_gate(200, "<rss><channel><item></item></channel></rss>"));
    }

    #[test]
    fn test_rss_parsing_and_entities() {
        let xml = r#"<?xml version="1.0"?><rss><channel>
          <item>
            <title><![CDATA[Tauri 2.0 &amp; Rust]]></title>
            <link>https://v2.tauri.app/</link>
            <description>Build <b>lightweight</b> apps &quot;fast&quot;.</description>
          </item>
          <item>
            <title>Blocked JS scheme</title>
            <link>javascript:alert(1)</link>
            <description>must be dropped</description>
          </item>
        </channel></rss>"#;
        let items = extract_rss_items(xml, "bing-rss", 5);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "Tauri 2.0 & Rust");
        assert_eq!(items[0].url, "https://v2.tauri.app/");
        assert_eq!(items[0].snippet, "Build lightweight apps \"fast\".");
    }
}
