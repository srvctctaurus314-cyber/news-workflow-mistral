"""Tech news digest: HackerNews front page + the blog's latest tech articles.

The workflow fetches the current HackerNews front page and the newest entries of
pasqualepillitteri.it (read from its public sitemap, the HTML pages being behind a
bot challenge), asks a model to keep only tech-sector news and summarize it in
French, writes a short podcast script, synthesizes it to MP3 with Voxtral TTS and
emails the digest with the audio attached through the user's Gmail connection.

Triggered on demand (no schedule). It runs on behalf of the triggering user, whose
Gmail connector credential is used for the send.
"""

import base64
import json
import xml.etree.ElementTree as ET
from datetime import timedelta

import mistralai.workflows as workflows
import pydantic
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    chat_parse_to_model,
    get_mistral_client,
    mistralai_chat_complete,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)

HN_FRONT_PAGE_URL = "https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=20"
BLOG_SITEMAP_URL = "https://pasqualepillitteri.it/sitemap-fr.xml"
MAX_HN_STORIES = 12
MAX_BLOG_HEADLINES = 15
MAX_DIGEST_ENTRIES = 10
TTS_MODEL = "voxtral-mini-tts-3-0"
TTS_VOICE_ID = "voice_592"
SUMMARY_MODEL = "mistral-small-latest"
MAX_EMAIL_ATTACHMENT_BYTES = 3_000_000
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

gmail = connector("gmail")


class NewsItem(pydantic.BaseModel):
    title: str
    url: str
    source: str
    detail: str = ""


class DigestEntry(pydantic.BaseModel):
    title: str
    summary: str
    url: str
    source: str


class DigestCandidate(pydantic.BaseModel):
    item_number: int
    title: str
    summary: str


class SelectedDigest(pydantic.BaseModel):
    entries: list[DigestCandidate]


class TechNewsDigestInput(pydantic.BaseModel):
    recipient_email: str = "srv.ctc.taurus314@gmail.com"
    dry_run: bool = False


class TechNewsDigestOutput(pydantic.BaseModel):
    recipient_email: str
    dry_run: bool
    entries: list[DigestEntry]
    podcast_script: str = ""
    audio_size_bytes: int = 0
    email_sent: bool = False
    email_id: str = ""


def _slug_to_title(slug: str) -> str:
    return " ".join(part for part in slug.split("-") if part).capitalize()


@workflows.activity(start_to_close_timeout=timedelta(seconds=30))
async def fetch_hn_stories() -> list[NewsItem]:
    import httpx

    async with httpx.AsyncClient(
        timeout=20,
        follow_redirects=True,
        headers={"User-Agent": BROWSER_USER_AGENT},
    ) as client:
        response = await client.get(HN_FRONT_PAGE_URL)
        response.raise_for_status()
        payload = response.json()
    stories: list[NewsItem] = []
    for hit in payload.get("hits", [])[:MAX_HN_STORIES]:
        title = hit.get("title")
        if not title:
            continue
        url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
        detail = f"{hit.get('points', 0)} points, {hit.get('num_comments', 0)} commentaires"
        stories.append(NewsItem(title=title, url=url, source="HackerNews", detail=detail))
    return stories


@workflows.activity(start_to_close_timeout=timedelta(seconds=60))
async def fetch_blog_headlines() -> list[NewsItem]:
    import httpx

    async with httpx.AsyncClient(
        timeout=45,
        follow_redirects=True,
        headers={"User-Agent": BROWSER_USER_AGENT},
    ) as client:
        response = await client.get(BLOG_SITEMAP_URL)
        response.raise_for_status()
    root = ET.fromstring(response.content)
    namespace = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    headlines: list[NewsItem] = []
    for url_node in root.findall("s:url", namespace):
        loc = url_node.find("s:loc", namespace)
        if loc is None or "/fr/news/" not in loc.text:
            continue
        slug = loc.text.rsplit("/", 1)[-1]
        lastmod = url_node.find("s:lastmod", namespace)
        date_part = lastmod.text[:10] if lastmod is not None and lastmod.text else ""
        headlines.append(
            NewsItem(
                title=_slug_to_title(slug),
                url=loc.text,
                source="Blog pasqualepillitteri.it",
                detail=f"publié le {date_part}" if date_part else "",
            )
        )
        if len(headlines) >= MAX_BLOG_HEADLINES:
            break
    return headlines


def _format_items(items: list[NewsItem], start_number: int) -> list[str]:
    return [
        f"{start_number + index}. [{item.source}] {item.title} ({item.detail})\n   URL: {item.url}"
        for index, item in enumerate(items)
    ]


@workflows.activity(start_to_close_timeout=timedelta(seconds=90))
async def select_and_summarize(hn_items: list[NewsItem], blog_items: list[NewsItem]) -> list[DigestEntry]:
    hn_lines = _format_items(hn_items, 1)
    blog_lines = _format_items(blog_items, 1 + len(hn_items))
    prompt = f"""Voici deux listes d'actualités récentes, numérotées.

Actualités HackerNews (page d'accueil) :
{chr(10).join(hn_lines)}

Derniers articles du blog pasqualepillitteri.it (titres dérivés des URL) :
{chr(10).join(blog_lines)}

Consignes :
- Ne garde QUE les actualités du secteur tech (IA, logiciels, matériel, cybersécurité, internet, big tech, etc.).
- Écarte tout ce qui n'est pas de l'actualité tech : blogs personnels, récits de vie, médecine, échecs, sport, contenu commercial ou promotionnel.
- Le blog est un blog personnel : n'en retiens que les articles qui sont de véritables actualités tech ; s'il n'y en a pas, n'en retiens aucun.
- Sélectionne au maximum {MAX_DIGEST_ENTRIES} actualités au total, les plus importantes d'abord, en privilégiant la diversité des sujets.
- Pour chaque actualité retenue : donne son numéro (item_number) EXACTEMENT tel qu'affiché dans la liste, un titre en français (tu peux traduire), et un résumé en français de 2 à 3 phrases factuelles.
- N'invente jamais d'URL : l'URL sera reprise automatiquement à partir du numéro.
"""
    request = ChatCompletionRequest(
        model=SUMMARY_MODEL,
        messages=[UserMessage(content=prompt)],
        temperature=0.3,
    )
    selected = await chat_parse_to_model(SelectedDigest, request)
    all_items = hn_items + blog_items
    entries: list[DigestEntry] = []
    for candidate in selected.entries[:MAX_DIGEST_ENTRIES]:
        if not 1 <= candidate.item_number <= len(all_items):
            continue
        item = all_items[candidate.item_number - 1]
        entries.append(
            DigestEntry(
                title=candidate.title,
                summary=candidate.summary,
                url=item.url,
                source=item.source,
            )
        )
    return entries


@workflows.activity(start_to_close_timeout=timedelta(seconds=90))
async def write_podcast_script(entries: list[DigestEntry]) -> str:
    listing = "\n".join(f"- {entry.title}" for entry in entries)
    prompt = f"""Écris le script d'un podcast court (1 à 2 minutes à l'oral, environ 230 à 280 mots) en français qui présente ces actualités tech :

{listing}

Style : ton de présentateur de podcast, dynamique mais naturel. Commence par une accroche brève (sans te présenter par un nom propre), enchaîne chaque actualité en une à deux phrases, termine par une formule de clôture courte. Ne cite pas d'URL. Renvoie uniquement le texte à lire, sans titre ni indications scéniques."""
    request = ChatCompletionRequest(
        model=SUMMARY_MODEL,
        messages=[UserMessage(content=prompt)],
        temperature=0.5,
    )
    response = await mistralai_chat_complete(request)
    return response.choices[0].message.content or ""


def _build_email_bodies(entries: list[DigestEntry], date_str: str) -> tuple[str, str]:
    intro = "Voici les dernières actualités tech du moment, sélectionnées depuis HackerNews et le blog pasqualepillitteri.it."
    items_html = []
    items_text = []
    for entry in entries:
        items_html.append(
            f'<li style="margin-bottom:14px;"><b>{entry.title}</b>'
            f'<br/><span style="color:#555;">{entry.summary}</span>'
            f'<br/><a href="{entry.url}">{entry.url}</a>'
            f'<br/><small style="color:#888;">Source : {entry.source}</small></li>'
        )
        items_text.append(f"* {entry.title}\n  {entry.summary}\n  {entry.url} ({entry.source})")
    html = f"""<html><body style="font-family:Arial,sans-serif;font-size:14px;color:#222;">
<h2>Brief tech du {date_str}</h2>
<p>{intro}</p>
<ol>{''.join(items_html)}</ol>
<p>🎧 Le podcast audio de 1 à 2 minutes présentant ces titres est en pièce jointe (<code>podcast-tech.mp3</code>).</p>
<p style="color:#888;font-size:12px;">Généré automatiquement par le workflow <i>tech-news-digest</i> sur Mistral Cloud.</p>
</body></html>"""
    text = f"Brief tech du {date_str}\n\n{intro}\n\n" + "\n\n".join(items_text)
    return html, text


@workflows.activity(start_to_close_timeout=timedelta(seconds=180))
async def synthesize_and_send(
    script: str,
    subject: str,
    html_body: str,
    text_body: str,
    recipient_email: str,
    dry_run: bool,
    client: ToolCallClient = Depends(gmail),
) -> TechNewsDigestOutput:
    audio = b""
    if script:
        mistral_client = get_mistral_client()
        speech = await mistral_client.audio.speech.complete_async(
            model=TTS_MODEL,
            input=script,
            voice_id=TTS_VOICE_ID,
            response_format="mp3",
        )
        audio = base64.b64decode(speech.audio_data)
        if len(audio) > MAX_EMAIL_ATTACHMENT_BYTES:
            raise ValueError(
                f"Audio too large for a Gmail attachment: {len(audio)} bytes "
                f"(limit {MAX_EMAIL_ATTACHMENT_BYTES})"
            )

    if dry_run:
        return TechNewsDigestOutput(
            recipient_email=recipient_email,
            dry_run=True,
            entries=[],
            podcast_script=script,
            audio_size_bytes=len(audio),
            email_sent=False,
        )

    result = await client.call_tool(
        tool_name="send_email",
        arguments={
            "to": [recipient_email],
            "subject": subject,
            "body": text_body,
            "htmlBody": html_body,
            "attachments": [
                {
                    "filename": "podcast-tech.mp3",
                    "mimeType": "audio/mpeg",
                    "content": base64.b64encode(audio).decode(),
                }
            ],
        },
    )
    email_id = ""
    content = result.get("content", []) if isinstance(result, dict) else []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            try:
                email_id = json.loads(block["text"]).get("id", "")
            except (json.JSONDecodeError, AttributeError):
                email_id = ""
            break
    return TechNewsDigestOutput(
        recipient_email=recipient_email,
        dry_run=False,
        entries=[],
        podcast_script=script,
        audio_size_bytes=len(audio),
        email_sent=True,
        email_id=email_id,
    )


@workflows.workflow.define(name="tech_news_digest", on_behalf_of=True)
@uses_connectors(gmail)
class TechNewsDigest:
    @workflows.workflow.entrypoint
    async def run(self, data: TechNewsDigestInput) -> TechNewsDigestOutput:
        hn_items = await fetch_hn_stories()
        blog_items = await fetch_blog_headlines()
        entries = await select_and_summarize(hn_items=hn_items, blog_items=blog_items)
        if not entries:
            return TechNewsDigestOutput(recipient_email=data.recipient_email, dry_run=data.dry_run)

        script = await write_podcast_script(entries)
        now = workflows.workflow.now()
        date_str = now.strftime("%d/%m/%Y")
        subject = f"Brief tech du {date_str} — HackerNews & blog"
        html_body, text_body = _build_email_bodies(entries, date_str)
        sent = await synthesize_and_send(
            script=script,
            subject=subject,
            html_body=html_body,
            text_body=text_body,
            recipient_email=data.recipient_email,
            dry_run=data.dry_run,
        )
        return TechNewsDigestOutput(
            recipient_email=data.recipient_email,
            dry_run=data.dry_run,
            entries=entries,
            podcast_script=sent.podcast_script,
            audio_size_bytes=sent.audio_size_bytes,
            email_sent=sent.email_sent,
            email_id=sent.email_id,
        )
