"""
news.py

Recent news headlines for a stock, plus an LLM summary with sentiment.

Sources, in order:
  1. Yahoo Finance news (comes with the cached raw data from fetch.py)
  2. Google News RSS search (India edition) as a fallback / top-up

Headlines are third-party content: the summary only paraphrases them and
always lists the original links.
"""

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

from pydantic import BaseModel, Field

from app.config import STOCKS
from app.market.fetch import get_raw

_news_cache: dict[str, list[dict]] = {}


def _google_news(ticker: str, limit: int = 10) -> list[dict]:
    name = STOCKS[ticker]["name"]
    q = urllib.parse.quote(f'"{name}" share OR stock OR results')
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            root = ET.fromstring(resp.read())
    except Exception as e:
        print(f"[news] Google News RSS failed for {ticker}: {e}")
        return []

    out = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        source = item.findtext("source") or ""
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        pub = item.findtext("pubDate")
        try:
            pub = parsedate_to_datetime(pub).isoformat() if pub else None
        except Exception:
            pass
        out.append({"title": title, "publisher": source, "url": item.findtext("link"),
                    "published": pub, "summary": ""})
        if len(out) >= limit:
            break
    return out


def get_news(ticker: str, limit: int = 10) -> list[dict]:
    ticker = ticker.upper()
    if ticker in _news_cache:
        return _news_cache[ticker][:limit]

    items, seen_titles = [], set()
    for n in get_raw(ticker).get("news") or []:
        if n["title"].lower() not in seen_titles:
            items.append(n)
            seen_titles.add(n["title"].lower())
    if len(items) < limit:
        seen = {i["title"].lower() for i in items}
        for n in _google_news(ticker, limit):
            if n["title"].lower() not in seen:
                items.append(n)
                seen.add(n["title"].lower())

    items.sort(key=lambda n: n.get("published") or "", reverse=True)
    _news_cache[ticker] = items
    return items[:limit]


# ── LLM summary ─────────────────────────────────────────────────

class NewsDigest(BaseModel):
    summary: str = Field(description="3-5 sentence neutral summary of the main themes in the headlines")
    sentiment: str = Field(description="Overall tone of the headlines: positive, negative, mixed or neutral")
    key_themes: list[str] = Field(default_factory=list, description="2-5 short theme labels")


def summarize_news(ticker: str, items: list[dict] | None = None) -> dict:
    items = items if items is not None else get_news(ticker)
    if not items:
        return {"summary": "No recent news headlines were available.", "sentiment": "neutral", "key_themes": []}

    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from app.config import GROQ_API_KEY, GENERATION_MODEL

    headlines = "\n".join(
        f"- {n['title']} ({n.get('publisher') or 'unknown'}, {str(n.get('published') or '')[:10]})"
        + (f": {n['summary'][:200]}" if n.get("summary") else "")
        for n in items
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You summarise recent news headlines about a listed Indian company for a research "
                   "report. Use ONLY the headlines given. Be neutral and factual. Do not give investment "
                   "advice or price targets."),
        ("human", "Company: {name}\n\nHeadlines:\n{headlines}"),
    ])
    llm = ChatGroq(model=GENERATION_MODEL, temperature=0, api_key=GROQ_API_KEY).with_structured_output(NewsDigest)
    try:
        d = (prompt | llm).invoke({"name": STOCKS[ticker]["name"], "headlines": headlines})
        return d.model_dump()
    except Exception as e:
        print(f"[news] summary failed: {e}")
        return {"summary": "News summary unavailable (LLM error); see headlines below.",
                "sentiment": "n/a", "key_themes": []}
