"""Claude Haiku 5.5 wrapper (Anthropic Python SDK, async). Writer and judges. Costs logged to costs.jsonl as kind=haiku.

Text is read by content-block type (Haiku 5.5 may emit thinking blocks first). A refusal or empty text returns None,
and callers regenerate. SDK retries (exponential backoff) are set to 6 tries.
"""
import asyncio
import anthropic
from common import HAIKU, HAIKU_RATES, log_cost

_client = None


def client():
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(max_retries=6, timeout=300.0)  # key read from ANTHROPIC_API_KEY
    return _client


async def ask(prompt, tag, system=None, max_tokens=4000, effort="low", sem=None):
    kw = dict(model=HAIKU, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}],
              output_config={"effort": effort})
    if system:
        kw["system"] = system
    import random as _r
    for attempt in range(12):  # beyond the SDK's own retries: org concurrency limits can persist, so back off and keep trying
        try:
            if sem:
                async with sem:
                    r = await client().messages.create(**kw)
            else:
                r = await client().messages.create(**kw)
            break
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APITimeoutError) as e:
            if attempt == 11:
                print(f"[claude {tag}] giving up: {type(e).__name__}", flush=True)
                return None
            await asyncio.sleep(min(120, 10 * (attempt + 1)) + _r.random() * 10)
        except anthropic.BadRequestError as e:
            print(f"[claude {tag}] bad request: {str(e)[:200]}", flush=True)
            return None
    u = r.usage
    usd = (u.input_tokens * HAIKU_RATES["in"] + u.output_tokens * HAIKU_RATES["out"]) / 1e6
    log_cost("haiku", u.input_tokens + u.output_tokens, tag, usd=usd)
    if r.stop_reason == "refusal":
        return None
    text = "".join(b.text for b in r.content if b.type == "text").strip()
    if r.stop_reason == "max_tokens" and tag.startswith("write"):
        return None  # truncated document: regenerate
    return text or None
