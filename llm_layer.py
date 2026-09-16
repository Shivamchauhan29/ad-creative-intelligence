import os, json, re, time
from openai import OpenAI

PROVIDERS = [
    ("groq",     "https://api.groq.com/openai/v1",
     "GROQ_API_KEY",     "openai/gpt-oss-120b"),
    ("groq-lite","https://api.groq.com/openai/v1",
     "GROQ_API_KEY",     "openai/gpt-oss-20b"),
    ("groq-qwen","https://api.groq.com/openai/v1",
     "GROQ_API_KEY",     "qwen/qwen3.8-27b"),
    ("mistral",  "https://api.mistral.ai/v1",
     "MISTRAL_API_KEY",  "mistral-small-latest"),
]

_client_cache = {}

def _client_for(base_url, key_env):
    key = os.environ.get(key_env)
    if not key:
        raise RuntimeError(f"{key_env} not set")
    ck = f"{base_url}|{key_env}"
    if ck not in _client_cache:
        _client_cache[ck] = OpenAI(api_key=key, base_url=base_url)
    return _client_cache[ck]


def _generate(prompt, json_mode=False, max_retries=2):
    last_err = None
    tried = 0
    for provider, base_url, key_env, model in PROVIDERS:
        if not os.environ.get(key_env):
            continue
        tried += 1
        for attempt in range(max_retries):
            try:
                client = _client_for(base_url, key_env)
                kwargs = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": "Execute the system instruction."},
                    ],
                    "temperature": 0.3,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content
            except Exception as e:
                last_err = e
                msg = str(e)
                transient = any(x in msg for x in ("429", "503", "500", "rate", "busy"))
                if transient and attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"⚠️  {provider}/{model} busy — retry in {wait}s")
                    time.sleep(wait)
                    continue
                print(f"⚠️  {provider}/{model} failed: {msg[:80]}")
                break
    if tried == 0:
        raise RuntimeError("No API keys set. Load keys first.")
    raise RuntimeError(f"All providers failed. Last error: {last_err}")


CRITIQUE_SYS = """You are a classified-ads optimization expert.
Given a predicted deal probability and ad metadata, produce 3-4 short, specific,
actionable recommendations to improve the ad. Ground every recommendation in the
provided data. Do not invent facts. Output plain bullet points, no preamble.
Match the language of the ad — if the ad is in Russian, respond in Russian."""

def llm_critique(prob, title, desc, price, category, region):
    user = f"""Predicted deal probability: {prob*100:.1f}%  (dataset average: 14%)

Ad:
- Title: {title}
- Description: {desc}
- Price: {price} RUB
- Category: {category}
- Region: {region}

Give 3-4 prioritized improvements, one sentence each."""
    return _generate(CRITIQUE_SYS + "\n\n" + user).strip()


REWRITE_SYS = """You rewrite classified ads to increase buyer engagement.
Preserve ALL factual claims. Never invent features.
Return ONLY a JSON object with exactly two keys: "title" and "description"."""

def llm_rewrite(title, desc, price, category, critique=""):
    user = f"""Rewrite this classified ad. Keep the same language (Russian).
Improve the title (add brand/condition keywords) and description (add structure, details).

Original:
Title: {title}
Description: {desc}
Price: {price} RUB
Category: {category}

Extra guidance:
{critique}

Return JSON only: {{"title": "...", "description": "..."}}"""
    txt = _generate(REWRITE_SYS + "\n\n" + user, json_mode=True).strip()
    txt = re.sub(r'^```(?:json)?|```$', '', txt, flags=re.MULTILINE).strip()
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r'\{.*\}', txt, re.DOTALL)
        return json.loads(m.group(0)) if m else {"title": title, "description": desc}


def run_agent(initial_state, predict_fn, max_iters=3,
              threshold=0.001, price_pcts=None,
              max_total_price_drop=0.35):
    if price_pcts is None:
        price_pcts = [0.05, 0.10, 0.15, 0.20, 0.30]

    state = dict(initial_state)
    state['score'] = predict_fn(state['title'], state['description'], state['price'])
    history = [{
        'iter': 0, 'action': 'baseline', 'score': state['score'],
        'title': state['title'], 'description': state['description'],
        'price': state['price'],
    }]
    best_state = dict(state)

    for i in range(1, max_iters + 1):
        candidates = []

        # (a) text rewrite via LLM
        try:
            critique = llm_critique(
                state['score'], state['title'], state['description'],
                state['price'], state['category'], state['region']
            )
            proposal = llm_rewrite(
                state['title'], state['description'],
                state['price'], state['category'], critique
            )
            s = predict_fn(proposal['title'], proposal['description'], state['price'])
            candidates.append(('text', s, proposal['title'], proposal['description'], state['price']))
        except Exception as e:
            print(f"⚠️  text rewrite failed — {str(e)[:80]}")

        # (b) price reductions, capped from the ORIGINAL price
        original_price = initial_state['price']
        floor_price = original_price * (1 - max_total_price_drop)
        for pct in price_pcts:
            new_price = round(state['price'] * (1 - pct))
            if new_price < floor_price:
                continue
            s = predict_fn(state['title'], state['description'], new_price)
            candidates.append((f'price -{int(pct*100)}%', s,
                               state['title'], state['description'], new_price))

        # (c) combined text + price
        text_cands  = [c for c in candidates if c[0] == 'text']
        price_cands = [c for c in candidates if c[0].startswith('price')]
        if text_cands and price_cands:
            bt = max(text_cands,  key=lambda c: c[1])
            bp = max(price_cands, key=lambda c: c[1])
            s_comb = predict_fn(bt[2], bt[3], bp[4])
            candidates.append(('text+price', s_comb, bt[2], bt[3], bp[4]))

        if not candidates:
            break

        best = max(candidates, key=lambda c: c[1])
        action, new_score, new_title, new_desc, new_price = best
        gain = new_score - state['score']
        improved = gain > threshold

        history.append({
            'iter': i, 'action': action, 'score': new_score,
            'title': new_title, 'description': new_desc, 'price': new_price,
            'improved': improved, 'gain_pp': round(gain * 100, 3),
        })

        if new_score > best_state['score']:
            best_state = {
                'score': new_score, 'title': new_title,
                'description': new_desc, 'price': new_price,
                'category': state['category'], 'region': state['region'],
                'cumulative_price_pct': round(
                    100 * (1 - new_price / initial_state['price']), 1
                ),
            }

        if improved:
            state['title']       = new_title
            state['description'] = new_desc
            state['price']       = new_price
            state['score']       = new_score
        elif i >= 2:
            break

    # Explanation with exact delta to prevent hallucination
    delta_pp = round((best_state['score'] - history[0]['score']) * 100, 2)
    try:
        explanation = _generate(
            f"Summarize in 3-4 sentences: which actions were tested, what won, "
            f"and how the predicted score changed. The exact total gain was {delta_pp} "
            f"percentage points. Quote that exact number, do NOT recompute. Mention "
            "the winning action label and be honest if gains were tiny.\n\n"
            + json.dumps({'history': history, 'best': best_state,
                          'exact_delta_pp': delta_pp}, ensure_ascii=False)
        ).strip()
    except Exception as e:
        explanation = f"Explanation unavailable: {str(e)[:100]}"

    return {
        "initial_score":        history[0]['score'],
        "final_score":          best_state['score'],
        "final_title":          best_state['title'],
        "final_description":    best_state['description'],
        "final_price":          best_state['price'],
        "cumulative_price_pct": best_state.get('cumulative_price_pct', 0.0),
        "explanation":          explanation,
        "history":              history,
    }
