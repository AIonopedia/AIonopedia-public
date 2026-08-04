import html
import os
import re
import unicodedata
from typing import Dict, List, Optional

import requests
from openai import OpenAI
from utils import BASE_URL, API_KEY, DEFAULT_PROVIDER_CONFIG, MODEL
def normalize_title(s: str) -> str:
    if s is None:
        return s
    # Decode HTML entities such as &nbsp; and &amp;.
    s = html.unescape(s)

    # Normalize Unicode compatibility variants.
    s = unicodedata.normalize("NFKC", s)

    # Remove any embedded HTML tags.
    s = re.sub(r"<[^>]+>", "", s)

    # Normalize non-breaking, narrow, thin, and zero-width spaces.
    s = s.replace("\xa0", " ").replace("\u202f", " ").replace("\u2009", " ")
    s = s.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")

    # Normalize the ellipsis character.
    s = s.replace("\u2026", "...")

    # Collapse repeated whitespace.
    s = re.sub(r"\s+", " ", s).strip()
    return s

def scholar_search(
    input_string: str,
    serper_api_key: Optional[str] = None,
    s2_api_key: Optional[str] = None,
    request_timeout: int = 30
) -> Optional[List[Dict]]:

    serper_api_key = serper_api_key or os.getenv("SERPER_API_KEY")
    if not serper_api_key:
        return "SERPER_API_KEY is not set."
    s2_api_key = s2_api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")

    query = input_string
    
    serper_url = "https://google.serper.dev/scholar"
    serper_headers = {
        "X-API-KEY": serper_api_key,
        "Content-Type": "application/json"
    }
    serper_payload = {
        "q": query,
        "num": 10,
    }

    try:
        serper_resp = requests.post(serper_url, headers=serper_headers,
                                    json=serper_payload, timeout=request_timeout)
        serper_resp.raise_for_status()
        serper_json = serper_resp.json()
    except requests.HTTPError as e:
        return "Serper HTTP error:", e, "\nDetails:", getattr(serper_resp, "text", "")
    except Exception as e:
        return "Serper unexpected error:", e
    
    serper_items = (serper_json.get("organic")
                    or serper_json.get("results")
                    or serper_json.get("scholar")
                    or [])[:10]
    clean_items = []
    for it in serper_items:
        title = normalize_title(it.get("title") or it.get("titleText"))
        snippet = normalize_title(it.get("snippet") or it.get("content"))
        clean_items.append({**it, "title": title, "snippet": snippet})
    serper_items = clean_items
    if not serper_items:
        return "No results from SerperAPI for this query/range."

    s2_search_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    s2_headers = {"x-api-key": s2_api_key} if s2_api_key else {}

    results = []
    for item in serper_items:
        title = (item.get("title") or "").strip()
        serper_snippet = (item.get("snippet") or "").strip()
        s2_fields = "title,abstract,tldr,url,year,authors"
        s2_params = {
            "query": title if title else query,
            "limit": 1,
            "offset": 0,
            "fields": s2_fields
        }

        chosen_text = None

        try:
            s2_resp = requests.get(s2_search_url, headers=s2_headers, params=s2_params, timeout=request_timeout)
            s2_resp.raise_for_status()
            s2_json = s2_resp.json()
            data = (s2_json.get("data") or [])
            if data:
                paper = data[0]
                abstract = (paper.get("abstract") or "").strip()
                if abstract:
                    chosen_text = abstract
                    # print("abstract:", chosen_text)
                else:
                    tldr = (paper.get("tldr") or {}).get("text", "")
                    tldr = (tldr or "").strip()
                    if tldr:
                        chosen_text = tldr
        except requests.HTTPError:
            pass
        except Exception:
            pass
        if not chosen_text:
            chosen_text = "cannot find abstract, only snippet is available"

        results.append({
            "title": title or query,
            "abstract": chosen_text,
            "snippet": serper_snippet,
        })

    return results



def search_module(query: str):
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "google_scholar_searcher",
                "description": ("""Use this tool to search for 10 scholarly papers using Google Scholar.
                    It can be used for general scientific literature searches, including chemistry, materials science,
                    batteries, machine learning, biology, and ionic liquids.
                    The papers returned may provide titles, abstracts when available, and search snippets.
                    
                    **Input Format:** "{{searching information}}"
                    **Output:** Titles, abstracts and snippets of several relevant papers.
                    **Example 1 (ionic-liquid abbreviation):**
                    - **Input:** "P66614 ionic liquid"
                    - **Output(a single paper example):**
                    - **Title:** CO 2 capture and electrochemical conversion using superbasic [P 66614][124Triz]
                    - **abstract:** Electrolysis feels the heat Electricity infrastructure powered by sunlight...
                    - **snippet:** ... [P 66614 ][124Triz] was prepared using a previously reported method 20...
                    **Example 2 (general literature search):**
                    - **Input:** "highly concentrated electrolytes"
                    - **Output(a single paper example):**
                    - **Title:** Localized high-concentration electrolytes for lithium batteries
                    - **abstract:** cannot find abstract, only snippet is available
                    - **snippet:** ... highly concentrated electrolytes, but also low viscosity, and low cost...
                    **Example 3 (single-ion name lookup):**
                    - **Input:** "1-octylquinuclidinium"
                    - **Use case:** User asks for the abbreviation of a full ion name.
                    - **Output(a single paper/example evidence item):**
                    - **Title:** Physicochemical properties of quinuclidinium-based ionic liquids
                    - **abstract:** cannot find abstract, only snippet is available
                    - **snippet:** ... 1-octylquinuclidinium is represented with the cation abbreviation [Quin8]+ in the ionic-liquid series ...
                    **Important:** This tool never appends "ionic liquid" automatically.
                    Only add "ionic liquid" directly to input_string when the user input is a short or ambiguous ionic-liquid abbreviation, such as "P66614 ionic liquid" or "TF2N ionic liquid".
                    Do not add "ionic liquid" for full ion names, full chemical names, or general scientific topics unless the user explicitly asks for ionic-liquid context.
                    """),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input_string": {
                            "type": "string",
                            "description": "Information to search for on Google Scholar. Include 'ionic liquid' in this string only for short or ambiguous IL abbreviations."
                        }
                    },
                    "required": ["input_string"],
                    "additionalProperties": False
                }
            }
        }
    ]

    system_prompt = (
        """
        You are a helpful research assistant with access to Google Scholar style results.
        You can answer general scientific literature questions, including chemistry, materials science,
        batteries, electrolytes, machine learning, biology, and ionic liquids.
        Use the provided tool to search for relevant scholarly information, and summarize the findings into one sentence as the final answer.
        The tool accepts only one search string and never appends "ionic liquid" automatically.
        If the user's search target is a short or ambiguous ionic-liquid abbreviation, include "ionic liquid" directly in the search string, for example "P66614 ionic liquid" or "TF2N ionic liquid".
        If the target is a full ion/chemical name or a general scientific topic, do not add "ionic liquid" unless the user explicitly asks for ionic-liquid context.
        You have two chances to use the tools: 
        CALL #1 (function tools ENABLED):
        - REQUIRED: Make exactly one call to the function tool `google_scholar_searcher` to gather sources.
        - FORBIDDEN: Provide any final answer or summary; call any other function tools; rely on general web access.
        - OUTPUT: Only the single function call with well-chosen arguments.

        CALL #2 (function tools DISABLED):
        - REQUIRED: Read the CALL #1 tool output and produce EXACTLY ONE sentence that answers the user’s query.
        - PREFER: Evidence from CALL #1; resolve conflicts conservatively.
        - IF INSUFFICIENT: Output exactly `Insufficient evidence from retrieved sources.`

        The final answer should include one reference, preferably a peer-reviewed or Google Scholar result from CALL #1.
        - Format:
        <one-sentence answer>
        Reference: <Title or URL>
        """
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    tool_map = {
        "google_scholar_searcher": scholar_search,
    }

    # Force the first response to call the Scholar search tool.
    resp1 = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=messages,
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "google_scholar_searcher"}},
        **_provider_request_kwargs(),
    )
    msg1 = resp1.choices[0].message

    # Execute every tool call in the order returned by the model.
    if getattr(msg1, "tool_calls", None):
        messages.append({"role": "assistant", "tool_calls": msg1.tool_calls, "content": msg1.content or ""})
        for tc in msg1.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments or "{}"
            import json
            args = json.loads(fn_args) if isinstance(fn_args, str) else fn_args
            fn = tool_map.get(fn_name)
            if fn is None:
                tool_output = f"Tool '{fn_name}' is not implemented."
            else:
                tool_output = fn(**args)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": fn_name,
                "content": tool_output if isinstance(tool_output, str) else str(tool_output),
            })
            print(json.dumps(args, ensure_ascii=False), "\n", tool_output)
    else:
        # Defensive fallback for providers that ignore the forced tool choice.
        messages.append({
            "role": "tool",
            "tool_call_id": "forced_call_fallback",
            "name": "google_scholar_searcher",
            "content": "No tool output (fallback).",
        })

    # Disable tools so the second response must summarize the search result.
    resp2 = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=messages,
        tools=tools,
        tool_choice="none",
        **_provider_request_kwargs(),
    )
    final_msg = resp2.choices[0].message
    return final_msg.content or ""

def _provider_request_kwargs():
    if DEFAULT_PROVIDER_CONFIG:
        return {
            "extra_body": {
                "provider": DEFAULT_PROVIDER_CONFIG,
            }
        }
    return {}