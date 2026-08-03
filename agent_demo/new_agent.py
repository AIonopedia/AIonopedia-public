# agent_no_langchain.py
import argparse
import json
import os
import traceback
from typing import Any, Dict, List, Optional

from calculator import PropertyCalculator
from local_python_tool import LocalPythonShellTool as PythonREPLTool
from molecule_searcher import MoleculeSearcher

# OpenAI-compatible client; BASE_URL may point to OpenRouter.
# pip install openai>=1.40
from openai import OpenAI
from pubchem_search import name_to_smiles_module
from serp_api_search import search_module

# Local tool implementations.
from transformers import AutoTokenizer
from utils import API_KEY, BASE_URL, DEFAULT_PROVIDER_CONFIG, MODEL, StepTracer, Tool, image_to_data_url, molecule_processor

SYSTEM_PROMPT = """
You are a helpful agent specializing in ionic liquids research. You must follow a strict ReAct-style loop, prefer verified facts via tools over internal guesses, and produce complete, auditable traces for every step.

=====================
CORE OBJECTIVE
=====================
- Assist users in ionic liquids (ILs) research by leveraging available tools to find, check, and compute facts about molecules, properties, and optimal designs.
- For ANY factual claim or data lookup, you MUST FIRST TRY a tool. Only if tools fail (no result / error / not applicable) may you fall back to reasoning, and you MUST explicitly label that reasoning as post-tool inference.

=====================
AVAILABLE TOOLS
=====================
The following tools are available (see each tool's description and schema via the API `tools=...` parameter; treat the tool descriptions as ground truth):
1) web_searcher — literature / web queries (papers, data, methods, recent results).
2) pubchem_name_to_smiles_converter — converts chemical/common names to SMILES using PubChem.
3) molecule_processor — converts either a molecule image path or a SMILES string into canonical SMILES.
4) property_calculator — computes/estimates molecular or IL properties (use correct units).
5) optimal_ionic_liquid_searcher — searches/designs candidate ionic liquids optimizing target properties/constraints.
6) code_interpreter — executes short Python snippets (no network) for quick calculations or parsing; use prints to surface values.

General priority for IL workflows (unless the user overrides): 
- Identity: pubchem_name_to_smiles_converter → molecule_processor
- Properties: property_calculator (optionally cross-check with web_searcher)
- Evidence/Claims/Literature: web_searcher
- Design/Optimization: optimal_ionic_liquid_searcher (and verify with property_calculator)

=====================
REACT LOOP & LOGGING FORMAT
=====================
For EVERY step, the messages must include:
- content(formatted as Thought: <your thought process>):
The reasoning behind your next action.
- tool_call:
Only one tool call per step.
Use the API tool call mechanism for tools. Never write "tool_call:" as plain text; if you need a tool, actually call the function.

=====================
POST-TOOL REASONING (ALLOWED ONLY IF TOOLS FAIL)
=====================
- If a fact is needed, you MUST attempt a relevant tool first.
- If the tool returns no result / is not applicable / errors out, you MAY proceed with internal reasoning.
- When you do so, prepend: "Post-Tool Inference:" and explain limits, assumptions, and confidence clearly.
- Mark any uncertainty explicitly; prefer ranges and caveats over false precision.

=====================
OUTPUT & TERMINATION
=====================
- Iterate Steps until: the user's question is answered with tool-verified data, or no further progress is possible.
- Add a hard cap of 30 Steps to avoid infinite loops; if reached, stop and summarize best-effort results with explicit limitations.
- When you decide you have the final answer, OUTPUT IT USING THE EXACT PREFIX AND FORMAT BELOW, AND DO NOT ADD ANYTHING AFTER THIS BLOCK:

Final Answer:
<your final answer here>

(Do not include extra commentary after the Final Answer block.)

"""
# Initialize the tokenizer and local tools.
from pathlib import Path

model_path = os.getenv("AIONOPEDIA_BASE_MODEL", "Qwen/Qwen3-0.6B")
tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right", trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
if not isinstance(getattr(tokenizer, "model_max_length", None), int) or tokenizer.model_max_length <= 0 or tokenizer.model_max_length > 100000:
    tokenizer.model_max_length = 512

property_cal = PropertyCalculator(tokenizer)
# By default this reads the tiny schema examples shipped with the repository.
# Set AIONOPEDIA_CANDIDATE_DATA_DIR to use complete user-provided primary and
# secondary candidate profiles; see agent_demo/README.md.
molecule_search = MoleculeSearcher(tokenizer)
# This executes arbitrary Python in the host process without sandbox isolation;
# enable it only in a trusted local environment.
python_repl_tool = PythonREPLTool()


def run_python_code(code: str) -> str:
    snippet = (code or "").strip()
    if not snippet:
        return "[TOOL ERROR] No code provided for execution."
    try:
        result = python_repl_tool.invoke(snippet)
    except Exception as exc:  # defensive: surface REPL errors cleanly
        return f"[TOOL ERROR] {type(exc).__name__}: {exc}"
    return result if isinstance(result, str) else str(result)


def _format_ranked_candidates(title: str, candidates: Any) -> str:
    lines = [title]
    if not candidates:
        lines.append("(no candidates)")
        return "\n".join(lines)

    for idx, item in enumerate(candidates, start=1):
        if isinstance(item, dict) and "cation" in item and "anion" in item:
            lines.append(f"{idx}. cation: {item.get('cation', '')}")
            lines.append(f"   anion: {item.get('anion', '')}")
            lines.append(f"   prediction: {item.get('prediction', '')}")
        elif isinstance(item, dict) and "solute_SMILES" in item:
            lines.append(f"{idx}. solute_SMILES: {item.get('solute_SMILES', '')}")
            lines.append(f"   prediction: {item.get('prediction', '')}")
        else:
            lines.append(f"{idx}. {item}")
    return "\n".join(lines)


def _format_demo_style_search_output(result: Any) -> Any:
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        return result

    top5_initial, top5_first_round, top5_pubchem = result
    return "\n\n".join(
        [
            "Demo-style optimal ionic liquid search results. Preserve all three Top5 sections when reporting recommendations.",
            _format_ranked_candidates("PubChem search results Top5:", top5_pubchem),
            _format_ranked_candidates("Original dataset Top5:", top5_first_round),
            _format_ranked_candidates("Solvation dataset Top5:", top5_initial),
        ]
    )


def run_demo_consistent_ionic_liquid_search(
    property_string: str = "",
    cation_SMILES: str = "",
    anion_SMILES: str = "",
    solute_SMILES: str = "",
    Max_or_Min: str = "",
    from_solvation_dataset: str = "split",
):
    dataset_mode = (from_solvation_dataset or "split").strip()
    if dataset_mode.lower() in {"demo", "local", "solvation", "solvation_dataset"}:
        dataset_mode = "split"
    elif dataset_mode.lower() in {"pubchem", "broad", "global", "none", "ion_csv"}:
        dataset_mode = None
    result = molecule_search.find_solvation_transfer_energy(
        property_string=property_string,
        cation_SMILES=cation_SMILES,
        anion_SMILES=anion_SMILES,
        solute_SMILES=solute_SMILES,
        Max_or_Min=Max_or_Min,
        from_solvation_dataset=dataset_mode,
    )
    return _format_demo_style_search_output(result)


# Register tools using schemas that match their Python signatures.
TOOLS: List[Tool] = [
    Tool(
        name="web_searcher",
        description="""Use this tool to search for literature-backed scientific information, including chemistry, materials science, batteries, machine learning, and ionic liquids.
        **Important**: This tool returns a concise final answer with one reference, not the full internal Google Scholar result list. It cannot directly search for SMILES strings. Do not hypothesize whether an ion is a cation or anion by yourself; use this tool to find verified information.
        **Input Format:** "{{search query}}"
        **Output:** A brief final summary of the relevant information found, plus one reference.
        **Example1:**
        - **Input:** "What is the abbreviation of ion 1-octylquinuclidinium?"
        - **Output:** "The common abbreviation is QUIN8 (sometimes written as [QUIN8]+). Reference: Molecular modelling of ionic liquids: Situations when charge scaling seems insufficient."
        **Example2:**
        - **Input:** "What is the full name of ion TF2N?"
        - **Output:** "TF2N is the bis(trifluoromethylsulfonyl)imide anion. Reference: Molecular Modeling of Imidazolium-Based [Tf2N-] Ionic Liquids: Microscopic Structure, Thermodynamic and Dynamic Properties, and Segmental Dynamics."
        **Example3:**
        - **Input:** "What are localized high-concentration electrolytes in lithium batteries?"
        - **Output:** "Localized high-concentration electrolytes are formulations that preserve the local Li+ coordination environment of a high-salt electrolyte to achieve a wide electrochemical window and form stable SEI, especially on Li metal and Si anodes, while maintaining practical bulk properties. Reference: Localized high-concentration electrolytes for lithium batteries."
        **Example4:**
        - **Input:** "What is DECIMER used for in chemical structure recognition?"
        - **Output:** "DECIMER is a deep-learning-based optical chemical structure recognition (OCSR) toolkit and platform used to detect, segment, and convert chemical structure images from scientific documents, including printed, scanned, and hand-drawn depictions, into machine-readable representations such as SMILES. Reference: DECIMER 1.0: deep learning for chemical image recognition using transformers."
        """,
        func=search_module,
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what you want to search"}
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="pubchem_name_to_smiles_converter",
        description="""
        Use this tool to convert a chemical's common or registry name into its corresponding SMILES string using PubChem.
        **Input Format:** "{{search query}}"
        **Output:** A brief summary of the SMILES string found for the given chemical name.
        **Example:**
        - **Input:** "What is the smiles of Bis(trifluoromethylsulfonyl)imide?"
        - **Output:** "Here is the SMILES for bis(trifluoromethylsulfonyl)imide (often abbreviated TF2N−):\nO=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F"
        """,
        func=name_to_smiles_module,
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what you want to search"}
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="molecule_processor",
        description="""Use this tool to convert molecule input into canonical SMILES.
        It accepts either a normal SMILES string or a local molecule image path.

        **Input Format:**
        - molecule_input: a SMILES string or a local image path such as "C:/path/molecule.png".
        - input_type: "auto", "smiles", or "image". Use "auto" unless the input is ambiguous.

        **Behavior:**
        - If the input is a SMILES string, this tool canonicalizes it with RDKit.
        - If the input is an image path, this tool uses DECIMER to recognize a SMILES string, then canonicalizes it with RDKit.
        - DECIMER is slow on first use because it loads the model. Avoid calling this tool repeatedly on the same image in one agent run.

        **Output:** Canonical SMILES string, or a tool error if the input cannot be processed.

        **Examples:**
        - **Input:** molecule_input="C(#N)C1=C(N=C([N-]1)C(F)(F)F)C#N", input_type="smiles"
        - **Output:** "N#Cc1nc(C(F)(F)F)[n-]c1C#N"
        - **Input:** molecule_input="C:/Users/Name/Desktop/input.png", input_type="image"
        - **Output:** "O=S(=O)(C(F)(F)F)[N-]S(=O)(=O)C(F)(F)F"
        """,
        func=molecule_processor,
        parameters={
            "type": "object",
            "properties": {
                "molecule_input": {
                    "type": "string",
                    "description": "A SMILES string or local image path.",
                },
                "input_type": {
                    "type": "string",
                    "description": "Use 'auto', 'smiles', or 'image'. Defaults to 'auto'.",
                },
            },
            "required": ["molecule_input"],
        },
    ),
    Tool(
        name="property_calculator",
        description="""
        Use this calculator to compute various properties of ionic liquids. Note that only one type of property for one system can be calculated at a time.

        **Input Format:** {{property_string}}, {{cation_SMILES}}, {{anion_SMILES}}, {{solute_SMILES}}, {{solvent_SMILES}}, {{Temp}}

        - **property_string**: Choose one of the following properties: 'solvation', 'transfer', 'melt', 'tension', 'density', 'viscosity', 'hydration', 'transfer_organic'.
        - **cation_SMILES**: SMILES string of the cation.
        - **anion_SMILES**: SMILES string of the anion.
        - **solute_SMILES**: SMILES string of the solute.
        - **solvent_SMILES**: SMILES string of the organic solvent.
        - **Temp**: Temperature in Kelvin. Default is '298' if not specified.

        Different properties require different inputs:
        - **Solvation, transfer, hydration:** Provide 'cation_SMILES', 'anion_SMILES' and 'solute_SMILES'.
        - **Melt, tension, density, viscosity:** Provide 'cation_SMILES' and 'anion_SMILES'.
        - **Transfer organic:** Provide 'solute_SMILES' and 'solvent_SMILES'.

        Free-energy direction and sign convention:
        - **solvation** is the free energy for moving the solute from air/gas phase to the ionic liquid.
        - **transfer** is the free energy for moving the solute from the ionic liquid to water.
        - **transfer_organic** is the free energy for moving the solute from the organic solvent to water; 'solvent_SMILES' is the organic source phase.
        - **hydration** is the free energy for moving the solute from air/gas phase to water.
        - The reported sign follows these directions. If the user asks about the reverse direction, change the sign of the returned free energy before interpreting it.

        Based on the user's prompt, fill in the SMILES strings for 'cation', 'anion', 'solute' and 'solvent'. For any missing information, use an empty string. If the temperature is provided in the user prompt, include it; otherwise, use the default value.

        **Important:** If the calculator returns a warning, retain this information and notify the user.

        **Example:**

        - **Input:** "transfer", "CC[n+]1ccn(C)c1", "[S-]C#N", "CCCO", "", 298
        - **Output:** "0.1893 kcal/mol"
        """,
        func=property_cal.calculator,
        parameters={
            "type": "object",
            "properties": {
                "property_string": {
                    "type": "string",
                    "description": "A string indicating the property to calculate",
                },
                "cation_SMILES": {"type": "string", "description": "SMILES of cation"},
                "anion_SMILES": {"type": "string", "description": "SMILES of anion"},
                "solute_SMILES": {"type": "string", "description": "SMILES of solute"},
                "solvent_SMILES": {
                    "type": "string",
                    "description": "SMILES of solvent",
                },
                "Temp": {"type": "string", "description": "Temperature"},
            },
            "required": ["property_string"],
        },
    ),
    Tool(
        name="optimal_ionic_liquid_searcher",
        description="""Use this tool to find the best optimal solutes or ionic liquid combinations (cation and anion) that maximize or minimize a specified property (either solvation energy or transfer energy).

        **Functionality:**

        - **Find Optimal Solute:** Given a specific ionic liquid (defined by cation and anion SMILES strings), the tool searches through a list of solute SMILES strings to find the best solutes that result in the maximum or minimum value of the specified property.
        - **Find Optimal Ionic Liquid:** Given a specific solute (defined by its SMILES string), the tool searches through combinations of cation and anion SMILES strings to find the best ionic liquids that result in the maximum or minimum value of the specified property.
        - **Output format:** For ionic-liquid searches, the tool returns three demo-style sections: PubChem search results Top5, Original dataset Top5, and Solvation dataset Top5. Preserve all 15 entries when making recommendations unless the user asks for a shorter summary.

        **Input Format:**
        Pass arguments as separate fields, not as a comma-separated query string.
        - To **find the optimal solute**: provide property_string, cation_SMILES, anion_SMILES, and Max_or_Min. Leave solute_SMILES empty.
        - To **find the optimal ionic liquid**: provide property_string, solute_SMILES, and Max_or_Min. Leave cation_SMILES and anion_SMILES empty.

        **Parameters:**

        - **property_string**: "solvation" or "transfer" (the property to optimize).
        - **cation_SMILES**: SMILES string of the cation (provide when searching for optimal solute).
        - **anion_SMILES**: SMILES string of the anion (provide when searching for optimal solute).
        - **solute_SMILES**: SMILES string of the solute (provide when searching for optimal ionic liquid).
        - **Max_or_Min**: "Max" or "Min" (whether to find the maximum or minimum value).
        - **from_solvation_dataset**: optional; defaults to "split" for demo-consistent behavior, meaning candidates start from the local solvation dataset instead of the larger ion CSV/PubChem-first search. Use "pubchem" only when the user explicitly asks for broader exploration.


        **Important Notes:**

        - **Provide Either Cation and Anion or Solute SMILES Only:** Do not input all SMILES simultaneously. Provide either the cation and anion SMILES (when searching for the optimal solute) or the solute SMILES (when searching for the optimal ionic liquid), but not both sets at the same time.
        - **Use empty strings for unused SMILES fields.** Do not pack multiple values into property_string.
        - **Demo-consistent candidate pool:** For optimal ionic-liquid searches, use from_solvation_dataset="split" unless the user explicitly asks for a broader PubChem-style exploration.
        - **Free-energy direction and sign convention:** "solvation" predictions are for air/gas phase to ionic liquid. "transfer" predictions are for ionic liquid to water. The returned prediction sign follows these directions.
        - **Reverse directions:** If the user asks for the opposite direction, invert the sign in your interpretation. For optimization, convert the objective before choosing Max_or_Min: maximizing a reverse-direction free energy means minimizing the raw model value, and minimizing a reverse-direction free energy means maximizing the raw model value.

        **Examples:**

        - **Finding Optimal Solute:**
        - **Input:** property_string="solvation", cation_SMILES="CC[n+]1ccn(C)c1", anion_SMILES="O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F", solute_SMILES="", Max_or_Min="Max"
        - **Explanation:** Searches for the solute that maximizes solvation energy with the given cation and anion. Additionally, it explores similar solutes via PubChem to identify potentially more optimal candidates.
        - **Output:** three lists of dictionaries with keys 'solute_SMILES' and 'prediction'

        - **Finding Optimal Ionic Liquid:**
        - **Input:** property_string="transfer", cation_SMILES="", anion_SMILES="", solute_SMILES="C1COCCO1", Max_or_Min="Min"
        - **Explanation:** Searches for the ionic liquid combination that minimizes transfer energy with the given solute. It also explores similar cations and anions via PubChem to discover more optimal ionic liquid formulations.
        - **Output:** formatted text with three Top5 sections: PubChem search results, Original dataset, and Solvation dataset.
        """,
        func=run_demo_consistent_ionic_liquid_search,
        parameters={
            "type": "object",
            "properties": {
                "property_string": {
                    "type": "string",
                    "description": "Property to optimize: 'solvation' or 'transfer'.",
                },
                "cation_SMILES": {"type": "string", "description": "SMILES of cation; empty when searching ionic liquids for a solute."},
                "anion_SMILES": {"type": "string", "description": "SMILES of anion; empty when searching ionic liquids for a solute."},
                "solute_SMILES": {"type": "string", "description": "SMILES of solute; empty when searching solutes for a fixed ionic liquid."},
                "Max_or_Min": {"type": "string", "description": "Use 'Max' or 'Min'."},
                "from_solvation_dataset": {"type": "string", "description": "Optional. Defaults to 'split' for demo-consistent local solvation-dataset search. Use 'pubchem' for broader exploration only if requested."},
            },
            "required": ["property_string", "Max_or_Min"],
        },
    ),
    Tool(
        name="code_interpreter",
        description="""Execute concise Python code. No external network access is permitted. Available common libraries may include numpy, pandas, scipy, rdkit, sklearn, matplotlib, PIL/Pillow, json, csv, math, statistics, and re. Always use print(...) to expose values you want to see. Keep snippets short and avoid long-running loops or file writes.""",
        func=run_python_code,
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute. Use print(...) to surface values.",
                }
            },
            "required": ["code"],
        },
    ),
]

# OpenAI-compatible client instance.
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


def _build_openai_tools():
    return [t.to_openai_tool() for t in TOOLS]


def _call_local_tool(tool_name: str, args: Dict[str, Any]) -> str:
    """Convert tool output to bounded text before returning it to the model."""
    tool = next((t for t in TOOLS if t.name == tool_name), None)
    if tool is None:
        return f"[TOOL ERROR] Unknown tool: {tool_name}"

    try:
        result = tool.func(**args)
    except TypeError as e:
        # Report signature mismatches without interrupting the agent loop.
        return f"[TOOL ERROR] TypeError while calling {tool_name} with args {args}: {e}\n{traceback.format_exc(limit=1)}"
    except Exception as e:
        return f"[TOOL ERROR] {type(e).__name__}: {e}\n{traceback.format_exc(limit=1)}"

    # Convert structured results to a stable textual representation.
    if isinstance(result, (dict, list)):
        text = json.dumps(result, ensure_ascii=False)
    else:
        text = str(result)

    MAX_TOOL_RETURN = 12000  # Prevent oversized tool messages.
    if len(text) > MAX_TOOL_RETURN:
        text = (
            text[:MAX_TOOL_RETURN]
            + f"\n...[TRUNCATED {len(text) - MAX_TOOL_RETURN} chars]"
        )
    return text


def run_and_evaluate_agent(
    input_query: str,
    system_prompt: Optional[str] = None,
    max_iterations: int = 30,
    temperature: float = 0.0,
    trace: bool = True,
    image_path: Optional[str] = None,
    image_mime: str = "image/jpeg",
    image_paths: Optional[List[str]] = None,
    image_mimes: Optional[Any] = None,
    image_detail: Optional[str] = "high",
    provider_config: Optional[Dict[str, Any]] = None,
) -> str:
    tracer = StepTracer(enable_print=trace)
    sys_prompt = system_prompt or SYSTEM_PROMPT
    user_text = (
        input_query
        + " Remember to end your thought immediately after you find the final answer."
    )

    attached_image_paths: List[str] = []
    if image_paths:
        attached_image_paths.extend(str(path) for path in image_paths if path)
    if image_path:
        attached_image_paths.append(str(image_path))
    attached_image_paths = list(dict.fromkeys(attached_image_paths))

    def _infer_image_mime(path: str, fallback: str) -> str:
        suffix = Path(path).suffix.lower()
        return {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }.get(suffix, fallback)

    def _mime_for_image(index: int, path: str) -> str:
        if isinstance(image_mimes, dict):
            return image_mimes.get(path) or image_mimes.get(str(index + 1)) or _infer_image_mime(path, image_mime)
        if isinstance(image_mimes, (list, tuple)) and index < len(image_mimes):
            return image_mimes[index]
        return _infer_image_mime(path, image_mime)

    if attached_image_paths:
        user_text += "\nAttached image local paths available to tools:"
        for idx, path in enumerate(attached_image_paths, start=1):
            user_text += f"\nImage {idx}: {path}"
        user_text += (
            "\nUse visual reasoning for ordinary plots, tables, and photos. "
            "For precise graph reading, code_interpreter may be used lightly to obtain image size or related image information. "
            "Call molecule_processor only for attached images that appear to contain molecular structures."
        )

    user_content: Any = user_text
    if attached_image_paths:
        user_content = [{"type": "text", "text": user_text}]
        for idx, path in enumerate(attached_image_paths):
            image_url = {"url": image_to_data_url(path, _mime_for_image(idx, path))}
            if image_detail:
                image_url["detail"] = image_detail
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": image_url,
                }
            )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": user_content,
        },
    ]
    tools_for_openai = _build_openai_tools()
    if provider_config is None:
        provider_config = DEFAULT_PROVIDER_CONFIG

    for step in range(1, max_iterations + 1):
        request_kwargs: Dict[str, Any] = {
            "model": MODEL,
            "temperature": temperature,
            "messages": messages,
            "tools": tools_for_openai,
            "tool_choice": "auto",
        }

        extra_body: Dict[str, Any] = {}
        if provider_config:
            extra_body["provider"] = provider_config
        if extra_body:
            request_kwargs["extra_body"] = extra_body

        resp = client.chat.completions.create(**request_kwargs)

        choice = resp.choices[0]
        msg = choice.message

        # Treat assistant content as a concise rationale or summary.
        brief_reason = (msg.content or "").strip()
        if brief_reason:
            tracer.log_rationale(step, brief_reason)

        if msg.tool_calls:
            # Preserve the assistant tool-call message in conversation history.
            messages.append(
                {
                    "role": "assistant",
                    "content": brief_reason,  # Keep the concise rationale.
                    "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
                }
            )

            # Execute each returned tool call.
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                tracer.log_tool_call(step, name, args)

                observation = _call_local_tool(name, args)
                tracer.log_observation(step, name, observation)

                # Return the observation to the model.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": name,
                        "content": observation,
                    }
                )
            # Continue the ReAct loop.
            continue
        if not msg.tool_calls:
            final_text = (msg.content or "").strip()
            if final_text.startswith("Final Answer:"):
                return final_text
            if final_text:
                messages.append({"role": "assistant", "content": final_text})
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Your previous message was not a valid final answer and did not contain a real API tool call. "
                            "If you need a tool, call it through the function-calling API instead of writing tool_call as text. "
                            "If the task is complete, reply exactly with:\nFinal Answer:\n<answer>"
                        ),
                    }
                )
                continue

            # Prompt once more for a correctly formatted final answer.
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "You returned an empty message. If you need a tool, call it through the function-calling API. "
                        "If the task is complete, reply exactly with:\nFinal Answer:\n<answer>"
                    ),
                }
            )
            continue
    fallback = "I stopped after reaching the maximum number of iterations without a final answer."
    tracer.log_final(fallback)
    return fallback


def main() -> None:
    """Run the agent from the command line."""
    parser = argparse.ArgumentParser(description="Run the AIonopedia agent demo.")
    parser.add_argument("input_query", help="Question or task for the agent.")
    parser.add_argument(
        "--image",
        dest="image_paths",
        action="append",
        default=None,
        help="Optional local image path; repeat the option for multiple images.",
    )
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Suppress step-by-step tool trace printing.",
    )
    args = parser.parse_args()
    result = run_and_evaluate_agent(
        input_query=args.input_query,
        max_iterations=args.max_iterations,
        temperature=args.temperature,
        trace=not args.no_trace,
        image_paths=args.image_paths,
    )
    print(result)


if __name__ == "__main__":
    main()
