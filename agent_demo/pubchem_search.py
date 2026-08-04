import time
import requests
import xml.etree.ElementTree as ET
from urllib.parse import quote
from collections import Counter
from rdkit import Chem
from utils import find_equivalent_smiles
from utils import BASE_URL, API_KEY, DEFAULT_PROVIDER_CONFIG, MODEL
from openai import OpenAI
def get_most_common_smiles_component(common_name: str) -> str:
    """Fetch SMILES strings using NCBI E-Utilities and PubChem PUG REST API,
    then find the most common component after splitting by '.'."""
    # URL-encode the query for NCBI E-Utilities.
    encoded_name = quote(common_name)
    # Search the PubChem Compound database through Entrez.
    esearch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pccompound&term={encoded_name}&retmax=100"
    esearch_response = requests.get(esearch_url)
    if esearch_response.status_code == 200:
        # Parse compound IDs from the XML response.
        root = ET.fromstring(esearch_response.content)
        cid_list = [elem.text for elem in root.findall('.//Id')]
        if cid_list:
            max_cids = 100
            cid_list = cid_list[:max_cids]
            cids = ','.join(cid_list)
            # Retrieve SMILES for the matched CIDs through PUG REST.
            property_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}/property/ConnectivitySMILES/JSON"
            property_response = requests.get(property_url)
            if property_response.status_code == 200:
                property_data = property_response.json()
                if 'PropertyTable' in property_data and 'Properties' in property_data['PropertyTable']:
                    smiles_list = [item['ConnectivitySMILES'] for item in property_data['PropertyTable']['Properties']]
                    # Rank dot-separated components by occurrence frequency.
                    smiles_components = []
                    for smiles in smiles_list:
                        components = smiles.split('.')
                        smiles_components.extend(components)
                    component_counts = Counter(smiles_components)
                    most_common_component, freq = component_counts.most_common(1)[0]
                    mol = Chem.MolFromSmiles(most_common_component)
                    total_charge = Chem.rdmolops.GetFormalCharge(mol)
                    if freq > 50 and total_charge != 0:
                        return find_equivalent_smiles(most_common_component)
                    else:
                        return get_smiles_by_name(common_name)
                else:
                    return "No SMILES found."
            else:
                return f"Error fetching properties from PubChem: {property_response.status_code}"
        else:
            return get_smiles_by_name(common_name)
    else:
        return f"Error searching PubChem: {esearch_response.status_code}"


def _sids_from_substance_name(name: str):
    """Find Substance IDs for names that may not have Compound records."""
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    encoded = quote(name)
    url = f"{base}/substance/name/{encoded}/sids/JSON?name_type=word"
    r = requests.get(url, timeout=10)
    if r.status_code == 200:
        return r.json().get("IdentifierList", {}).get("SID", [])
    return []

def _cids_from_sids_via_pug(sids, component: bool = False):
    """Map SIDs to CIDs, optionally returning salt or complex components."""
    if not sids:
        return []
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    sid_str = ",".join(map(str, sids[:200]))  # Keep the request URL bounded.
    url = f"{base}/substance/sid/{sid_str}/cids/JSON"
    if component:
        url += "?type=component"
    r = requests.get(url, timeout=10)
    if r.status_code == 200:
        return r.json().get("IdentifierList", {}).get("CID", [])
    return []

def _cids_from_sids_via_elink(sids):
    """Use Entrez ELink as a fallback for mapping Substance IDs to CIDs."""
    if not sids:
        return []
    elink = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
    cids = []
    for i in range(0, len(sids), 150):
        batch = sids[i:i+150]
        params = {
            "dbfrom": "pcsubstance",
            "db": "pccompound",
            "retmode": "json",
            "id": ",".join(map(str, batch)),
        }
        r = requests.get(elink, params=params, timeout=10)
        if r.status_code == 200:
            data = r.json()
            for ls in data.get("linksets", []):
                for ldb in ls.get("linksetdbs", []):
                    if ldb.get("dbto") == "pccompound":
                        cids.extend(ldb.get("links", []))
    # Deduplicate while preserving response order.
    return list(dict.fromkeys(cids))

def _fetch_smiles_by_cids(cids, prop="ConnectivitySMILES"):
    """Fetch one SMILES property for a collection of PubChem CIDs."""
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid"
    cid_str = ",".join(map(str, cids))
    r = requests.get(f"{base}/{cid_str}/property/{prop}/JSON", timeout=10)
    r.raise_for_status()
    tbl = r.json().get("PropertyTable", {}).get("Properties", [])
    return [row.get(prop, "") for row in tbl if row.get(prop)]

def get_smiles_by_name(name: str) -> str:
    """Resolve a raw chemical name through progressively broader lookups.

    The lookup tries an exact Compound name, a Compound word match, and then
    the Substance SID-to-CID routes. The original name is used unchanged.
    """
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    encoded = quote(name)

    # 1. Exact Compound synonym match.
    try:
        url_exact = f"{base}/compound/name/{encoded}/property/ConnectivitySMILES/JSON"
        resp = requests.get(url_exact, timeout=10)
        if resp.status_code == 200:
            props = resp.json().get("PropertyTable", {}).get("Properties", [])
            if props and props[0].get("ConnectivitySMILES"):
                return find_equivalent_smiles(props[0]["ConnectivitySMILES"])
    except requests.exceptions.RequestException:
        pass  # Continue through the fallback chain.

    # 2. Compound word match, followed by CID-to-SMILES lookup.
    try:
        url_word = f"{base}/compound/name/{encoded}/cids/JSON?name_type=word"
        r = requests.get(url_word, timeout=10)
        if r.status_code == 200:
            cids = r.json().get("IdentifierList", {}).get("CID", [])
            if cids:
                smiles_list = _fetch_smiles_by_cids(cids[:100])
                if smiles_list:
                    return find_equivalent_smiles(smiles_list[0]) + \
                           " Note: This SMILES is obtained via word match; please check its correctness, including whether the charge is correct and whether it is a substring of the returned SMILES string."
    except requests.exceptions.RequestException:
        pass

    # 3. Substance lookup, including component CIDs for salts or complexes.
    try:
        sids = _sids_from_substance_name(name)
        if sids:
            # Prefer the direct SID-to-CID mapping.
            cids = _cids_from_sids_via_pug(sids, component=False)
            # Fall back to component CIDs, then Entrez ELink.
            if not cids:
                cids = _cids_from_sids_via_pug(sids, component=True)
            if not cids:
                cids = _cids_from_sids_via_elink(sids)
            if cids:
                smiles_list = _fetch_smiles_by_cids(cids[:100])
                if smiles_list:
                    return find_equivalent_smiles(smiles_list[0]) + \
                           " Note: Found via SID→CID mapping (including components); please check its correctness, including whether the charge is correct and whether it is a substring of the returned SMILES string."
    except requests.exceptions.RequestException:
        pass


    return "No matching compounds found."


def name_to_smiles_module(query:str):
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "pubchem_name_to_smiles",
                "description": ("""Use this tool to convert molecule names to their corresponding SMILES strings using the PubChem API.
                **Input Format:** "{{molecule_name}}"
                **Output:** The SMILES string of the given molecule name.
                **Example:**
                - **Input:** "trihexyl(tetradecyl)phosphonium" (Note that abbreviations like 'P66614' are not accepted)
                - **Output:** "CCCCCCCCCCCCCC[P+](CCCCCC)(CCCCCC)CCCCCC"
                **Important:** PubChem may return a neutral acid/base form. The assistant must validate whether the requested ionic-liquid component should be returned as an ion.
                """),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "common_name": {"type": "string", "description": "full name of the ionic liquid component" }
                    },
                    "required": ["common_name"],
                }
            }
        }
    ]

    system_prompt = """
        You are an expert chemical assistant specializing in ionic liquids.
        Your task is to convert ionic liquid component names into their corresponding SMILES strings using the pubchem_name_to_smiles tool.

        Workflow:
        1. First, call the pubchem_name_to_smiles tool with the clean component name.
        2. Treat the tool result as a raw PubChem candidate, not automatically as the final answer.
        3. Before finalizing, check whether the user is asking for an ionic-liquid ion/component and whether the returned SMILES has the correct formal charge.
        4. If PubChem returns a neutral acid/base form for an ion, manually adjust only charges/valence to the ionic form. Do not add or remove atoms.
        5. If the tool fails, convert the ion name to a likely neutral parent, search again if useful, then manually adjust to the ionic form.

        Ionic-liquid charge conventions:
        - Names ending in "-ium" are usually cations and should normally contain a positive charge in the final SMILES.
        - Sulfonyl imide anions are commonly requested by names such as bis(fluorosulfonyl)imide, bis(trifluoromethylsulfonyl)imide, FSI, TFSI, Tf2N, TF2N, or NTf2.
        - In ionic-liquid context, these sulfonyl imide names usually mean the deprotonated anion, not the neutral imide acid.
        - If PubChem returns a neutral sulfonyl imide with an N-H center, convert that nitrogen to [N-].

        Examples of required final corrections:
        - Raw PubChem: O=S(=O)(F)NS(=O)(=O)F for bis(fluorosulfonyl)imide.
          Final ionic-liquid anion SMILES: O=S(=O)(F)[N-]S(=O)(=O)F.
        - Raw PubChem: O=S(=O)(C(F)(F)F)NS(=O)(=O)C(F)(F)F for bis(trifluoromethylsulfonyl)imide.
          Final ionic-liquid anion SMILES: O=S(=O)(C(F)(F)F)[N-]S(=O)(=O)C(F)(F)F.

        Final answer format:
        Return only the corrected SMILES string. Do not include explanations, notes, Markdown, or extra text.
    """

    tool_map = {
        "pubchem_name_to_smiles": get_most_common_smiles_component,
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    # Force the first response to call the PubChem lookup tool.
    resp1 = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=messages,
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "pubchem_name_to_smiles"}},
        **_provider_request_kwargs(),
    )
    msg1 = resp1.choices[0].message

    # Execute every tool call in the order returned by the model.
    if getattr(msg1, "tool_calls", None):
        messages.append({"role": "assistant", "tool_calls": msg1.tool_calls, "content": msg1.content or ""})
        for tc in msg1.tool_calls:
            fn_name = tc.function.name
            fn_args = tc.function.arguments or "{}"
            fn = tool_map.get(fn_name)
            if fn is None:
                tool_output = f"Tool '{fn_name}' is not implemented."
            else:
                import json
                args = json.loads(fn_args) if isinstance(fn_args, str) else fn_args
                tool_output = fn(**args)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": fn_name,
                "content": tool_output if isinstance(tool_output, str) else str(tool_output),
            })
            print(fn_args, "\n", tool_output)
    else:
        # Defensive fallback for providers that ignore the forced tool choice.
        messages.append({
            "role": "tool",
            "tool_call_id": "forced_call_fallback",
            "name": "pubchem_name_to_smiles",
            "content": "No tool output (fallback).",
        })

    final_text = None
    for _ in range(1, 5):
        resp = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            **_provider_request_kwargs(),
        )
        msg = resp.choices[0].message

        # Preserve the assistant message and any tool calls in conversation history.
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": getattr(msg, "tool_calls", None),
        })

        tool_calls = getattr(msg, "tool_calls", None)

        if not tool_calls:
            # No tool call means the model has produced its final response.
            final_text = msg.content or ""
            break

        # Execute multiple tool calls serially and preserve their order.
        for _, tc in enumerate(tool_calls):

            fn_name = tc.function.name
            fn_args = tc.function.arguments or "{}"
            fn = tool_map.get(fn_name)

            if fn is None:
                tool_output = f"Tool '{fn_name}' is not implemented."
            else:
                import json
                try:
                    args = (
                        json.loads(fn_args)
                        if isinstance(fn_args, str)
                        else (fn_args or {})
                    )
                except Exception as error:
                    tool_output = (
                        f"Failed to parse tool arguments: {error}"
                    )

                    print(fn_args, "\n", tool_output)

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": fn_name,
                            "content": tool_output,
                        }
                    )

                    continue
                if fn is not None:
                    try:
                        tool_output = fn(**args) if args else fn()
                    except TypeError:
                        tool_output = fn(*args.values()) if isinstance(args, dict) else fn(args)
            print(fn_args,"\n", tool_output)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": fn_name,
                "content": tool_output if isinstance(tool_output, str) else str(tool_output),
            })

    if final_text is None:
        # Disable tools for one final request if no text answer was produced.
        resp_final = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=messages,
            tools=tools,
            tool_choice="none",
            **_provider_request_kwargs(),
        )
        final_text = resp_final.choices[0].message.content or ""

    return final_text





def _provider_request_kwargs():
    if DEFAULT_PROVIDER_CONFIG:
        return {
            "extra_body": {
                "provider": DEFAULT_PROVIDER_CONFIG,
            }
        }
    return {}












def query_pubchem_for_similar_compounds(smiles, threshold=75, n_records=5):
    """Request similar PubChem compounds and return CIDs or a ListKey."""
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastsimilarity_2d/smiles/cids/JSON"
    r = requests.post(
        url,
        params={"Threshold": threshold},
        data={"smiles": smiles},
        timeout=60,
    )
    r.raise_for_status()
    response = r.json()
    if "IdentifierList" in response:
        return response["IdentifierList"].get("CID", [])[:n_records]
    if "Waiting" in response:
        return response["Waiting"]["ListKey"]
    raise ValueError(f"Unexpected PubChem fastsimilarity response: {response}")


def check_and_download(key, attempts=30, delay=2):
    """Poll a PubChem ListKey until its CID result becomes available."""
    if isinstance(key, (list, tuple)):
        return list(key)

    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/listkey/{key}/cids/JSON"
    last_detail = ""
    for attempt in range(1, attempts + 1):
        r = requests.get(url, timeout=30)
        try:
            response = r.json()
        except ValueError:
            response = {}

        if r.status_code == 200:
            if "IdentifierList" in response:
                return response["IdentifierList"].get("CID", [])
            if "Waiting" in response:
                last_detail = str(response)
                print(f"PubChem listkey waiting ({attempt}/{attempts})...")
                time.sleep(delay)
                continue
            last_detail = str(response)
        elif r.status_code in {202, 429, 503, 504}:
            last_detail = response or r.text[:500]
            print(f"PubChem listkey not ready/status {r.status_code} ({attempt}/{attempts})...")
            time.sleep(delay)
            continue
        else:
            detail = response or r.text[:500]
            raise requests.HTTPError(
                f"{r.status_code} Error while fetching PubChem listkey {key}: {detail}",
                response=r,
            )

        time.sleep(delay)
    raise ValueError(f"Unable to fetch PubChem listkey result for {key}. Last response: {last_detail}")


def smiles_from_pubchem_cids(cids, batch_size=100):
    """Fetch and validate canonical SMILES for PubChem CIDs."""
    all_smiles = []
    if not cids:
        return all_smiles
    # Batch CIDs to keep request URLs bounded.
    for i in range(0, len(cids), batch_size):
        batch_cids = cids[i:i+batch_size]
        cids_str = ','.join(map(str, batch_cids))
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids_str}/property/CanonicalSMILES/JSON"
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            try:
                properties = r.json()["PropertyTable"]["Properties"]
                for item in properties:
                    smiles = item.get("CanonicalSMILES") or item.get("ConnectivitySMILES")
                    if smiles:
                        # Retain only SMILES that RDKit can parse.
                        mol = Chem.MolFromSmiles(smiles)
                        if mol is not None:
                            all_smiles.append(smiles)
                        else:
                            print(f"Invalid SMILES skipped: {smiles}")
            except KeyError:
                print(f"Malformed PubChem response for CID batch: {batch_cids}")
                continue
        else:
            print(f"PubChem request failed with status {r.status_code}; CID batch: {batch_cids}")
            continue
    return all_smiles
