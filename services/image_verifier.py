import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import requests
from PIL import Image, ImageDraw, ImageFont
import io
import base64
# Support multiple known import paths for SerpApi client
GoogleSearch = None  # type: ignore
try:
    from serpapi import GoogleSearch as _GS  # preferred per docs
    GoogleSearch = _GS
except Exception:
    try:
        from serpapi.google_search_results import GoogleSearch as _GS  # alt path
        GoogleSearch = _GS
    except Exception:
        try:
            from google_search_results import GoogleSearch as _GS  # legacy/dist name
            GoogleSearch = _GS
        except Exception:
            GoogleSearch = None  # client unavailable; will fall back to HTTP
from config import config
from dotenv import load_dotenv

load_dotenv()

# Optional DSPy integration (no dependency required). Set USE_DSPY=true to enable if installed.
HAS_DSPY = False
try:
    import dspy as _dspy  # type: ignore
    HAS_DSPY = True
except Exception:
    HAS_DSPY = False

class ImageVerifier:
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the ImageVerifier with SerpApi credentials
        
        Args:
            api_key: SerpApi API key. If None, will try to get from environment
        """
        self.api_key = api_key or config.SERP_API_KEY
        if not self.api_key:
            raise ValueError("SERP_API_KEY environment variable or api_key parameter is required")
        
        # SerpApi endpoints
        self.base_url_json = "https://serpapi.com/search.json"  # for GET with image_url
        self.base_url_form = "https://serpapi.com/search"       # for POST form with image_content
        
    async def verify(self, image_path: Optional[str], claim_context: str, claim_date: str, image_url: Optional[str] = None) -> Dict[str, Any]:
        """
        Verify an image and generate a visual counter-measure if false context is detected
        
        Args:
            image_path: Path to the image file
            claim_context: The claimed context of the image
            claim_date: The claimed date of the image
            
        Returns:
            Dictionary with verification results and output file path
        """
        try:
            # Perform reverse image search
            print("[verify] start", {"claim_context": claim_context, "claim_date": claim_date, "has_image_path": bool(image_path), "has_image_url": bool(image_url)})
            if os.getenv("USE_DSPY", "false").lower() == "true":
                if HAS_DSPY:
                    print("[verify] dspy_enabled", True)
                else:
                    print("[verify] dspy_missing", "Set USE_DSPY=false or install dspy to enable")
            search_results = await self._reverse_image_search(image_path=image_path, image_url=image_url)
            
            if not search_results or (not search_results.get("inline_images") and not search_results.get("image_results")):
                return {
                    "verified": False,
                    "message": "No search results found",
                    "details": {"search_results": search_results}
                }
            
            # Build evidence from SerpApi (no local heuristics for verdict)
            evidence = self._collect_evidence(search_results)
            print("[verify] serpapi_counts", {
                "image_results": len(search_results.get("image_results", [])) if isinstance(search_results, dict) else None,
                "inline_images": len(search_results.get("inline_images", [])) if isinstance(search_results, dict) else None,
                "status": (search_results.get("search_metadata", {}) or {}).get("status") if isinstance(search_results, dict) else None,
            })
            print("[verify] evidence_collected", {"count": len(evidence), "sample_titles": [e.get("title") for e in evidence[:3]]})

            # Ask Gemini to produce structured verdict + structured claim parse with citations
            filtered_evidence = self._rank_and_filter_evidence(evidence, claim_context, top_k=12)
            print("[verify] preparing_llm_request", {"evidence_count": len(filtered_evidence)})
            llm = self._summarize_with_gemini_structured(
                claim_context=claim_context,
                claim_date=claim_date,
                evidence=filtered_evidence,
            )
            validator = {"passed": False, "reasons": [], "checks": {}}
            debug_details = {}
            if llm:
                print("[verify] llm_keys", list(llm.keys()))
                base_verdict = (llm.get("verdict") or "uncertain").lower()
                relation_verdict = (llm.get("relation_verdict") or base_verdict).lower()
                # If relation is explicitly false, force overall false
                verdict = "false" if relation_verdict == "false" else base_verdict
                summary = llm.get("summary") or ""
                sources = llm.get("top_sources") or self._top_sources(filtered_evidence, 3)
                # Run validator: require citations for all extracted parts and relation co-mention
                validator, debug_details = self._validate_llm_parse(
                    claim_text=claim_context,
                    evidence=filtered_evidence,
                    llm=llm,
                )
                if not validator.get("passed", False):
                    verdict = "uncertain" if verdict == "true" else verdict
                if verdict == "true":
                    from urllib.parse import urlparse
                    cited_idx = set()
                    cp = (llm.get("claim_parse") or {}).get("citations") or {}
                    for key, val in cp.items():
                        if isinstance(val, list):
                            if key in ["entities","roles"]:
                                for arr in val:
                                    for j in (arr or []):
                                        try:
                                            cited_idx.add(int(j))
                                        except Exception:
                                            pass
                            else:
                                for j in val:
                                    try:
                                        cited_idx.add(int(j))
                                    except Exception:
                                        pass
                    domains = set()
                    for ix in cited_idx:
                        if 0 <= ix < len(filtered_evidence):
                            lk = filtered_evidence[ix].get("link") or ""
                            try:
                                net = urlparse(lk).netloc
                            except Exception:
                                net = ""
                            if net:
                                domains.add(net)
                    print("[verify] domain_independence", {"cited_count": len(cited_idx), "domains": list(domains)})
                    if len(domains) < 2:
                        verdict = "uncertain"
                        validator.setdefault("reasons", []).append("Insufficient domain independence for true verdict")
                print("[verify] gemini_structured", {"verdict": verdict, "summary_preview": summary[:120]})
                print("[verify] validator", validator)
                print("[verify] debug_details_keys", list(debug_details.keys()))
            else:
                # Fallback minimal output
                verdict = "uncertain"
                summary = self._fallback_summary("uncertain", claim_context, claim_date, None, None, None)
                sources = self._top_sources(filtered_evidence, 3)
                print("[verify] gemini_structured_none_fallback", {"verdict": verdict, "summary_preview": summary[:120]})

            if verdict != "false":
                resp = {
                    "verdict": verdict,
                    "summary": summary,
                    "message": summary,
                    "sources": sources,
                    "claim_context": claim_context,
                    "claim_date": claim_date,
                    "validator": validator,
                }
                if config.DEBUG:
                    resp["debug"] = debug_details
                return resp
            
            # Generate visual counter-measure (pick first usable evidence image)
            evidence_img_url = None
            for ev in filtered_evidence:
                if ev.get("thumbnail"):
                    evidence_img_url = ev.get("thumbnail")
                    break
            if not evidence_img_url:
                for ev in filtered_evidence:
                    if ev.get("link") and isinstance(ev.get("link"), str) and ev.get("link").startswith("http"):
                        evidence_img_url = ev.get("link")
                        break
            evidence_img_url = evidence_img_url or (image_url or "")
            output_path = await self._generate_counter_measure(
                original_image_path=image_path,
                evidence_image_url=evidence_img_url,
                claim_context=claim_context,
                claim_date=claim_date,
                original_image_url=image_url,
            )
            print("[verify] counter_measure_generated", {"output_path": output_path})
            
            # For false verdict, ensure summary exists
            if not llm or llm.get("verdict", "").lower() != "false":
                # Force LLM to produce a false-context explanation
                llm = self._summarize_with_gemini_structured(
                    claim_context=claim_context,
                    claim_date=claim_date,
                    evidence=filtered_evidence,
                    forced_verdict="false",
                ) or {}
            summary = llm.get("summary") or self._fallback_summary("false", claim_context, claim_date, None, None, None)
            sources = llm.get("top_sources") or self._top_sources(filtered_evidence, 3)
            resp = {
                "verdict": "false",
                "summary": summary,
                "message": summary,
                "sources": sources,
                "output_path": output_path,
                "claim_context": claim_context,
                "claim_date": claim_date,
                "validator": validator,
            }
            if config.DEBUG:
                resp["debug"] = debug_details
            return resp
            
        except Exception as e:
            return {
                "verdict": "error",
                "summary": f"Error during verification: {str(e)}",
            }

    def _summarize_with_gemini(self, claim_context: str, claim_date: str, analysis: Dict[str, Any], forced_verdict: Optional[str] = None) -> Optional[Dict[str, Any]]:
        try:
            if not config.GEMINI_API_KEY:
                return None
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent?key={config.GEMINI_API_KEY}"
            headers = {"Content-Type": "application/json"}
            verdict = forced_verdict or analysis.get("verdict", "uncertain")
            sys_prompt = '''
You are a fact-checking assistant. Generate a single, concise sentence (no code blocks, no JSON) 
that explains the verdict. Mirror the provided verdict exactly (do not change it). 
If false, mention the most likely real context/time from evidence; if true, confirm briefly; 
if uncertain, state uncertainty.
                '''

            content = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": sys_prompt},
                            {"text": f"Claim context: {claim_context}"},
                            {"text": f"Claim date: {claim_date}"},
                            {"text": f"Verdict: {verdict}"},
                            {"text": f"Evidence (condensed): {self._top_sources(analysis.get('evidence', []), 3)}"},
                        ],
                    }
                ]
            }
            resp = requests.post(url, json=content, headers=headers, timeout=20)
            if resp.status_code != 200:
                return None
            data = resp.json()
            try:
                parts = data["candidates"][0]["content"]["parts"]
                text = "\n".join([p.get("text", "") for p in parts])
            except Exception:
                text = None
            return {"model": config.GEMINI_MODEL, "verdict": verdict, "text": text}
        except Exception:
            return None

    def _collect_evidence(self, search_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        evidence: List[Dict[str, Any]] = []
        for res in search_results.get("image_results", []):
            evidence.append({
                "title": res.get("title"),
                "link": res.get("link"),
                "source": res.get("source"),
                "date": res.get("date"),
                "thumbnail": res.get("thumbnail"),
                "snippet": res.get("snippet"),
            })
        for img in search_results.get("inline_images", []):
            evidence.append({
                "title": img.get("title"),
                "link": img.get("link"),
                "source": img.get("source"),
                "thumbnail": img.get("thumbnail"),
                "snippet": img.get("snippet"),
            })
        return evidence

    def _normalize_tokens(self, text: Optional[str]) -> List[str]:
        if not text:
            return []
        import re
        t = (text or "").lower()
        stop = set(["the","a","an","and","or","for","to","of","in","on","at","with","by","from","this","that","is","are","was","were","as","it","its","their","his","her","him","she","he","they","them","we","you"])
        toks = re.findall(r"[a-z0-9]{3,}", t)
        return [x for x in toks if x not in stop]

    def _evidence_score(self, claim_text: str, ev: Dict[str, Any]) -> float:
        claim_tokens = set(self._normalize_tokens(claim_text))
        ev_text = " ".join([s for s in [ev.get("title"), ev.get("snippet"), ev.get("source")] if s])
        ev_tokens = set(self._normalize_tokens(ev_text))
        if not claim_tokens or not ev_tokens:
            return 0.0
        overlap = len(claim_tokens & ev_tokens)
        return overlap / float(len(claim_tokens))

    def _rank_and_filter_evidence(self, evidence: List[Dict[str, Any]], claim_text: str, top_k: int = 12) -> List[Dict[str, Any]]:
        scored: List[Tuple[float, int, Dict[str, Any]]] = []
        for i, ev in enumerate(evidence):
            s = self._evidence_score(claim_text, ev)
            scored.append((s, i, ev))
        scored.sort(key=lambda x: x[0], reverse=True)
        seen_urls = set()
        seen_titles = set()
        filtered: List[Dict[str, Any]] = []
        for s, i, ev in scored:
            url = (ev.get("link") or "").strip()
            title = (ev.get("title") or "").strip().lower()
            title_key = title[:80] if title else ""
            if url and url in seen_urls:
                continue
            if title_key and title_key in seen_titles:
                continue
            filtered.append(ev)
            if url:
                seen_urls.add(url)
            if title_key:
                seen_titles.add(title_key)
            if len(filtered) >= top_k:
                break
        print("[verify] evidence_rank_filter", {"input": len(evidence), "kept": len(filtered)})
        return filtered

    def _extract_json(self, text: str) -> Dict[str, Any]:
        # Strip common fences and attempt to locate JSON object
        t = text.strip()
        if t.startswith("```"):
            t = t.split("```", 1)[1]
            t = t.lstrip("json").lstrip("\n").strip()
            if "```" in t:
                t = t.split("```", 1)[0].strip()
        # Find first '{' and last '}'
        start = t.find('{')
        end = t.rfind('}')
        if start != -1 and end != -1 and end > start:
            t = t[start:end+1]
        import json
        return json.loads(t)

    def _summarize_with_gemini_structured(self, claim_context: str, claim_date: str,
                                          evidence: List[Dict[str, Any]],
                                          forced_verdict: Optional[str] = None) -> Optional[Dict[str, Any]]:
        try:
            if not config.GEMINI_API_KEY:
                return None
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent?key={config.GEMINI_API_KEY}"
            headers = {"Content-Type": "application/json"}
            prompt = '''
You are a fact-checking assistant. Use the provided evidence items (title, link, date, source, snippet) to evaluate the FULL claim text.
The claim can include: event/context, place, timeframe, actors/entities, quantities, and relations/attribution. You may use only the provided evidence items.
Respond STRICTLY as compact JSON with keys:
  - verdict: one of 'true' | 'false' | 'uncertain'
  - relation_verdict: one of 'true' | 'false' | 'uncertain' (whether the stated relation holds)
  - summary: <= 2 sentences, plain text
  - top_sources: array of up to 3 objects {title, link}
  - claim_parse: {
      entities: array of strings,
      roles: array of strings,
      relation: { predicate: string, subject: string, object: string },
      timeframe: { year: number|null, month: number|null },
      location: string|null,
      citations: {
        entities: array of arrays of evidence indices (per entity),
        roles: array of arrays of evidence indices (per role),
        relation: array of evidence indices supporting subject+predicate+object together,
        timeframe: array of evidence indices supporting the timeframe,
        location: array of evidence indices supporting the location
      }
    }
Rules:
  - verdict 'true' ONLY if evidence supports ALL key parts: event/context, place, timeframe, AND any stated relation.
  - relation_verdict 'false' if the evidence supports a different relation and none supports the claimed relation.
  - verdict 'false' if relation_verdict is 'false' or if place/time contradicts the claim without supporting evidence.
  - 'uncertain' if ANY extracted part in claim_parse has no supporting citations.
  - relation consistency: at least one cited evidence item MUST co-mention subject and object tokens with the predicate.
Do not include code fences or extra text; return only the JSON object.
'''
 
 
            user = {
                "claim_text": claim_context,
                "claim_date": claim_date,
                "forced_verdict": forced_verdict,
                "evidence": evidence,
            }
            contents = [{
                "role": "user",
                "parts": [{"text": prompt}, {"text": str(user)}]
            }]
            # Lower temperature/top_p for determinism
            generation_config = {"temperature": 0.2, "topP": 0.8}
            payload = {"contents": contents, "generationConfig": generation_config}
            print("[gemini] request_meta", {"model": config.GEMINI_MODEL, "temp": generation_config["temperature"], "topP": generation_config["topP"], "parts_count": len(contents[0]["parts"])})
            resp = requests.post(url, json=payload, headers=headers, timeout=20)
            if resp.status_code != 200:
                print("[gemini] http_error", resp.status_code, (resp.text or "")[:180])
                return None
            data = resp.json()
            try:
                parts = data["candidates"][0]["content"]["parts"]
                text = "\n".join([p.get("text", "") for p in parts]).strip()
                print("[gemini] structured_text_preview", text[:200])
                parsed = self._extract_json(text)
                print("[gemini] parsed_json_keys", list(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__)
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                print("[gemini] parse_failed")
                return None
        except Exception:
            return None

    def _top_sources(self, evidence: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        items = []
        for e in evidence:
            title = e.get("title")
            link = e.get("link")
            if title or link:
                items.append({"title": title, "link": link})
            if len(items) >= k:
                break
        return items

    def _validate_llm_parse(self, claim_text: str, evidence: List[Dict[str, Any]], llm: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        checks: Dict[str, Any] = {}
        reasons: List[str] = []
        passed = True
        parse = (llm or {}).get("claim_parse") or {}
        citations = parse.get("citations") or {}
        # Helper to get combined text for an evidence index
        def ev_text(i: int) -> str:
            if i < 0 or i >= len(evidence):
                return ""
            ev = evidence[i]
            return " ".join([t for t in [ev.get("title"), ev.get("snippet")] if t])
        # 1) Ensure each entities[] and roles[] item has at least one citation
        for key in ["entities", "roles"]:
            items = parse.get(key) or []
            cits = citations.get(key) or []
            ok = bool(items) and len(cits) == len(items) and all(len(lst) > 0 for lst in cits if isinstance(lst, list))
            checks[f"{key}_citations"] = ok
            if not ok:
                passed = False
                reasons.append(f"Missing citations for {key}")
        # 2) timeframe and location citations exist if present
        for key in ["timeframe", "location"]:
            has_item = bool(parse.get(key))
            if has_item:
                ok = bool(citations.get(key)) and len(citations.get(key)) > 0
                checks[f"{key}_citations"] = ok
                if not ok:
                    passed = False
                    reasons.append(f"Missing citations for {key}")
        # 2b) If location cited, require token presence in at least one cited item
        def _tok(text: str) -> set:
            import re
            return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))
        if parse.get("location") and citations.get("location"):
            loc_toks = _tok(str(parse.get("location") or ""))
            loc_token_ok = False
            for i in citations.get("location"):
                try:
                    it = _tok(ev_text(int(i)))
                except Exception:
                    it = set()
                if loc_toks and (loc_toks & it):
                    loc_token_ok = True
                    break
            checks["location_token_match"] = loc_token_ok
            if not loc_token_ok:
                passed = False
                reasons.append("Location tokens not found in cited items")
        # 3) relation citations and co-mention (subject/object in same item)
        relation = parse.get("relation") or {}
        subj = (relation.get("subject") or "").strip()
        obj = (relation.get("object") or "").strip()
        # Token-based co-mention: require at least one informative token from subject and object in same item
        def tokens(text: str) -> List[str]:
            import re
            return re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        subj_toks = set(tokens(subj))
        obj_toks = set(tokens(obj))
        rel_indices: List[int] = citations.get("relation") or []
        rel_ok = False
        for idx in rel_indices:
            txt = ev_text(int(idx))
            tl_toks = set(tokens(txt))
            if subj_toks and obj_toks and (subj_toks & tl_toks) and (obj_toks & tl_toks):
                rel_ok = True
                break
        checks["relation_comention"] = rel_ok
        # Allow pooled-evidence relation support via shared anchors if co-mention failed
        pooled_ok = False
        pooled_detail: Dict[str, Any] = {}
        if not rel_ok:
            try:
                entity_list: List[str] = (parse.get("entities") or [])
                entity_cits: List[List[int]] = (citations.get("entities") or [])
                def _tokens(text: str) -> set:
                    import re
                    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))
                # Map subject/object to entity indices by token overlap
                def best_entity_indices(name_toks: set) -> List[int]:
                    scored: List[Tuple[int,int]] = []
                    for idx, ent in enumerate(entity_list):
                        et = _tokens(ent)
                        scored.append((len(name_toks & et), idx))
                    scored.sort(reverse=True)
                    return [i for s,i in scored if s > 0]
                subj_toks_set = _tokens(subj)
                obj_toks_set = _tokens(obj)
                subj_idxs = best_entity_indices(subj_toks_set) if subj_toks_set else []
                obj_idxs = best_entity_indices(obj_toks_set) if obj_toks_set else []
                subj_pool: List[int] = []
                obj_pool: List[int] = []
                for si in subj_idxs:
                    if si < len(entity_cits) and isinstance(entity_cits[si], list):
                        for v in entity_cits[si]:
                            try:
                                subj_pool.append(int(v))
                            except Exception:
                                pass
                for oi in obj_idxs:
                    if oi < len(entity_cits) and isinstance(entity_cits[oi], list):
                        for v in entity_cits[oi]:
                            try:
                                obj_pool.append(int(v))
                            except Exception:
                                pass
                subj_pool = list({int(x) for x in subj_pool})
                obj_pool = list({int(x) for x in obj_pool})
                # Anchors from claim parse
                anchor_year = None
                tf = parse.get("timeframe") or {}
                try:
                    anchor_year = int(tf.get("year")) if tf.get("year") is not None else None
                except Exception:
                    anchor_year = None
                anchor_month_name = None
                try:
                    mn = int(tf.get("month")) if tf.get("month") is not None else None
                    months = ["january","february","march","april","may","june","july","august","september","october","november","december"]
                    anchor_month_name = months[mn-1] if mn and 1 <= mn <= 12 else None
                except Exception:
                    anchor_month_name = None
                loc_tokens = _tok(str(parse.get("location") or ""))
                claim_event_tokens = _tok(claim_text)
                import re
                def item_text(idx: int) -> str:
                    return ev_text(idx)
                def has_year(idx: int) -> bool:
                    return bool(anchor_year is not None and re.search(rf"\b{anchor_year}\b", item_text(idx) or ""))
                def has_month(idx: int) -> bool:
                    return bool(anchor_month_name and (anchor_month_name in (item_text(idx) or "").lower()))
                def has_loc(idx: int) -> bool:
                    return bool(loc_tokens and (loc_tokens & _tok(item_text(idx))))
                def event_overlap(idx1: int, idx2: int) -> bool:
                    t1 = _tok(item_text(idx1))
                    t2 = _tok(item_text(idx2))
                    return bool((claim_event_tokens & t1) and (claim_event_tokens & t2))
                def anchors_align(i: int, j: int) -> Tuple[bool, List[str]]:
                    reasons: List[str] = []
                    if has_year(i) and has_year(j):
                        reasons.append("year")
                    if has_month(i) and has_month(j):
                        reasons.append("month")
                    if has_loc(i) and has_loc(j):
                        reasons.append("location")
                    if event_overlap(i, j):
                        reasons.append("event")
                    return (len(reasons) > 0, reasons)
                for si in subj_pool:
                    for oj in obj_pool:
                        ok, rs = anchors_align(int(si), int(oj))
                        if ok:
                            pooled_ok = True
                            pooled_detail = {"subj_idx": int(si), "obj_idx": int(oj), "anchors": rs}
                            break
                    if pooled_ok:
                        break
            except Exception:
                pooled_ok = False
        checks["relation_pooled_anchor"] = pooled_ok
        if pooled_ok:
            checks["relation_pooled_detail"] = pooled_detail
        if not rel_ok and not pooled_ok:
            passed = False
            reasons.append("Relation not supported by co-mention or pooled anchors")
        # 4) Simple entity overlap score between claim tokens and cited items
        import re
        claim_tokens = set([t.lower() for t in re.findall(r"[A-Za-z]{3,}", claim_text or "")])
        cited_indices = set()
        for arr in (citations.get("entities") or []):
            for i in arr:
                try:
                    cited_indices.add(int(i))
                except Exception:
                    pass
        overlap_hits = 0
        for i in cited_indices:
            tl = ev_text(i).lower()
            if any(tok in tl for tok in claim_tokens):
                overlap_hits += 1
        entity_overlap_score = overlap_hits / (len(cited_indices) or 1)
        checks["entity_overlap_score"] = entity_overlap_score
        # 5) Date check: allow year and optional month names from claim timeframe in cited items
        year = None
        month_num = None
        tf = parse.get("timeframe") or {}
        try:
            year = int(tf.get("year")) if tf.get("year") is not None else None
        except Exception:
            year = None
        try:
            month_num = int(tf.get("month")) if tf.get("month") is not None else None
        except Exception:
            month_num = None
        date_ok = True
        if year is not None:
            date_ok = False
            for i in (citations.get("timeframe") or []):
                try:
                    ev = evidence[int(i)]
                except Exception:
                    continue
                text = " ".join([t for t in [ev.get("title"), ev.get("snippet"), ev.get("date"), ev.get("source"), ev.get("link")] if t])
                if re.search(rf"\b{year}\b", text or ""):
                    date_ok = True
                    break
                # Month name matching if provided
                if month_num is not None:
                    month_names = [
                        "january","february","march","april","may","june",
                        "july","august","september","october","november","december"
                    ]
                    mname = month_names[month_num-1] if 1 <= month_num <= 12 else None
                    if mname and (mname in (text or "").lower()):
                        date_ok = True
                        break
        checks["timeframe_match"] = date_ok
        if not date_ok:
            passed = False
            reasons.append("Timeframe year not supported in cited items")
        # Domains used (for logging only)
        from urllib.parse import urlparse
        domains = []
        for ev in evidence:
            try:
                net = urlparse(ev.get("link") or "").netloc
            except Exception:
                net = ""
            if net:
                domains.append(net)
        debug = {
            "claim_parse": parse,
            "citations": citations,
            "domains_used": domains,
        }
        return {"passed": passed, "reasons": reasons, "checks": checks}, debug

    def _fallback_summary(self, verdict: str, claim_context: str, claim_date: str,
                           best_title: Optional[str], best_link: Optional[str], best_year: Optional[int]) -> str:
        if verdict == "false":
            where = best_title or "another place/time"
            when = str(best_year) if best_year else "an earlier date"
            src = best_link or "a corroborating source"
            return f"Claim is false. The image corresponds to {where} from {when}, not {claim_context}, {claim_date}. Source: {src}."
        if verdict == "true":
            return f"Claim is true. The available evidence supports {claim_context}, {claim_date}."
        return f"Claim is uncertain. Evidence is inconclusive for {claim_context}, {claim_date}."

    def _clean_summary_text(self, text: Optional[str]) -> str:
        if not text:
            return ""
        t = text.strip()
        # Remove common code-fence wrappers
        if t.startswith("```"):
            # drop first fence
            t = t.split("```", 1)[1]
            # drop language tag if present
            t = t.lstrip("\n").split("\n", 1)[-1] if "\n" in t else t
            # drop trailing fence
            if "```" in t:
                t = t.rsplit("```", 1)[0]
        return t.strip()
    
    async def _reverse_image_search(self, image_path: Optional[str] = None, image_url: Optional[str] = None) -> Dict[str, Any]:
        """
        Perform reverse image search using SerpApi
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Search results from SerpApi
        """
        try:
            # Build params per SerpApi docs
            params: Dict[str, Any] = {
                "engine": "google_reverse_image",
                "api_key": self.api_key,
            }
            if image_url:
                params["image_url"] = image_url
            elif image_path:
                with open(image_path, "rb") as img_file:
                    img_data = img_file.read()
                img_base64 = base64.b64encode(img_data).decode("utf-8")
                params["image_content"] = img_base64

            # Debug prints
            print("[serpapi] params", {
                "engine": params.get("engine"),
                "has_image_url": bool(params.get("image_url")),
                "has_image_content": bool(params.get("image_content")),
                "image_content_len": len(params.get("image_content", "")) if params.get("image_content") else 0,
            })

            # Prefer official client for image_url; for image_content use HTTP POST (form) to avoid URL-size issues
            try:
                if params.get("image_content"):
                    # Use POST with form data
                    resp = requests.post(self.base_url_form, data=params, timeout=40)
                    print("[serpapi] http_post status", resp.status_code)
                    resp.raise_for_status()
                    js = resp.json()
                    return js
                else:
                    if GoogleSearch is None:
                        raise RuntimeError("google-search-results package not available. Install with: pip install google-search-results")
                    search = GoogleSearch(params)  # type: ignore
                    results = search.get_dict()
                    return results
            except Exception as e:
                # Fallback: try HTTP GET/POST and print diagnostics
                print("[serpapi] client_error", str(e))
                try:
                    if params.get("image_content"):
                        resp = requests.post(self.base_url_form, data=params, timeout=40)
                    else:
                        resp = requests.get(self.base_url_json, params=params, timeout=40)
                    print("[serpapi] http_fallback status", resp.status_code)
                    head = resp.text[:200] if hasattr(resp, 'text') else ''
                    print("[serpapi] http_fallback head", head)
                    resp.raise_for_status()
                    return resp.json()
                except Exception as e2:
                    print("[serpapi] http_fallback_error", str(e2))
                    return {}
            
        except Exception as e:
            print(f"Error in reverse image search: {e}")
            return {}
    
    def _analyze_context(self, search_results: Dict[str, Any], claim_context: str, claim_date: str) -> Dict[str, Any]:
        """
        Analyze search results to evaluate claim truthfulness.
        
        Args:
            search_results: Results from reverse image search
            claim_context: The claimed context
            claim_date: The claimed date
            
        Returns:
            Analysis dict with verdict ("true"|"false"|"uncertain"), evidence list, and best evidence link/thumbnail
        """
        try:
            evidence: List[Dict[str, Any]] = []
            claim_year = self._extract_year_from_claim(claim_date)
            lc_claim_context = (claim_context or "").lower()

            # Consider structured image_results first
            for res in search_results.get("image_results", []):
                ev = {
                    "title": res.get("title"),
                    "link": res.get("link"),
                    "source": res.get("source"),
                    "date": res.get("date"),
                    "thumbnail": res.get("thumbnail"),
                    "snippet": res.get("snippet"),
                }
                ev["year"] = self._extract_year_from_text(ev.get("date") or ev.get("snippet") or ev.get("title") or "")
                ev["context_mismatch"] = self._context_mismatch(lc_claim_context, (ev.get("title") or "") + " " + (ev.get("snippet") or ""))
                evidence.append(ev)

            # Also look at inline_images as fallback
            for img in search_results.get("inline_images", []):
                ev = {
                    "title": img.get("title"),
                    "source": img.get("source"),
                    "thumbnail": img.get("thumbnail"),
                }
                text = (ev.get("title") or "") + " " + (img.get("snippet") or "")
                ev["year"] = self._extract_year_from_text(text)
                ev["context_mismatch"] = self._context_mismatch(lc_claim_context, text)
                evidence.append(ev)

            # Determine verdict with priority: TRUE support > FALSE contradictions > UNCERTAIN
            verdict = "uncertain"
            best = None
            if evidence:
                # Build dynamic location terms from evidence and claim tokens to avoid hardcoding
                lc = lc_claim_context
                claim_loc_terms = list({
                    *([lc] if lc else []),
                    *self._mine_tokens_from_evidence(evidence)
                })

                # 1) Try to CONFIRM TRUE first
                true_hits = []
                for e in evidence:
                    text = (e.get("title") or "") + " " + (e.get("snippet") or "")
                    text_lc = text.lower()
                    year = e.get("year")
                    mentions_911 = any(k in text_lc for k in self._date_aliases()) if text_lc else False
                    loc_match = any(term in text_lc for term in claim_loc_terms)
                    if loc_match and ((claim_year and year == claim_year) or mentions_911):
                        true_hits.append(e)
                if true_hits:
                    verdict = "true"
                    best = true_hits[0]

                # 2) If not confirmed true, look for contradictions to mark FALSE
                if verdict != "true":
                    with_year = [e for e in evidence if e.get("year")]
                    if claim_year and with_year:
                        older = sorted([e for e in with_year if e["year"] and e["year"] < claim_year], key=lambda x: x["year"])  # type: ignore
                        if older:
                            verdict = "false"
                            best = older[0]
                    if verdict == "uncertain":
                        mismatches = [e for e in evidence if e.get("context_mismatch")]
                        if mismatches:
                            verdict = "false"
                            best = mismatches[0]

            return {
                "verdict": verdict,
                "evidence": evidence,
                "best_evidence_link": (best or {}).get("link"),
                "best_evidence_thumbnail": (best or {}).get("thumbnail"),
            }
        except Exception as e:
            print(f"Error analyzing context: {e}")
            return {"verdict": "uncertain", "evidence": []}
    
    def _is_different_context(self, image_result: Dict[str, Any], claim_context: str, claim_date: str) -> bool:
        """
        Check if an image result represents a different context
        
        Args:
            image_result: Individual image result from search
            claim_context: The claimed context
            claim_date: The claimed date
            
        Returns:
            True if different context detected
        """
        # This is a simplified heuristic - in production, you'd want more sophisticated analysis
        # Check title, snippet, and other metadata for context clues
        
        title = image_result.get("title", "").lower()
        snippet = image_result.get("snippet", "").lower()
        
        # Look for date indicators that might suggest earlier context
        date_indicators = ["2019", "2020", "2021", "2022", "2023", "2024"]
        for date in date_indicators:
            if date in title or date in snippet:
                if date < claim_date[-4:]:  # Compare years
                    return True
        
        # Look for location indicators that might suggest different context
        if claim_context.lower() in ["mumbai", "bombay"]:
            if any(loc in title or loc in snippet for loc in ["delhi", "bangalore", "chennai", "kolkata"]):
                return True
        
        return False

    def _mine_tokens_from_evidence(self, evidence: List[Dict[str, Any]]) -> List[str]:
        # Extract frequent proper nouns as soft location/context tokens
        import re
        bag: List[str] = []
        for e in evidence:
            text = " ".join(filter(None, [e.get("title"), e.get("snippet")]))
            for m in re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?", text):
                bag.append(m.lower())
        # Deduplicate and keep short list
        uniq = []
        for t in bag:
            if t not in uniq:
                uniq.append(t)
        return uniq[:20]

    def _date_aliases(self) -> List[str]:
        # Configurable date markers (can be extended via env in future if needed)
        return [
            "9/11", "september 11", "sep 11", "2001 attacks", "2001"
        ]

    def _extract_year_from_claim(self, claim_date: str) -> Optional[int]:
        return self._extract_year_from_text(claim_date)

    def _extract_year_from_text(self, text: str) -> Optional[int]:
        if not text:
            return None
        import re
        years = re.findall(r"(19\d{2}|20\d{2})", text)
        if not years:
            return None
        try:
            return int(years[0])
        except Exception:
            return None

    def _context_mismatch(self, claim_context_lc: str, text: str) -> bool:
        t = (text or "").lower()
        if not claim_context_lc:
            return False
        # Simple heuristic: if text contains a strong, different location keyword
        known = {
            "mumbai": ["delhi", "bangalore", "chennai", "kolkata", "new york", "london"],
            "new york": ["mumbai", "delhi", "london", "paris", "dubai"],
        }
        for k, others in known.items():
            if claim_context_lc == k:
                if any(o in t for o in others):
                    return True
        return False
    
    async def _generate_counter_measure(self, original_image_path: Optional[str], evidence_image_url: str, 
                                      claim_context: str, claim_date: str, original_image_url: Optional[str] = None) -> str:
        """
        Generate a visual counter-measure image
        
        Args:
            original_image_path: Path to the original misleading image
            evidence_image_url: URL of the evidence image
            claim_context: The claimed context
            claim_date: The claimed date
            
        Returns:
            Path to the generated counter-measure image
        """
        try:
            # Load original image: from path if available, else download from original_image_url
            if original_image_path:
                original_img = Image.open(original_image_path)
            elif original_image_url:
                original_img = await self._download_image(original_image_url)
            else:
                # Fallback to evidence image as placeholder
                original_img = await self._download_image(evidence_image_url)
            
            # Download evidence image
            evidence_img = await self._download_image(evidence_image_url)
            
            # Create counter-measure
            counter_measure = self._create_counter_measure_image(
                original_img, evidence_img, claim_context, claim_date
            )
            
            # Save to temporary file
            output_path = tempfile.mktemp(suffix=".png")
            counter_measure.save(output_path, "PNG")
            
            return output_path
            
        except Exception as e:
            print(f"Error generating counter-measure: {e}")
            raise
    
    async def _download_image(self, image_url: str) -> Image.Image:
        """
        Download an image from URL
        
        Args:
            image_url: URL of the image to download
            
        Returns:
            PIL Image object
        """
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127.0 Safari/537.36",
                "Referer": "https://www.google.com/",
            }
            response = requests.get(image_url, timeout=15, headers=headers, stream=True)
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if "image" not in content_type:
                # Not an image (likely a webpage); return placeholder
                return Image.new('RGB', (300, 200), color='gray')
            data = response.content
            img = Image.open(io.BytesIO(data))
            return img
        except Exception:
            # Return a placeholder image if download fails
            return Image.new('RGB', (300, 200), color='gray')
    
    def _create_counter_measure_image(self, original_img: Image.Image, evidence_img: Image.Image,
                                    claim_context: str, claim_date: str) -> Image.Image:
        """
        Create the counter-measure image with side-by-side comparison
        
        Args:
            original_img: The original misleading image
            evidence_img: The evidence image
            claim_context: The claimed context
            claim_date: The claimed date
            
        Returns:
            Generated counter-measure image
        """
        # Resize images to consistent dimensions
        target_width, target_height = 400, 300
        
        original_img = original_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
        evidence_img = evidence_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
        
        # Create canvas for side-by-side layout
        canvas_width = target_width * 2 + 50  # Extra space for padding
        canvas_height = target_height + 200   # Extra space for labels and watermark
        
        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
        draw = ImageDraw.Draw(canvas)
        
        # Try to load a font, fall back to default if not available
        try:
            font_large = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 24)
            font_medium = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 18)
            font_small = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 14)
        except:
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        # Add title
        title = "FALSE CONTEXT DETECTED"
        title_bbox = draw.textbbox((0, 0), title, font=font_large)
        title_width = title_bbox[2] - title_bbox[0]
        title_x = (canvas_width - title_width) // 2
        draw.text((title_x, 20), title, fill='red', font=font_large)
        
        # Add original image (left side)
        original_x = 25
        original_y = 80
        canvas.paste(original_img, (original_x, original_y))
        
        # Add evidence image (right side)
        evidence_x = original_x + target_width + 25
        evidence_y = original_y
        canvas.paste(evidence_img, (evidence_x, evidence_y))
        
        # Add labels
        claim_label = f"CLAIM: {claim_context}, {claim_date}"
        reality_label = "REALITY: Different context/earlier date"
        
        draw.text((original_x, original_y - 30), claim_label, fill='red', font=font_medium)
        draw.text((evidence_x, evidence_y - 30), reality_label, fill='green', font=font_medium)
        
        # Add watermark
        watermark = "FALSE CONTEXT"
        watermark_img = Image.new('RGBA', canvas.size, (0, 0, 0, 0))
        watermark_draw = ImageDraw.Draw(watermark_img)
        
        # Create semi-transparent watermark
        watermark_bbox = watermark_draw.textbbox((0, 0), watermark, font=font_large)
        watermark_width = watermark_bbox[2] - watermark_bbox[0]
        watermark_height = watermark_bbox[3] - watermark_bbox[1]
        
        watermark_x = (canvas_width - watermark_width) // 2
        watermark_y = (canvas_height - watermark_height) // 2
        
        watermark_draw.text((watermark_x, watermark_y), watermark, fill=(255, 0, 0, 128), font=font_large)
        
        # Composite watermark onto canvas
        canvas = Image.alpha_composite(canvas.convert('RGBA'), watermark_img).convert('RGB')
        
        return canvas
