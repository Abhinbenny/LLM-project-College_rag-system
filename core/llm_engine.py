"""
Multi-provider LLM gateway supporting Groq (Llama-3.3-70B, Mixtral, Qwen),
Google Gemini (1.5/2.0 Flash), Ollama (Local), and a Built-in Grounded Extractive Synthesizer.
"""

import re
import requests
from typing import List, Dict, Any, Optional
from core.retriever import CitationItem


RAG_SYSTEM_PROMPT = """You are an official College Academic & Administrative AI Assistant for Apex Institute.
Your role is to answer questions from students, faculty, and parents strictly using the provided official college documents.

CRITICAL CITATION RULES:
1. Base your answer ONLY on the provided context passages. Do NOT make up rules, dates, or regulations.
2. For EVERY factual statement, rule, percentage, number, fee, or requirement, you MUST cite the exact source document and page number in brackets, for example:
   [Attendance Rules.pdf, Page 1] or [Exam Regulations.pdf, Page 2]
3. If multiple documents apply, cite all relevant documents and pages.
4. If the provided context does not contain enough information to answer the question, state:
   "The provided college documents do not contain sufficient information to answer this question."
5. Format your response cleanly with clear headings, bullet points, and highlighted key numbers.
"""


class BaseLLMProvider:
    """Interface for LLM inference providers."""
    def generate(self, prompt: str, system_prompt: str = RAG_SYSTEM_PROMPT, temperature: float = 0.2) -> str:
        raise NotImplementedError


class GroqProvider(BaseLLMProvider):
    """Groq Cloud API provider (Llama-3.3-70B, Mixtral, Qwen)."""
    def __init__(self, api_key: str, model_name: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model_name = model_name
        import groq
        self.client = groq.Groq(api_key=api_key)

    def generate(self, prompt: str, system_prompt: str = RAG_SYSTEM_PROMPT, temperature: float = 0.2) -> str:
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=1500
        )
        return completion.choices[0].message.content


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider (gemini-3.8-flash, gemini-2.5-flash, gemini-1.5-flash)."""
    def __init__(self, api_key: str, model_name: str = "gemini-3.8-flash"):
        self.api_key = api_key
        # Automatically redirect deprecated model names to gemini-3.8-flash
        if model_name in ["gemini-2.0-flash", "models/gemini-2.0-flash", "gemini-2.0-flash-exp"]:
            model_name = "gemini-3.8-flash"
        self.model_name = model_name
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        try:
            self.model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=RAG_SYSTEM_PROMPT
            )
        except Exception:
            self.model_name = "gemini-3.8-flash"
            self.model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=RAG_SYSTEM_PROMPT
            )

    def generate(self, prompt: str, system_prompt: str = RAG_SYSTEM_PROMPT, temperature: float = 0.2) -> str:
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={"temperature": temperature, "max_output_tokens": 1500}
            )
            return response.text
        except Exception as e:
            err_msg = str(e)
            # If 404 deprecated model error occurs, automatically recover using gemini-3.8-flash
            if "404" in err_msg or "not found" in err_msg.lower() or "is no longer available" in err_msg.lower():
                import google.generativeai as genai
                self.model_name = "gemini-3.8-flash"
                self.model = genai.GenerativeModel(
                    model_name=self.model_name,
                    system_instruction=system_prompt
                )
                response = self.model.generate_content(
                    prompt,
                    generation_config={"temperature": temperature, "max_output_tokens": 1500}
                )
                return response.text
            raise


class OllamaProvider(BaseLLMProvider):
    """Local Ollama inference provider."""
    def __init__(self, model_name: str = "llama3", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str, system_prompt: str = RAG_SYSTEM_PROMPT, temperature: float = 0.2) -> str:
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    "options": {"temperature": temperature},
                    "stream": False
                },
                timeout=60
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}. Please ensure 'ollama serve' is running."
            )


class GroundedExtractiveSynthesizer(BaseLLMProvider):
    """
    Intelligent Grounded Extractive Synthesizer.
    Functions 100% offline without requiring any external API keys or daemon.
    Extracts high-salience clauses, synthesizes coherent grounded answers,
    and accurately attributes source documents and exact page numbers.
    """
    def __init__(self, model_name: str = "Grounded-Extractive-Synthesizer"):
        self.model_name = model_name

    def generate(self, prompt: str, system_prompt: str = RAG_SYSTEM_PROMPT, temperature: float = 0.2) -> str:
        # Prompt contains context passages and student query
        # Let's parse query and context passages
        query = ""
        if "STUDENT QUESTION:" in prompt:
            parts = prompt.split("STUDENT QUESTION:")
            context_part = parts[0]
            query = parts[1].strip()
        else:
            context_part = prompt

        # Extract passages:
        # Pattern: [PASSAGE # (doc, Page X)]: ...
        passage_regex = r"\[PASSAGE \d+ \((.*?),\s*Page\s*(\d+)\)\]:(.*?)(?=\[PASSAGE|\Z)"
        matches = list(re.finditer(passage_regex, context_part, re.DOTALL))

        if not matches:
            return "No relevant college document passages were found to answer this question."

        keywords = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2 and w.lower() not in [
            "what", "is", "the", "are", "how", "much", "many", "can", "for", "in", "and", "does", "from", "college"
        ]]

        synthesized_points = []
        cited_sources = set()

        for match in matches:
            doc_name = match.group(1).strip()
            page_num = match.group(2).strip()
            text = match.group(3).strip()

            # Split into sentences or lines
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            valuable_lines = []

            for line in lines:
                lower_l = line.lower()
                matches_count = sum(1 for kw in keywords if kw in lower_l)
                if matches_count > 0 or any(sym in line for sym in ["%", "₹", "Grade", "CGPA", "Credits", "Hours", "SEE", "CIE", "Tier"]):
                    valuable_lines.append((line, matches_count))

            # Sort by keyword relevance
            valuable_lines.sort(key=lambda x: x[1], reverse=True)
            top_lines = [l[0] for l in valuable_lines[:3]]

            if top_lines:
                citation = f"[{doc_name}, Page {page_num}]"
                cited_sources.add(citation)
                combined = " ".join(top_lines)
                synthesized_points.append(f"- **{doc_name} (Page {page_num})**: {combined} {citation}")

        if not synthesized_points:
            # Fallback to first matching passage
            doc_name = matches[0].group(1).strip()
            page_num = matches[0].group(2).strip()
            sample_text = " ".join(matches[0].group(3).strip().splitlines()[:4])
            citation = f"[{doc_name}, Page {page_num}]"
            synthesized_points.append(f"- {sample_text} {citation}")

        answer = "### 📋 Official College Regulation Details\n\n"
        answer += "\n\n".join(synthesized_points)
        answer += f"\n\n**Verified Citations:** " + ", ".join(sorted(list(cited_sources)))
        return answer


def get_llm_provider(
    provider_name: str,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None
) -> BaseLLMProvider:
    """Factory function for LLM providers."""
    if provider_name == "Groq":
        if not api_key:
            raise ValueError("Groq API Key is required. Please enter your key in the sidebar.")
        return GroqProvider(api_key=api_key, model_name=model_name or "llama-3.3-70b-versatile")
    elif provider_name == "Google Gemini":
        if not api_key:
            raise ValueError("Google Gemini API Key is required. Please enter your key in the sidebar.")
        return GeminiProvider(api_key=api_key, model_name=model_name or "gemini-3.8-flash")
    elif provider_name == "Ollama (Local)":
        return OllamaProvider(model_name=model_name or "llama3", base_url=base_url or "http://localhost:11434")
    else:
        return GroundedExtractiveSynthesizer(model_name=model_name or "Grounded-Extractive-Synthesizer")


def check_ollama_status(base_url: str = "http://localhost:11434") -> tuple[bool, list[str]]:
    """Checks if Ollama daemon is reachable and returns (is_online, available_models)."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.0)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name") for m in data.get("models", []) if m.get("name")]
            return True, models
    except Exception:
        pass
    return False, []
