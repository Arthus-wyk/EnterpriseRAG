import json
from urllib import error, request

from ..config import CONFIG, normalize_model_provider
from ..http_client import urlopen_with_provider_limits
from ..models import Chunk

SYSTEM_PROMPT = """You are an enterprise RAG answer generator.
Answer the question using only the retrieved context.
If the context does not contain enough evidence, say that the answer is not available in the retrieved context.
Be concise, factual, and include exact names, numbers, and limits when present.
"""
QUERY_REWRITE_SYSTEM_PROMPT = """Generate two distinct English search queries for the same question.
Use different wording: standard terminology, directly implied synonyms, or concrete scenario terms.
Preserve identifiers and constraints. Do not invent facts or answer the question.
Do not repeat the original question. Return only a JSON object with a queries array.
""".strip()

QUERY_REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "queries": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
    },
    "required": ["queries"],
    "additionalProperties": False,
}


class Generator:
    def __init__(
            self,
            model: str | None = None,
            base_url: str | None = None,
            api_key: str | None = None,
            provider: str | None = None,
    ) -> None:
        self.provider = normalize_model_provider(provider or CONFIG.llm_provider)
        self.model = self._normalize_model_for_provider(model or CONFIG.llm_model)
        self.base_url = (base_url or self._default_base_url()).rstrip("/")
        self.api_key = self._default_api_key() if api_key is None else api_key

    def generate(self, question: str, contexts: list[tuple[Chunk, float]]) -> str:
        if not contexts:
            return "No relevant context was retrieved."

        prompt = build_prompt(question, contexts)
        return self._generate_with_ollama(prompt)

    def _generate_with_ollama(
            self, prompt: str,
            system_prompt: str = SYSTEM_PROMPT,
            response_format: dict | str | None = None,
    ) -> str:
        if self.provider == "openai":
            return self._generate_openai(prompt, system_prompt, response_format)

        request_body = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": 0,
            },
        }

        if response_format is not None:
            request_body["format"] = response_format

        body = json.dumps(request_body).encode("utf-8")

        req = request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers=self._headers(),
            method="POST",
        )

        try:
            with urlopen_with_provider_limits(
                    req,
                    provider=self.provider,
                    timeout=CONFIG.llm_timeout_seconds,
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="ignore")
            hint = self._model_not_found_hint() if exc.code == 404 else ""
            raise RuntimeError(
                f"Ollama generation request failed with HTTP {exc.code}. "
                f"Provider: {self.provider}. Model: {self.model}. Details: {details}{hint}"
            ) from exc
        except (error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"Could not connect to {self.provider} for answer generation. Check "
                f"the configured URL ({self.base_url}) and model ({self.model})."
            ) from exc

        answer = payload.get("response")
        if not isinstance(answer, str):
            raise RuntimeError(f"Unexpected Ollama generation response: {payload}")

        return answer.strip()

    def _generate_openai(self, prompt: str, system_prompt: str, response_format: dict | str | None) -> str:
        body = {"model": self.model, "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ], "temperature": 0}
        if response_format is not None:
            body["response_format"] = {"type": "json_object"}
        req = request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"), headers=self._headers())
        try:
            with urlopen_with_provider_limits(req, provider=self.provider, timeout=CONFIG.llm_timeout_seconds) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
            if not isinstance(answer, str):
                raise ValueError("Expected text content")
            return answer.strip()
        except (error.URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"OpenAI-compatible generation failed for {self.model} at {self.base_url}.") from exc

    def rewrite_queries(self, question: str) -> list[str]:
        prompt = (
            f"Required output schema: {json.dumps(QUERY_REWRITE_SCHEMA)}\n"
            f"Input: {json.dumps({'question': question}, ensure_ascii=False)}"
        )
        response = self._generate_with_ollama(
            prompt,
            system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
            response_format=QUERY_REWRITE_SCHEMA,
        )
        try:
            payload = json.loads(response)
            queries = payload.get("queries") if isinstance(payload, dict) else None
            if not isinstance(queries, list):
                raise ValueError("Expected a queries list")
            seen = {" ".join(question.casefold().split())}
            variants = []
            for query in queries:
                if not isinstance(query, str):
                    raise ValueError("Each query must be text")
                key = " ".join(query.casefold().split())
                if key and key not in seen:
                    seen.add(key)
                    variants.append(query.strip())
                    if len(variants) == 2:
                        break
            return variants
        except ValueError as exc:
            raise RuntimeError(f"Query rewriting failed: {exc}") from exc

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        return headers

    def _default_base_url(self) -> str:
        if CONFIG.llm_base_url:
            return CONFIG.llm_base_url
        if self.provider == "ollama_cloud":
            return "https://ollama.com"
        return "http://localhost:11434"

    def _default_api_key(self) -> str:
        return CONFIG.llm_api_key

    def _normalize_model_for_provider(self, model: str) -> str:
        if self.provider != "ollama_cloud":
            return model

        cloud_aliases = {
            "gpt-oss:20b": "gpt-oss:20b-cloud",
            "gpt-oss:120b": "gpt-oss:120b-cloud",
        }
        return cloud_aliases.get(model, model)

    def _model_not_found_hint(self) -> str:
        if self.provider != "ollama_cloud":
            return ""

        return (
            " Hint: Ollama Cloud uses cloud model tags such as "
            "`gpt-oss:20b-cloud` or `gpt-oss:120b-cloud`; local tags like "
            "`gpt-oss:120b` may return 404."
        )


def build_prompt(question: str, contexts: list[tuple[Chunk, float]]) -> str:
    context_text = "\n\n".join(
        (
            f"[Context {index}]\n"
            f"Source type: {chunk.metadata.get('source_type', '')}\n"
            f"Folder: {chunk.metadata.get('folder_path', '')}\n"
            f"Path: {chunk.metadata.get('source_relative_path', chunk.source)}\n"
            f"Score: {score:.3f}\n"
            f"Title: {chunk.title}\n"
            f"Text:\n{chunk.text}"
        )
        for index, (chunk, score) in enumerate(contexts, start=1)
    )

    return (
        f"Question:\n{question}\n\n"
        f"Retrieved context:\n{context_text}\n\n"
        "Answer:"
    )
