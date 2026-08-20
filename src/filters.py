from __future__ import annotations

from functools import lru_cache
import os
from typing import Any, Literal

import mlx_lm
import outlines
from outlines.inputs import Chat


@lru_cache(maxsize=2)
def _load_outlines_model(model_name: str, hf_token: str | None) -> Any:
	if hf_token:
		os.environ["HF_TOKEN"] = hf_token

	return outlines.from_mlxlm(*mlx_lm.load(model_name))


def is_protected_health_information(
	text: str,
	*,
	model: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
	hf_token: str | None = None,
) -> bool:
	"""Return whether the provided text contains protected health information.

	This uses an MLX model through Outlines and constrains the generation to the
	exact tokens `true` or `false`. Provide a token explicitly or through the
	`HF_TOKEN` environment variable when the selected model requires authentication.
	"""

	if not text.strip():
		return False

	hf_auth_token = hf_token or os.getenv("HF_TOKEN")
	outlines_model = _load_outlines_model(model, hf_auth_token)

	prompt = Chat(
		[
			{
				"role": "system",
				"content": (
					"You are a strict PHI classifier for OCR text extracted from a medical "
					"image. Assume the text comes from a clinical document, scan, radiology "
					"image, or patient record image. Return true when the text contains any "
					"person name, medical record number, date of birth, patient date, address, "
					"phone number, email, insurance identifier, account number, or other "
					"patient-identifying information. In this medical-image context, a "
					"standalone personal name counts as PHI. Examples: 'John Smith' -> true. "
					"'ENGLISH, BRENDA' -> true. 'Patient John Smith, MRN 123456' -> true. "
					"'Medical record number: 12345678' -> true. 'AP CHEST' -> false. 'The sky "
					"is blue' -> false."
				),
			},
			{
				"role": "user",
				"content": f"Text: {text}",
			},
		]
	)
	answer = outlines_model(
		prompt,
		Literal["true", "false"],
		max_tokens=5,
	).strip().lower()

	return answer == "true"
