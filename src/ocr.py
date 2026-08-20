from typing import Any

import numpy as np
from PIL import Image
from paddleocr import PaddleOCR


def extract_text_boxes(image: Image.Image) -> list[dict[str, Any]]:
	"""Return PaddleOCR detections for a loaded PIL image.

	Each result contains:
	- box: the 4-point quadrilateral returned by PaddleOCR
	- text: the recognized text inside the box
	- confidence: the recognition confidence score
	"""

	rgb_image = image.convert("RGB")
	image_array = np.array(rgb_image)
	bgr_image = image_array[:, :, ::-1]
	ocr_engine = PaddleOCR(
		use_doc_orientation_classify=False,
		use_doc_unwarping=False,
		use_textline_orientation=True,
		lang="en",
	)
	ocr_result = ocr_engine.predict(
		bgr_image,
		text_det_limit_side_len=1536,
		text_det_limit_type="max",
	)

	if not ocr_result:
		return []

	page_result = ocr_result[0]
	boxes = page_result.get("dt_polys", [])
	texts = page_result.get("rec_texts", [])
	scores = page_result.get("rec_scores", [])

	text_boxes = []
	for box, text, confidence in zip(boxes, texts, scores):
		text_boxes.append(
			{
				"box": [[float(x), float(y)] for x, y in box],
				"text": text,
				"confidence": float(confidence),
			}
		)

	return text_boxes