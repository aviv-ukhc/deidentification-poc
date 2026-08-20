from __future__ import annotations

from collections.abc import Sequence

from PIL import Image, ImageDraw

Point = Sequence[float]
TextBox = Sequence[Point]


def redact_text_boxes(
	image: Image.Image,
	text_boxes: Sequence[TextBox],
) -> Image.Image:
	"""Return a copy of the image with the provided text boxes filled in black."""

	redacted_image = image.copy()
	drawer = ImageDraw.Draw(redacted_image)

	for box in text_boxes:
		polygon = []
		for point in box:
			x, y = point
			polygon.append((float(x), float(y)))

		drawer.polygon(polygon, fill="black")

	return redacted_image


