# libraries
from PIL import Image

# loads JPEG image
def load_jpeg(image_path):
	return Image.open(image_path)
