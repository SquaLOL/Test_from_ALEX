import cv2
import numpy as np

def load_image(filepath: str) -> np.ndarray:
    img = cv2.imread('data/pix.png', cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Не удалось загрузить изображение: {filepath}")
    return img

BROKEN_PIXEL_THRESHOLD = 128
def find_broken_pixels(image):
    broken_pixels = []
    height, width = image.shape
    for y in range(height):
        for x in range(width):
            if image[y, x] > BROKEN_PIXEL_THRESHOLD:
                broken_pixels.append((x, y))
    return broken_pixels

print(find_broken_pixels(load_image('data/pix.png')))

# def _main_(): 1