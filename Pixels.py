from PIL import Image
import numpy as np

img = Image.open('data/pix.png').convert("RGB")
arr = np.array(img)

h, w, _ = arr.shape

def restore_pixel(y, x):
    neighbors = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                color = arr[ny, nx]
                if not np.array_equal(color, [255, 255, 255]):
                    neighbors.append(color)
    if neighbors:
        return np.mean(neighbors, axis=0).astype(np.uint8)
    else:
        return np.array([128, 128, 128], dtype=np.uint8)

for y in range(h):
    for x in range(w):
        if np.array_equal(arr[y, x], [255, 255, 255]):
            arr[y, x] = restore_pixel(y, x)

Image.fromarray(arr).save("data/output.png")
