from PIL import Image
import numpy as np

img = Image.open('data/pix.png').convert("RGB")
arr = np.array(img)

def restore_pixel(arr, x, y):
    h, w, ch = arr.shape
    neighbors = []
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                neighbors_color = arr[ny, nx]
                if not np.array_equal(neighbors_color, [255, 255, 255]):
                    neighbors.append(neighbors_color)
    if neighbors:
        return np.mean(neighbors, axis=0).astype(np.uint8)
    else:
        return np.array([128, 128, 128], dtype=np.uint8)


for y in range(arr.shape[0]):
    for x in range(arr.shape[1]):
        if np.array_equal(arr[y, x], [255, 255, 255]):
            arr[y, x] = restore_pixel(arr, x, y)


out_img = Image.fromarray(arr)
out_img.save("data/output.png")

