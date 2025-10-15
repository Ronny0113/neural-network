import numpy as np
import matplotlib.pyplot as plt
import cv2
from collections import deque

np.random.seed(43)


def show_img(img):
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.show()


# Загружаем изображение в градациях серого
img = cv2.imread("2.jpg", cv2.IMREAD_GRAYSCALE)


def resize_image(image, width=800, height=600):
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


img = resize_image(img)
show_img(img)

kernel = np.array([
    [-1, -2, -1],
    [-2, 13, -2],
    [-1, -2, -1]
])


def apply_filter(img, kernel):
    output = np.zeros_like(img)
    padding_img = np.pad(img, pad_width=1, mode='edge')
    c = kernel * 5 / np.sum(kernel * 5)

    for i in range(1, padding_img.shape[0] - 1):
        for j in range(1, padding_img.shape[1] - 1):
            output[i - 1, j - 1] = np.sum(c * padding_img[i - 1:i + 2, j - 1:j + 2])

    return output


filtered_img = apply_filter(img, kernel)
show_img(filtered_img)


def get_diff_matrix(filtered_img):
    filtered_img = filtered_img.astype(np.int16)
    output = np.zeros(shape=filtered_img.shape, dtype=np.int16)
    for i in range(filtered_img.shape[0]):
        for j in range(1, filtered_img.shape[1]):
            output[i, j] = filtered_img[i, j] - filtered_img[i, j - 1]
    return output


diff_matrix = get_diff_matrix(filtered_img)


def bin_segment(diff_matrix):
    abs_diff_matrix = np.abs(diff_matrix)
    threshold = np.max(abs_diff_matrix) * 0.61
    binary_mask = abs_diff_matrix >= threshold
    return binary_mask


binary_mask = bin_segment(diff_matrix)
show_img(binary_mask)


def fill_gaps_borders(binary_mask):
    filled_gaps_mask = binary_mask.copy()
    for i in range(1, binary_mask.shape[0] - 1):
        for j in range(1, binary_mask.shape[1] - 1):
            if binary_mask[i, j] == 0 and (
                    binary_mask[i - 1, j] == 1 or
                    binary_mask[i + 1, j] == 1 or
                    binary_mask[i, j - 1] == 1 or
                    binary_mask[i, j + 1] == 1):
                filled_gaps_mask[i, j] = 1
    return filled_gaps_mask


filled_gaps_mask = fill_gaps_borders(binary_mask)
show_img(filled_gaps_mask)


def get_gaps(image, seed_point):
    segmented_image = image.copy()
    rows, cols = image.shape
    old_value = image[seed_point[1], seed_point[0]]

    if old_value == 1:
        return segmented_image

    queue = deque([seed_point])
    visited = np.zeros_like(image, dtype=bool)
    visited[seed_point[1], seed_point[0]] = True

    while queue:
        x, y = queue.popleft()
        segmented_image[y, x] = 1

        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < cols and 0 <= ny < rows and not visited[ny, nx]:
                if image[ny, nx] == old_value:
                    queue.append((nx, ny))
                    visited[ny, nx] = True

    return segmented_image


segmented_image = ~get_gaps(filled_gaps_mask, [0, 0]) + filled_gaps_mask
show_img(segmented_image)
