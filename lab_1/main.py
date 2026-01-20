import matplotlib.pyplot as plt
import numpy as np
import requests
from io import BytesIO
from PIL import Image
from skimage.color import rgb2gray
from skimage.transform import radon, iradon, resize

DPI = 350


def crop_to_square(image):
    """Вырезает центральный квадрат из изображения."""
    width, height = image.size
    new_size = min(width, height)

    left = (width - new_size) / 2
    top = (height - new_size) / 2
    right = (width + new_size) / 2
    bottom = (height + new_size) / 2

    return image.crop((left, top, right, bottom))


# Загрузка и первоначальная обработка изображения
url = "https://robotclass.ru/wp-content/uploads/2018/03/donut.jpg"
response = requests.get(url)
img = crop_to_square(Image.open(BytesIO(response.content)))
img_array = np.array(img)
img_gray = rgb2gray(img_array)
img_gray = resize(img_gray, (700, 700), anti_aliasing=True)

# Вывод оригинального изображения
plt.figure(figsize=(6, 6), dpi=DPI)
plt.imshow(img_gray, cmap='gray')
plt.axis('off')
plt.savefig("Оригинал", dpi=DPI, bbox_inches='tight', pad_inches=0)

steps = [1, 5, 10, 15]
# Итерации по шагам изменения угла
for step in steps:
    # Прямое преобразование Радона
    theta = np.arange(0, 181, step)
    sinogram = radon(img_gray, theta=theta)

    # Обратное преобразование Радона
    reconstruction = iradon(sinogram, theta=theta)

    # Вывод изображения прямого преобразования Радона
    plt.figure(figsize=(6, 6), dpi=DPI)
    plt.title("Прямое преобразование Радона")
    plt.xticks(np.arange(0, 181, 20))
    plt.xlabel(r"Угол ($\alpha$)")
    plt.ylabel("Смещение луча (s)")
    im = plt.imshow(sinogram, aspect='auto', cmap='magma', extent=[theta[0], theta[-1], sinogram.shape[0], 0],
                    interpolation='nearest')
    cbar = plt.colorbar(im)
    plt.savefig(f"step_{step}_sinogram.png", dpi=DPI, bbox_inches='tight')

    # Вывод изображения обратного преобразования Радона
    plt.figure(dpi=DPI)
    plt.imshow(reconstruction, cmap='gray')
    plt.axis('off')
    plt.savefig(f"step_{step}.png", dpi=DPI, bbox_inches='tight', pad_inches=0)

