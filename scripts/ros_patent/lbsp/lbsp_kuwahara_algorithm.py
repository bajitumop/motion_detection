import cv2
import numpy as np
from numba import njit
import random
from abc import ABC, abstractmethod


# Вспомогательные классы
class BufferedLinkedList:
    """Хранилище истории значений пикселей в виде перезаписывающегося буфера длины max_size"""

    def __init__(self, max_size):
        self._buffer: np.ndarray = np.zeros(max_size, dtype=np.uint8)
        self._head = 0  # Указатель на начало
        self._tail = 0  # Указатель на конец
        self._count = 0  # Текущее количество элементов

    def __iter__(self):
        """Итератор для перебора элементов буфера"""
        for i in range(self._count):
            index = (self._head + i) % len(self._buffer)
            yield self._buffer[index]

    def add(self, item):
        """Добавление нового элемента в буфер"""
        self._buffer[self._tail] = item
        self._tail = (self._tail + 1) % len(self._buffer)
        self._count = min(self._count + 1, len(self._buffer))

    def mean(self) -> np.uint8:
        """Вычисление среднего значения элементов буфера"""
        return np.mean(self._buffer)


class FrameProvider(ABC):
    """Абстрактный базовый класс для получения кадров видео"""

    @abstractmethod
    def can_read(self) -> bool:
        """Проверяет, доступны ли кадры для чтения"""
        pass

    @abstractmethod
    def read_next(self) -> cv2.Mat:
        """Возвращает следующий кадр видео"""
        pass

    @abstractmethod
    def get_frame_info(self) -> str:
        """Возвращает метаинформацию о текущем кадре"""
        pass

    @abstractmethod
    def get_ground_truth(self) -> cv2.Mat:
        """Возвращает ground truth маску для текущего кадра"""
        pass

    @abstractmethod
    def release(self) -> None:
        """Освобождает ресурсы"""
        pass


def lbsp_kuwahara_algorithm(
    frame_provider: FrameProvider,
    tolerance: int = 30,
    t_desc: int = 18,
    k: float = 0.5,
    t_d: int = 30,
    t_rel: float = 0.365,
    kuwahara_window_size: int = 3,
    lbsp_radius: int = 2,
    matched_pixels_to_count: int = 3,
    background_history_size: int = 10,
    chance_to_update: int = 16
):
    """
    Основной алгоритм обнаружения движения на основе:
    1. Фильтра Кувахара для сглаживания текстуры входящих кадров
    2. LBSP (Local Binary Similarity Pattern) дескрипторов для извлечения текстурных характеристик
    3. Адаптивной фоновой модели, обновляющейся во времени

    Параметры:
        frame_provider: FrameProvider - источник видеокадров
        tolerance: int - порог различия пикселей по интенсивности
        t_desc: int - порог для LBSP дескриптора по расстоянию Хемминга
        k: float - коэффициент для порога
        t_d: int - абсолютный порог для LBSP
        t_rel: float - относительный порог для LBSP
        kuwahara_window_size: int - размер окна для фильтра Кувахара
        lbsp_radius: int - радиус для LBSP дескриптора
        matched_pixels_to_count: int - минимально достаточное количество совпадений пикселей
        background_history_size: int - размер фона
        chance_to_update: int - вероятность обновления фона (1/N)
    """
    # Инициализация окон для визуализации
    original_window = setup_window("Original Frame")
    filtered_window = setup_window('Filtered Frame')
    background_model_window = setup_window('Background Model')
    lbsp_mask_window = setup_window('LBSP mask')
    result_window = setup_window('Result')

    # Инициализация переменных
    background_history = None
    counter = 0

    while frame_provider.can_read():
        handle_pause()

        current_frame = frame_provider.read_next()

        if current_frame is None:
            break

        # Инициализация размеров и фоновой модели
        if background_history is None:
            height, width = current_frame.shape[:2]
            background_history = [[BufferedLinkedList(background_history_size)
                                   for _ in range(width)] for _ in range(height)]

        # Сглаживание кадров с помощью фильтра Кувахара
        filtered_frame = kuwahara_filter(current_frame, kuwahara_window_size)

        # Построение фоновой модели
        background_model: np.ndarray = np.zeros_like(filtered_frame, dtype=np.uint8)
        for i in range(filtered_frame.shape[0]):
            for j in range(filtered_frame.shape[1]):
                background_model[i, j] = background_history[i][j].mean()

        # Обнаружение движения
        result: np.ndarray = np.zeros_like(filtered_frame, dtype=np.uint8)
        for i in range(filtered_frame.shape[0]):
            for j in range(filtered_frame.shape[1]):
                current_pixel = filtered_frame[i, j]
                # Подсчет совпадающих пикселей в истории
                matched = sum(1 for bg_pixel in background_history[i][j]
                              if abs(int(bg_pixel) - int(current_pixel)) <= tolerance)

                # Начальное заполнение истории
                if counter < background_history_size:
                    background_history[i][j].add(current_pixel)

                if matched >= matched_pixels_to_count:
                    # Сравнение LBSP дескрипторов
                    desc_current, _, _, _ = lbsp(filtered_frame, i, j, t_d, t_rel, lbsp_radius)
                    desc_model, _, _, _ = lbsp(background_model, i, j, t_d, t_rel, lbsp_radius)
                    difference = get_hamming_distance(desc_current, desc_model)
                    result[i, j] = 255 if difference > t_desc * k else 0
                else:
                    result[i, j] = 255

        # Постобработка результата
        eroded_image = cv2.GaussianBlur(result, (3, 3), 1)
        _, result_image = cv2.threshold(eroded_image, 200, 255, cv2.THRESH_BINARY)

        # Обновление фоновой модели
        if counter >= background_history_size and random.randint(0, chance_to_update - 1) == 0:
            for i in range(result_image.shape[0]):
                for j in range(result_image.shape[1]):
                    if result_image[i, j] == 0:
                        background_history[i][j].add(filtered_frame[i, j])

        counter += 1

        # Отображение результатов
        cv2.imshow(original_window, current_frame)
        cv2.imshow(filtered_window, filtered_frame)
        cv2.imshow(background_model_window, background_model)
        cv2.imshow(lbsp_mask_window, result)
        cv2.imshow(result_window, result_image)

        align_windows([original_window, filtered_window, background_model_window, lbsp_mask_window, result_window])


# Вспомогательные функции
@njit(parallel=True)
def kuwahara_filter(image: cv2.Mat, window_size: int) -> np.ndarray:
    """
    Фильтр Кувахара для сохранения границ при сглаживании текстуры
    Возвращает изображение с сохраненными границами и сглаженными текстурами
    """
    height, width = image.shape
    half_window = window_size // 2
    result: np.ndarray = np.zeros_like(image, dtype=np.uint8)

    for y in range(half_window, height - half_window):
        for x in range(half_window, width - half_window):
            min_variance = float('inf')
            best_mean = 0

            # Определение 4 регионов вокруг пикселя
            regions = [
                (y - half_window, y + 1, x - half_window, x + 1),  # Сверху-слева
                (y - half_window, y + 1, x, x + half_window + 1),  # Сверху-справа
                (y, y + half_window + 1, x - half_window, x + 1),  # Снизу-слева
                (y, y + half_window + 1, x, x + half_window + 1)  # Снизу-справа
            ]

            for region in regions:
                y_start, y_end, x_start, x_end = region
                sum_p = sum_sq = count = 0

                # Вычисление статистик для региона
                for i in range(y_start, y_end):
                    for j in range(x_start, x_end):
                        pixel = float(image[i, j])
                        sum_p += pixel
                        sum_sq += pixel * pixel
                        count += 1

                mean = sum_p / count
                variance = (sum_sq / count) - (mean * mean)

                # Выбор региона с минимальной дисперсией
                if variance < min_variance:
                    min_variance = variance
                    best_mean = mean

            result[y, x] = int(best_mean)

    return result


@njit()
def lbsp(frame: np.ndarray, i: int, j: int, t_d: float, t_rel: float, radius: int):
    """
    Вычисление LBSP (Local Binary Similarity Pattern) дескриптора
    Возвращает:
    - descriptor_abs: бинарный дескриптор по абсолютному порогу
    - ones_count_abs: количество единиц в дескрипторе
    - descriptor_rel: бинарный дескриптор по относительному порогу
    - ones_count_rel: количество единиц в дескрипторе
    - lbsp_radius: радиус окрестности дескриптора
    """
    descriptor_abs = ones_count_abs = descriptor_rel = ones_count_rel = p = 0
    center_val = frame[i, j]

    for y in range(i - radius, i + radius + 1):
        for x in range(j - radius, j + radius + 1):
            if 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
                diff = abs(int(frame[y, x]) - int(center_val))
                if diff < t_d:
                    descriptor_abs += 1 << p
                    ones_count_abs += 1
                if diff < center_val * t_rel:
                    descriptor_rel += 1 << p
                    ones_count_rel += 1
            p += 1

    return descriptor_abs, ones_count_abs, descriptor_rel, ones_count_rel


def get_hamming_distance(number1, number2):
    """Вычисление расстояния Хэмминга между двумя числами"""
    xor_result = number1 ^ number2
    distance = 0
    while xor_result:
        distance += 1
        xor_result &= xor_result - 1
    return distance


# Вспомогательные функции, не относящиеся к алгоритму
def align_windows(windows, start_x=1400, start_y=100, windows_per_row=2) -> None:
    """Упорядочивает окна на экране"""
    pass


def setup_window(name: str) -> str:
    """Создает окно для отображения"""
    pass


def handle_pause():
    """Обрабатывает паузу при нажатии клавиши 'p'"""
    pass
