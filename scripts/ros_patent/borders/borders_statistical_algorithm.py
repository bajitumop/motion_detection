import cv2
import numpy as np
from skimage.feature import peak_local_max
from scipy.ndimage import sobel
from abc import ABC, abstractmethod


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
        """Возвращает ground truth маску для текущего кадра (опционально)"""
        pass

    @abstractmethod
    def release(self) -> None:
        """Освобождает ресурсы"""
        pass


def run_borders_statistical_algorithm(
        frame_provider: FrameProvider,      # Поставщик кадров в виде паттерна итератор
        canny_low_threshold: int = 50,      # Нижний порог для алгоритма Canny
        canny_high_threshold: int = 150,    # Верхний порог для алгоритма Canny
        neighborhood_radius: int = 1,       # Радиус окрестности для гауссова фильтра
        sigma: float = 1.0,                 # Среднеквадратическое отклонение для гауссовского ядра
        init_frames_count: int = 200,       # Среднее количество кадров, за которое объект покидает сцену
        beta: float = 2.0,                  # Множитель среднеквадратического отклонения для оценки попадания в интервал
):
    """
    Основной алгоритм детекции движения на основе статистического анализа:
    1. Строит статистическую карту движения
    2. Применяет адаптивные пороги
    3. Выделяет области движения с учетом цветовой модели
    """
    # Инициализация окон для визуализации
    original_window = setup_window("Original Frame")
    statistical_map_window = setup_window("Statistical Map")
    filtered_statistical_map_window = setup_window("Filtered Statistical Map")
    final_statistical_map_window = setup_window("Final Statistical Map")
    current_edges_window = setup_window("Current Edges")
    mask_window = setup_window("Mask")
    eroded_mask_window = setup_window("Eroded Mask")

    # Вычисляемые параметры алгоритма
    v_param = 2 / init_frames_count
    v = 1 / v_param

    # Инициализация структур данных
    statistical_map = None
    kernel, k_max = create_gaussian_kernel(neighborhood_radius, sigma)
    threshold = k_max / v_param
    color_model = None

    # Основной цикл обработки видео
    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, statistical_map_window]):
            break

        frame = frame_provider.read_next()
        if frame is None:
            break

        frame_info = frame_provider.get_frame_info()

        # Инициализация при первом кадре
        if statistical_map is None:
            height, width = frame.shape[:2]
            statistical_map = np.zeros((height, width), dtype=np.float32)
            color_model = ColorGradientModel(frame.shape)

        # Обновление цветовой модели
        color_model.update(frame)

        # Детекция границ и построение статистической карты
        edges = cv2.Canny(frame, canny_low_threshold, canny_high_threshold)
        convolved_edges = cv2.filter2D((edges / 255).astype(np.float32), -1, kernel)
        statistical_map += convolved_edges

        # Применение порогов и выделение областей движения
        final_sm = apply_thresholds(statistical_map, sigma, v, beta)
        background_mask = np.where(final_sm > 0, 0, 1) * edges
        bg_params = color_model.get_parameters()
        foreground_mask = calculate_foreground_mask(frame, bg_params, background_mask)

        # Визуализация промежуточных результатов
        normalized_statistical_map = cv2.normalize(statistical_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        filtered_statistical_map = np.where(statistical_map < threshold, 0, statistical_map)
        eroded_mask = cv2.erode(foreground_mask, kernel)

        # Отображение результатов
        cv2.imshow(original_window, frame)
        cv2.imshow(current_edges_window, convolved_edges)
        cv2.imshow(statistical_map_window, normalized_statistical_map)
        cv2.imshow(filtered_statistical_map_window, filtered_statistical_map)
        cv2.imshow(final_statistical_map_window, filtered_statistical_map)
        cv2.imshow(mask_window, foreground_mask)
        cv2.imshow(eroded_mask_window, eroded_mask)

        align_windows([
            original_window,
            current_edges_window,
            statistical_map_window,
            filtered_statistical_map_window,
            final_statistical_map_window,
            mask_window,
            eroded_mask_window
        ])
        cv2.setWindowTitle(original_window, frame_info)


class ColorGradientModel:
    """Модель фона на основе цветовых и градиентных характеристик"""

    def __init__(self, frame_shape):
        self.frame_shape = frame_shape[:2]
        self.frames_count = 0

        # Статистики для цветовых каналов и градиента
        self.sum_hue = np.zeros(frame_shape[:2], dtype=np.float32)
        self.sum_saturation = np.zeros_like(self.sum_hue)
        self.sum_gradient = np.zeros_like(self.sum_hue)

        self.sum_hue_square = np.zeros_like(self.sum_hue)
        self.sum_saturation_square = np.zeros_like(self.sum_hue)
        self.sum_gradient_square = np.zeros_like(self.sum_hue)

    def update(self, frame):
        """Обновление модели с новым кадром"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)

        # Расчет градиента
        gradient_x = sobel(value, axis=1)
        gradient_y = sobel(value, axis=0)
        gradient_magnitude = np.sqrt(gradient_x ** 2 + gradient_y ** 2)

        # Накопление статистик
        self.sum_hue += hue.astype(np.float32)
        self.sum_saturation += saturation.astype(np.float32)
        self.sum_gradient += gradient_magnitude

        self.sum_hue_square += np.square(hue.astype(np.float32))
        self.sum_saturation_square += np.square(saturation.astype(np.float32))
        self.sum_gradient_square += np.square(gradient_magnitude)

        self.frames_count += 1

    def get_parameters(self):
        """Возвращает параметры распределений (μ и σ)"""
        if self.frames_count < 1:
            return None

        mu_hue = self.sum_hue / self.frames_count
        mu_saturation = self.sum_saturation / self.frames_count
        mu_gradient = self.sum_gradient / self.frames_count

        sigma_hue = np.sqrt((self.sum_hue_square / self.frames_count) - np.square(mu_hue))
        sigma_saturation = np.sqrt((self.sum_saturation_square / self.frames_count) - np.square(mu_saturation))
        sigma_gradient = np.sqrt((self.sum_gradient_square / self.frames_count) - np.square(mu_gradient))

        return mu_hue, mu_saturation, mu_gradient, sigma_hue, sigma_saturation, sigma_gradient


def calculate_foreground_mask(current_frame, background_model_params, background_mask, k=2.0):
    """Вычисление маски переднего плана с учетом статистик фона"""
    if background_model_params is None:
        return np.zeros_like(background_mask)

    mu_hue, mu_saturation, mu_gradient, sigma_hue, sigma_saturation, sigma_gradient = background_model_params

    # Преобразование цветового пространства
    hsv = cv2.cvtColor(current_frame, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)

    # Расчет градиента текущего кадра
    gradient_x = sobel(value, axis=1)
    gradient_y = sobel(value, axis=0)
    current_gradient = np.sqrt(gradient_x ** 2 + gradient_y ** 2)

    # Сравнение с моделью фона
    hue_diff = np.abs(hue - mu_hue)
    saturation_diff = np.abs(saturation - mu_saturation)
    gradient_diff = np.abs(current_gradient - mu_gradient)

    # Пороговая обработка
    hue_mask = hue_diff <= k * sigma_hue
    saturation_mask = saturation_diff <= k * sigma_saturation
    gradient_mask = gradient_diff <= k * sigma_gradient

    combined_mask = hue_mask & saturation_mask & gradient_mask
    refined_mask: np.ndarray = np.where(combined_mask, 0, 1)
    return refined_mask.astype(np.uint8) * 255


def apply_thresholds(statistical_map, sigma, v, beta):
    """Адаптивная пороговая обработка статистической карты"""
    max_kernel_value = 1 / (sigma * np.sqrt(2 * np.pi))
    threshold = max_kernel_value / v

    # Первичная пороговая обработка
    accumulation_thresholded = np.where(statistical_map >= threshold, statistical_map, 0)
    motion_thresholded = np.zeros_like(accumulation_thresholded)

    # Поиск локальных максимумов
    centers_coordinates = peak_local_max(accumulation_thresholded, min_distance=3)

    # Обработка областей вокруг максимумов
    for y, x in centers_coordinates:
        x_min = max(0, x - 5)
        x_max = min(statistical_map.shape[1], x + 6)
        y_min = max(0, y - 5)
        y_max = min(statistical_map.shape[0], y + 6)

        window = accumulation_thresholded[y_min:y_max, x_min:x_max]
        if window.size == 0:
            continue

        # Адаптивный порог на основе стандартного отклонения
        current_sigma = np.std(window)
        cutting_point = current_sigma * beta

        # Создание маски области
        y_win, x_win = window.shape
        y_grid, x_grid = np.ogrid[0:y_win, 0:x_win]
        center_y, center_x = y_win // 2, x_win // 2
        distances = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)
        mask = (distances <= cutting_point).astype(np.float32)

        motion_thresholded[y_min:y_max, x_min:x_max] += window * mask

    # Нормализация результата
    return cv2.normalize(motion_thresholded, None, 0, 1, cv2.NORM_MINMAX)


def create_gaussian_kernel(neighborhood_radius, sigma):
    """Создание гауссовского ядра для фильтрации"""
    ax = np.arange(-neighborhood_radius, neighborhood_radius + 1, dtype=np.float32)
    x, y = np.meshgrid(ax, ax)

    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    kernel /= np.sqrt(2 * np.pi) * sigma
    return kernel, kernel.max()


# Вспомогательные функции, не относящиеся к алгоритму
def align_windows(windows, start_x=1400, start_y=100, windows_per_row=2) -> None:
    """Упорядочивает окна на экране"""
    pass


def any_window_closed(windows: list[str]) -> bool:
    """Проверяет, закрыты ли окна"""
    pass


def setup_window(name: str) -> str:
    """Создает окно для отображения"""
    pass


def handle_pause():
    """Обрабатывает паузу при нажатии клавиши 'p'"""
    pass
