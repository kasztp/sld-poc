import cv2
import numpy as np

class Preprocessor:
    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    @staticmethod
    def binarize(image: np.ndarray, threshold: int = 128) -> np.ndarray:
        gray = Preprocessor.to_grayscale(image)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return binary

    @staticmethod
    def denoise(image: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)

    @staticmethod
    def skeletonize(image: np.ndarray) -> np.ndarray:
        """
        Skeletonize a binary image using morphological thinning.
        Input should be a binary image (white foreground, black background).
        """
        # Ensure binary
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        else:
            img = image.copy()

        size = np.size(img)
        skel = np.zeros(img.shape, np.uint8)

        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        done = False

        while not done:
            eroded = cv2.erode(img, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(img, temp)
            skel = cv2.bitwise_or(skel, temp)
            img = eroded.copy()

            zeros = size - cv2.countNonZero(img)
            if zeros == size:
                done = True

        return skel
