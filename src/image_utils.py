import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

color_dic = dict({'yellow': [[22, 93, 0], [45, 255, 255]], 'green': [[50, 100, 100], [70, 255, 255]], 'blue': [[96, 156, 93], [135, 255, 255]], 'orange': [[10, 100, 20],[25, 255,  255]]})

class ImageRecognizer:
    def __init__(self):
        pass

    def read_from_file(self, file_path):
        """Read an image from a file."""
        image = cv2.imread(file_path)
        if image is None:
            raise FileNotFoundError(f"Image file '{file_path}' not found.")
        return image
    
    def read_color_file(self, file_path):
        """Read an color_csv from a file."""
        df_colors = pd.read_csv(file_path)
        df_colors.columns = ['color_name', 'lower_bound', 'upper_bound']
        return df_colors.columns
    
    def color_detection(self, img, bricks_color): # bricks_color [lower_hsv -> [0,0,0], upper_hsv -> [0,0,0]]
        lower_bound = 0
        upper_bound = 0
        list_color = color_dic.keys()
        for color_i in list_color:
            if color_i == bricks_color:
                lower_bound, upper_bound = color_dic[bricks_color]
                print("Detecting {} color Bricks".format(bricks_color))
        bricks_list = []
        min_size = 5
        img = self.read_from_file(img)
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        low_hsv = np.array(lower_bound,  dtype="uint8")
        high_hsv = np.array(upper_bound,  dtype="uint8")
        colorseg_img = cv2.inRange(hsv_img, low_hsv, high_hsv)
        contours, hierarchy = cv2.findContours(colorseg_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contourIdx, cnt in enumerate(contours):
            # filter out tiny segments
            x, y, w, h = cv2.boundingRect(cnt)
            if (w < min_size) or (h < min_size):
                continue
            bricks_list.append(cnt)
        for cnt in bricks_list:
            cv2.fillPoly(colorseg_img, pts=[cnt], color=(255,255,255))
            bricks_img = cv2.bitwise_and(img, img, mask=colorseg_img)

        return bricks_img

    def convert_to_grayscale(self, image):
        # Converts an image to grayscale.
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    def display_image(self, image, title='Image'):
        # Display an image using matplotlib.
        if len(image.shape) == 2:
            plt.imshow(image, cmap='gray')
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            plt.imshow(image_rgb)
        plt.title(title)
        plt.axis('off')
        plt.show()

# Example usage:
'''
image_reader = ImageReader()

file_path = 'path/to/your/image.jpg'
image_from_file = image_reader.read_from_file(file_path)
image_reader.display_image(image_from_file, title='Image from File')

# Converting an image to grayscale and displaying it
grayscale_image = image_reader.convert_to_grayscale(image_from_file)
image_reader.display_image(grayscale_image, title='Grayscale Image')
'''

