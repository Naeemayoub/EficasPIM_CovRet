# auth_brick (Lego, Other)
# brick_type (type1, type2, type3, type4, ...., type_n)
# check_normal_type (Normal, faulty)
# fault_types (broken, colored, ....)

import numpy as np
import cv2
import matplotlib.pyplot as plt

auth_brick = ["Lego_standard", "Other_manufaturer"]
brick_types = ["type1", "type2", "type3", "type4", "type_n"]
fault_types = ["faultless", "faulty"]
faults_possibilities = ['broken', 'colored']


# function for previewing image
def show_Img(text,img_preview,grayscale=False):
    #plt.imshow(img_preview)
    if grayscale==False:
        #convert a color image from BGR to RGB before previewing
        plt.imshow(cv2.cvtColor(img_preview, cv2.COLOR_BGR2RGB))
    else:
        #option for Grayscale images
        plt.imshow(cv2.cvtColor(img_preview, cv2.COLOR_GRAY2RGB))
    plt.title(text)
    plt.show()

def convertToOpenCVHSV(H, S, V):
    return np.array([H // 2, S * 2.55, V * 2.55], np.uint8)

def color_segmentation(img, show_img=False):
        brick_type = []
        # Preprocess: quantize the image to reduce the number of colors
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # 4. Segment the image using predefined values of yellow (min and max colors)
        low_yellow = convertToOpenCVHSV(40, 35, 52)
        high_yellow = convertToOpenCVHSV(56, 95, 93)
        yellow_seg_img = cv2.inRange(hsv_img, low_yellow, high_yellow)
        # Identify and count the number of yellow bricks and create a mask with just the yellow objects
        bricks_list = []
        min_size = 5
        contours, hierarchy = cv2.findContours(yellow_seg_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contourIdx, cnt in enumerate(contours):
            # filter out tiny segments
            x, y, w, h = cv2.boundingRect(cnt)
            if (w < min_size) or (h < min_size):
                continue
            bricks_list.append(cnt)
        yellow_mask_img = np.zeros((img.shape[0], img.shape[1]), np.uint8)
        for cnt in bricks_list:
            cv2.fillPoly(yellow_mask_img, pts=[cnt], color=(255,255,255))
        if show_img:
            cv2.imshow('yellow_mask_img', yellow_mask_img)
        # debug: display only the original yellow bricks found
            bricks_img = cv2.bitwise_and(img, img, mask=yellow_mask_img)
            cv2.imwrite('lego5_bricks_img.jpg', bricks_img)
        # 6. Identify holes in each Lego brick
            diff_img = yellow_mask_img - yellow_seg_img
            cv2.imshow('diff_img', diff_img)
            cv2.imwrite('lego6_diff_img.jpg', diff_img)
            # debug: create new BGR image for debugging purposes
            dbg_img = cv2.cvtColor(yellow_mask_img, cv2.COLOR_GRAY2RGB)
        return brick_type