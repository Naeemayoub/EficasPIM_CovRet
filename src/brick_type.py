# auth_brick (Lego, Other)
# brick_type (type1, type2, type3, type4, ...., type_n)
# check_normal_type (faultless, faulty)
# fault_types (broken, colored, ....)

import numpy as np
import cv2
import matplotlib.pyplot as plt

from .image_utils import ImageRecognizer

auth_brick = ["Lego_standard", "Other_manufaturer"]
brick_types = ["type1", "type2", "type3", "type4", "type_n"]
fault_types = ["faultless", "faulty"]
faults_possibilities = ['broken', 'colored']