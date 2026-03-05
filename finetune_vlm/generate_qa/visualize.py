import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import json
import os
from collections import Counter

def generate_category_images(image, bbox, target_colors, min_percentage=70, output_dir = ""):
    x_min, y_min, x_max, y_max = bbox
    sub_image = image[y_min:y_max, x_min:x_max]

    total_pixels = sub_image.shape[0] * sub_image.shape[1]
    category_images = []
    bboxes = []
    
    for color in target_colors:
        matching_pixels = np.argwhere(np.all(sub_image == color, axis=-1))
        color_count = matching_pixels.shape[0]
        percentage = (color_count / total_pixels) * 100
        print("percentage: ", percentage)
        if percentage >= min_percentage:
            category_image = np.zeros_like(sub_image)
            category_image[np.all(sub_image == color, axis=-1)] = color
            if matching_pixels.size > 0:
                min_x, min_y = np.min(matching_pixels, axis=0)
                max_x, max_y = np.max(matching_pixels, axis=0)
                bbox_for_category = (min_x + x_min, min_y + y_min, max_x + x_min, max_y + y_min)
                bboxes.append(bbox_for_category)
            else:
                bboxes.append(None)
            category_images.append(category_image)

    import os
    os.makedirs(output_dir, exist_ok=True)
    for i, category_image in enumerate(category_images):
        fig, ax = plt.subplots()
        ax.imshow(category_image)
        if bboxes[i] is not None:
            min_x, min_y, max_x, max_y = bboxes[i]
            rect = patches.Rectangle((min_x, min_y), max_x - min_x, max_y - min_y, linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
        plt.title(f"Category {i+1}")
        plt.savefig(f"{output_dir}/{i}.png")
    
    return category_images, bboxes

def process_json_and_validate(json_path, image_path, seg_image_path):
    with open(json_path, 'r') as file:
        json_data = json.load(file)
    segmentation_image = cv2.imread(seg_image_path)
    segmentation_image = cv2.cvtColor(segmentation_image, cv2.COLOR_BGR2RGB)
    image = cv2.imread(image_path)
    height, width, _ = image.shape
    validations = []
    real_bbox = []
    for obj in json_data[1]:
        bbox = obj['bbox']
        x_min, y_min, x_max, y_max = map(int, [bbox['x_min'], bbox['y_min'], bbox['x_max'], bbox['y_max']])
        bbox = [x_min, y_min, x_max, y_max]
        if x_min < 0 or x_max > width or y_min < 0 or y_max > height:
            continue
        else:
            real_bbox.append(bbox)
    for i, bbox in enumerate(real_bbox):
        generate_category_images(segmentation_image, bbox, [(110, 190, 160), (170, 120, 50), (0, 0, 142)], min_percentage=10, output_dir=str(i))
    return validations

def get_color_distribution(image_path):
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = image_rgb.reshape((-1, 3))
    color_counts = Counter(map(tuple, pixels))
    total_pixels = len(pixels)
    color_ratios = {color: count / total_pixels for color, count in color_counts.items()}
    return color_ratios

def save_color_images(image_path, color_ratios, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for color, ratio in color_ratios.items():
        mask = np.all(image_rgb == color, axis=-1)
        color_image = np.zeros_like(image_rgb)
        color_image[mask] = color 
        output_path = os.path.join(output_folder, f"{color}.png")
        cv2.imwrite(output_path, cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR))
def find_path(json_path):
    image_path = json_path.replace("json", "png").replace("/data/", "/rgb/")
    seg_image_path = json_path.replace("json", "png").replace("/data/", "/seg/")
    return image_path, seg_image_path

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Visualize bounding boxes and color segmentation.")
    parser.add_argument("--json", type=str, help="Path to the JSON data file")
    args = parser.parse_args()

    if args.json and os.path.exists(args.json):
        json_path = args.json
        image_path, seg_image_path = find_path(json_path)
        if os.path.exists(image_path) and os.path.exists(seg_image_path):
            validations = process_json_and_validate(json_path, image_path, seg_image_path)
        else:
            print(f"Error: Image or segmentation file not found for {json_path}")
    else:
        print("Please provide a valid --json path.")