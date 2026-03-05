import os
import json
import cv2
import tqdm
import re
import concurrent.futures
import random
import numpy as np

def find_path(json_path):
    image_path = json_path.replace("json", "png").replace("/data/", "/rgb/")
    seg_image_path = json_path.replace("json", "png").replace("/data/", "/seg/")
    return image_path, seg_image_path
def convert(bbox, width, height):
    x1, y1, x2, y2 = bbox
    x1, y1, x2, y2 = x1 / width * 1000, y1 / height * 1000, x2 / width * 1000, y2 / height * 1000
    bbox = [x1, y1, x2, y2]
    formatted_bbox = f"[{', '.join(str(int(num)) for num in bbox)}]"
    return formatted_bbox
def convert_bbox_list(bbox_list, width, height):
    return f"[{', '.join([convert(bbox, width, height) for bbox in bbox_list])}]"
mapping_dict = {}
def parse_static(cat):
    cat = cat.split(".")[-1]
    cat = re.sub(r'\d+', '', cat)
    if cat in mapping_dict:
        cat = mapping_dict[cat]
    return cat
def convert_orient(orient, degree = 0.5):
    orient = float(orient)
    st = 90
    ed = -90
    range_list = [i for i in np.arange(st, ed-1, -degree)]
    near = orient + 360
    for deg in range_list:
        if abs(near - orient) > abs(deg - orient):
            near = deg
    return near
def dict_to_str_dist(data):
    path = data["path"]
    image_path, _ = find_path(path)
    image_path = image_path.replace("/mntcephfs/lab_data/guangxuzhu/chenjiayi/", "/home/chenjiayi/")

    image = cv2.imread(image_path)
    height, width, _ = image.shape
    bbox_data = data["bbox"]
    cnt_vehicle = 0
    cnt_static = 0
    ret = []
    for bbox in bbox_data:
        cur_cat = str(bbox["real_cat"])
        orient = convert_orient(bbox["orient"])
        dist = round(float(bbox['dist']), 1)
        if abs(orient) > 80:
            continue
        if cur_cat.startswith("vehicle"):
            cur_cat = "vehicle"
            cnt_vehicle += 1
        else:
            cur_cat = parse_static(cur_cat)
            cnt_static += 1
        # if cur_cat not in cat_dict:
        #     cat_dict[cur_cat] = []
        bbox_data = convert_bbox_list([bbox["bbox"]], width, height)
        ret.append([f"<ref>{cur_cat}</ref><box>{bbox_data}</box>\nDist: {dist}, Orient: {round(orient,1)}", orient, dist] )
    ret = sorted(ret, key=lambda x: (-x[1], x[2]), reverse=True)
    ret = [x[0] for x in ret]

    return image_path, height, width, "\n".join(ret), cnt_vehicle, cnt_static
def parallel_dict_to_str(data, pbar):
    try:
        image_path, height, width, answer, cnt_vehicle, cnt_static = dict_to_str_dist(data)
        pbar.update(1)
        return {"image": image_path, "answer": answer, "vehicle": cnt_vehicle, "static": cnt_static, "height":height, "width":width}
    except Exception as e:
        print(e)
        exit(1)
        return {}

qa_questions = [
    "Please detect all the object in this image with corresponding bounding box"
]
qa_questions = [
    "Please detect all the object in this image with corresponding bounding box, distance and orientation"
]
def convert_to_qa(qa_list):
    qa_id = 0
    jsonl_list = []
    for qa in qa_list:
        page_path = qa["image"].replace("/mntcephfs/lab_data/guangxuzhu/chenjiayi/realloc_data_orient_1225", "/home/chenjiayi/realloc_data_orient_1225")
        width, height = qa["width"], qa["height"]
        answer = qa["answer"]
        question = random.choice(qa_questions)
        jsonl_entry = {
                "id": qa_id,
                "image": page_path,
                "width":width,
                "height":height,
                "conversations": [
                    {"from": "human", "value": "<image>\n" + question},
                    {"from": "gpt", "value": answer}
                ]
            }
        jsonl_list.append(jsonl_entry)
        qa_id += 1
    return jsonl_list

def save2jsonl(data, file_path):
    with open(file_path, "w",encoding='utf-8') as f:
        for qa in data:
            json_line = json.dumps(qa,ensure_ascii=False)
            f.write(json_line + "\n")

def select_best(qa_list, req_vehicle=2000, req_static=3500, other=1000):
    tot = 0
    for qa in qa_list:
        if qa["static"] + qa["vehicle"] > 2:
            tot += 1
    print(tot)
    ret_qa = []
    middle = []
    other = []
    for qa in qa_list:
        if qa["static"] + qa["vehicle"] > 2:
            ret_qa.append(qa)
        elif qa["static"] + qa["vehicle"] > 1:
            middle.append(qa)
        else:
            other.append(qa)
    print(len(ret_qa), len(middle), len(other))
    random.shuffle(ret_qa)
    random.shuffle(middle)
    random.shuffle(other)
    ret_qa.extend(middle[:10000])
    ret_qa.extend(other[:10000])
    return ret_qa
    qa_list.sort(key=lambda qa: qa["static"], reverse=True)
    ret_qa = []
    used_indices = [False] * len(qa_list)

    for i, qa in enumerate(qa_list):
        if req_static <= 0:
            break
        ret_qa.append(qa)
        used_indices[i] = True
        req_static -= 1

    remaining_qa = [qa_list[i] for i in range(len(qa_list)) if not used_indices[i]]
    remaining_qa.sort(key=lambda qa: qa["vehicle"], reverse=True)
    for qa in remaining_qa:
        if req_vehicle <= 0:
            break
        ret_qa.append(qa)
        used_indices[qa_list.index(qa)] = True
        req_vehicle -= 1
    remaining_qa = [qa_list[i] for i in range(len(qa_list)) if not used_indices[i]]
    if len(remaining_qa) > other:
        ret_qa.extend(random.sample(remaining_qa, other))
    else:
        ret_qa.extend(remaining_qa)
    return ret_qa


if __name__ == "__main__":

    random.seed(20020816)
    json_path = "new_result_orient_1224.json"
    with open(json_path, "r") as f:
        tot_data = json.load(f)

    data_list = []
    for dataset_name, dataset_value in tot_data.items():
        for trial, cur_data in dataset_value.items():
            data_list.extend(cur_data)

    qa_list = []
    with tqdm.tqdm(total=len(data_list), desc="Processing data") as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=128) as executor:
            futures = [executor.submit(parallel_dict_to_str, data, pbar) for data in data_list]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                if len(result)!=0:
                    qa_list.append(result)
    random.shuffle(qa_list)
    print(len(qa_list))
    qa_list = select_best(qa_list)
    random.shuffle(qa_list)
    print(len(qa_list))
    train_length = len(qa_list)-1000
    qa_list_train = qa_list[:train_length]
    qa_list_test = qa_list[train_length:]
    jsonl_list = convert_to_qa(qa_list_train)
    save2jsonl(jsonl_list, "bbox_qa_v1_train.jsonl")
    jsonl_list = convert_to_qa(qa_list_test)
    save2jsonl(jsonl_list, "bbox_qa_v1_test.jsonl")