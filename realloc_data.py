import json
import shutil
import os
import tqdm
import concurrent.futures
import cv2
def find_path(json_path):
    image_path = json_path.replace("json", "png").replace("/data/", "/rgb/")
    seg_image_path = json_path.replace("json", "png").replace("/data/", "/seg/")
    return image_path, seg_image_path
def check_png(image_path):
    try:
        image = cv2.imread(image_path)
        height, width, _ = image.shape
        return True
    except:
        print("FAIL!!!!!  ", image_path)
        return False
    
def check_and_copy(source, dest):
    if os.path.exists(dest) == False:
        shutil.copy2(source, dest)
    if str(dest).endswith(".png") and check_png(dest) == False:
        exit(1)
def copy_file(json_path, base_dirs, output_dir):
    image_path, seg_image_path = find_path(json_path)
    for base_dir in base_dirs:
        if base_dir in json_path:
            break
    json_info = json_path.replace(base_dir, "").split("/")
    trial_name, trial_time, cur_timestamp = json_info[0], json_info[1], json_info[-1]
    cur_timestamp = cur_timestamp.split(".")[0]
    base_file_name = f"{trial_name}_{trial_time}_{cur_timestamp}"
    output_json_path = os.path.join(output_dir, "data", base_file_name + ".json")
    output_image_path = os.path.join(output_dir, "rgb", base_file_name + ".png")
    output_seg_path = os.path.join(output_dir, "seg", base_file_name + ".png")
    
    check_and_copy(json_path, output_json_path)
    check_and_copy(image_path, output_image_path)
    check_and_copy(seg_image_path, output_seg_path)
    
    return output_json_path


def copy_file_with_progress(path, base_dirs, output_dir, pbar):
    dest_path = copy_file(path, base_dirs, output_dir)
    pbar.update(1)
    return {path: dest_path}

def multi_threaded_file_copy(path_list, base_dirs, output_dir):
    path_convert_dict = {}
    with tqdm.tqdm(total=len(path_list)) as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=256) as executor:
            futures = {
                executor.submit(copy_file_with_progress, path, base_dirs, output_dir, pbar): path 
                for path in path_list
            }
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                path_convert_dict.update(result)

    return path_convert_dict

if __name__ == "__main__":
    data_file_list = ["result_orient_1224.json",
                     # "result_orient_1222_2s.json"
                     ]
    data_files = []
    for data_file in data_file_list:
        with open(data_file, "r") as f:
            data = json.load(f)
        data_files.append(data)
    path_list = []
    for data in data_files:
        for trial_name, trial_data in data.items():
            for trial_time, one_trial in trial_data.items():
                for d in one_trial:
                    path_list.append(d["path"])
    print(len(path_list))

    base_dirs = ["/mntcephfs/lab_data/guangxuzhu/chenjiayi/orient_data/",
                 "/mntcephfs/lab_data/guangxuzhu/chenjiayi/orient_data2/",
                 "/mntcephfs/lab_data/guangxuzhu/chenjiayi/orient_data3/",
                 "/mntcephfs/lab_data/guangxuzhu/chenjiayi/orient_data5/",
                ]
    output_dir = "/mntcephfs/lab_data/guangxuzhu/chenjiayi/realloc_data_orient_1225"
    os.makedirs(os.path.join(output_dir, "data"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "seg"), exist_ok=True)
    path_list = list(set(path_list))
    path_convert_dict = multi_threaded_file_copy(path_list, base_dirs, output_dir)
    for data in data_files:
        for trial_name, trial_data in data.items():
            for trial_time, one_trial in trial_data.items():
                for d in one_trial:
                    d["path"] = path_convert_dict[d["path"]]
    result_file_list = "new_" + data_file_list[0]
    
    real_ret_dict = {}
    for data in data_files:
        for trial_name, trial_data in data.items():
            if trial_name not in real_ret_dict:
                real_ret_dict[trial_name] = {}
            real_ret_dict[trial_name].update(trial_data)
    with open("new_" + data_file_list[0], "w" ) as f:
        json.dump(real_ret_dict, f, indent=4)
    