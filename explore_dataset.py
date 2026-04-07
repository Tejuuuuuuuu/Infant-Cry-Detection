import os

dataset_path = "archive (1) (1)"

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):
        files = os.listdir(folder_path)
        print(folder, ":", len(files), "files")