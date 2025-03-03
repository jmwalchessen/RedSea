import numpy as np
import subprocess
import os

def generate_brown_resnick_process(n, cell_size, number_of_reps, image_file_name, range_value, smooth_value):

    subprocess.run(["Rscript", "approximate_brown_resnick_data_generation.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(range_value), str(smooth_value)],
                    check = True, capture_output = True, text = False)
    images = np.load(("data/one_tenth/15_by_15/images/" + image_file_name + ".npy"))
    os.remove(("data/one_tenth/15_by_15/images/" + image_file_name + ".npy"))
    return images