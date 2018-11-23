import pandas as pd
from absl import app, flags
import glob
import numpy as np
import os

flags.DEFINE_string('dir_inf', '', 'path to inference result dir')
FLAGS = flags.FLAGS

def main(argv=None):
    inference_result_path_list = glob.glob(os.path.join(FLAGS.dir_inf, "*.pickle"))
    total_matrix = pd.DataFrame(np.zeros((112200 - 1, 341)))
    for cur_inference_result_path in inference_result_path_list:
        cur_df = pd.read_pickle(cur_inference_result_path)
        id = cur_df[[0]]
        total_matrix += cur_df

    total_matrix = total_matrix / len(inference_result_path_list)

    total_matrix = total_matrix.astype({0: 'int64'})
    total_matrix[[0]] = id
    total_matrix.to_pickle(os.path.join(FLAGS.dir_inf, "ensemble.pickle"))

if __name__ == '__main__':
    app.run(main)

