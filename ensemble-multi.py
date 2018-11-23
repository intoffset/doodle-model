#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
from absl import app, flags
import glob
import numpy as np
import os

flags.DEFINE_string('inference', '../output/inference-multi', 'path to inference directory')
flags.DEFINE_string('ensemble', '../output/ensemble', 'path to inference directory')
FLAGS = flags.FLAGS

def main(argv=None):
    dict_pickles = get_pickles(FLAGS.inference)

    os.makedirs(FLAGS.ensemble, exist_ok=True)

    for name_pickle, inference_result_path_list in dict_pickles.items():
        total_matrix = None
        for cur_inference_result_path in inference_result_path_list:
            cur_df = pd.read_pickle(cur_inference_result_path)
            if total_matrix is None:
                total_matrix = pd.DataFrame(np.zeros((len(cur_df.index), 341)))
            else:
                # Check order of key_id
                assert cur_df[[0]].equals(id), "Order of key_id in pickles are different"
            id = cur_df[[0]]
            total_matrix += cur_df

        total_matrix = total_matrix / len(inference_result_path_list)
        total_matrix = total_matrix.astype({0: 'int64'})
        total_matrix[[0]] = id
        total_matrix.to_pickle(os.path.join(FLAGS.ensemble, name_pickle))


def get_pickles(path_inference):
    subdirs = sorted(filter(os.path.isdir, glob.glob(os.path.join(path_inference, "*"))))
    dict_pickle = {os.path.basename(x): [] for x in glob.glob(os.path.join(subdirs[0], "*.pickle"))}

    for subdir in subdirs:
        for k in dict_pickle.keys():
            assert os.path.isfile(os.path.join(subdir, k))
            dict_pickle[k].append(os.path.join(subdir, k))

    return dict_pickle


if __name__ == '__main__':
    app.run(main)

