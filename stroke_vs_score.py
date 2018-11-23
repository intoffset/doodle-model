#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from absl import app, flags
from tqdm import tqdm
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import copy

import util
from data import DatasetManager
from constant import *
import config

FLAGS = flags.FLAGS
flags.DEFINE_string('inference', '../output/inference', 'path to inference directory')
flags.DEFINE_string('plot', '../output/plot', 'path to plot figure directory')
flags.DEFINE_integer('top_n', 3, 'top N ranking')

BINS = 20


def _count_stroke_section(drawing):
    """

    :param drawing:
    :return:

    >>> drawing = [np.array([[ 0, 5, 10], [0, 0, 0]], dtype=np.uint8), np.array([[0, 4], [0, 4]], dtype=np.uint8)]
    >>> _count_stroke_section(drawing)
    3
    """
    return sum([len(s[0, :])-1 for s in drawing])


def _calc_stroke_length(drawing):
    """

    :param drawing:
    :return:

    >>> drawing = [np.array([[ 0, 5, 10], [0, 0, 0]], dtype=np.uint8), np.array([[0, 0], [0, 4]], dtype=np.uint8)]
    >>> _calc_stroke_length(drawing)
    14.0
    """
    length = 0.
    for s in drawing:
        s = s.astype(int)
        xdiff = np.diff(s[0])
        ydiff = np.diff(s[1])
        length += sum([np.sqrt(x**2 + y**2) for x, y in zip(xdiff, ydiff)])

    return length


def main(argv=None):
    dataset_manager = DatasetManager(FLAGS.input)
    _, valid_dataset_container = dataset_manager.gen_train_and_valid(
        idx_kfold=FLAGS.idx_kfold, kfold=FLAGS.kfold,
        # 以下Datasetクラスに渡す引数
        shape=(FLAGS.img_height, FLAGS.img_width, NUM_CHANNELS), mode='train')

    dict_num_stroke = {
        c: {"recognized": [], "not-recognized": [], "top-n": [], "not-top-n": []}
        for c in CATEGORY_ID_DICT.keys()}
    dict_num_section = copy.deepcopy(dict_num_stroke)
    dict_len_stroke = copy.deepcopy(dict_num_stroke)
    for dataset in valid_dataset_container:
        df_src = dataset.dataframe
        path_csv = dataset.path_csv
        path_pickle = os.path.join(FLAGS.inference, os.path.splitext(os.path.basename(path_csv))[0] + '.pickle')
        df_inf = pd.read_pickle(path_pickle)
        df_inf.columns = ['key_id'] + [ID_CATEGORY_DICT[idx] for idx in range(NUM_CATEGORY)]
        df_inf.set_index('key_id', inplace=True)
        for i, (k, row) in enumerate(tqdm(df_src.iterrows(), total=len(df_src.index), ascii=True)):
            key_id = row['key_id']
            word = row['word']
            recognized = row['recognized']
            drawing = util.parse_drawing(row['drawing'])
            inf = df_inf.loc[key_id]
            top_n_words = inf.nlargest(FLAGS.top_n).index.values
            num_stroke = len(drawing)
            num_section = _count_stroke_section(drawing)
            len_stroke = _calc_stroke_length(drawing)

            if word in top_n_words:
                dict_num_stroke[word]['top-n'].append(num_stroke)
                dict_num_section[word]['top-n'].append(num_section)
                dict_len_stroke[word]['top-n'].append(len_stroke)
            else:
                dict_num_stroke[word]['not-top-n'].append(num_stroke)
                dict_num_section[word]['not-top-n'].append(num_section)
                dict_len_stroke[word]['not-top-n'].append(len_stroke)

            if recognized:
                dict_num_stroke[word]['recognized'].append(num_stroke)
                dict_num_section[word]['recognized'].append(num_section)
                dict_len_stroke[word]['recognized'].append(len_stroke)
            else:
                dict_num_stroke[word]['not-recognized'].append(num_stroke)
                dict_num_section[word]['not-recognized'].append(num_section)
                dict_len_stroke[word]['not-recognized'].append(len_stroke)

    save_histgram(os.path.join(FLAGS.plot, "num_stroke"), dict_num_stroke)
    save_histgram(os.path.join(FLAGS.plot, "num_section"), dict_num_section)
    save_histgram(os.path.join(FLAGS.plot, "len_stroke"), dict_len_stroke)


def save_histgram(dir_out, dictionary):
    os.makedirs(dir_out, exist_ok=True)
    submitname_dict = {cat: cat.replace(" ", "_") for cat in CATEGORY_ID_DICT.keys()}
    for category, subdict in dictionary.items():
        max_val = np.max([np.max(v) for k, v in subdict.items()])
        bins = np.linspace(0, max_val, BINS, dtype=float)
        path_out = os.path.join(dir_out, submitname_dict[category] + ".png")
        for k, values in subdict.items():
            sns.distplot(values, label=k, bins=bins, norm_hist=True)

        plt.title(category)
        plt.legend()

        plt.savefig(path_out)
        plt.show()
        plt.close()



if __name__ == '__main__':
    import doctest
    doctest.testmod()
    app.run(main)
