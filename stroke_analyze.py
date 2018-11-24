#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
from time import sleep

from absl import app, flags
from tqdm import tqdm
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import copy

import util
from data import DatasetManager, draw_image
from constant import *
import config

FLAGS = flags.FLAGS
flags.DEFINE_string('inference', '../output/inference', 'path to inference directory')
flags.DEFINE_string('stroke', '../output/stroke', 'path to analyzed data directory')
flags.DEFINE_string('pickle', None, 'path to pickle of stroke data')
flags.DEFINE_integer('top_n', 3, 'top N ranking')

BINS = 100
N_LARGEXT = 48
N_COL = 8
N_ROW = N_LARGEXT // N_COL


def main(argv=None):
    os.makedirs(FLAGS.stroke, exist_ok=True)

    if FLAGS.pickle is None:
        df_stroke = get_stroke_data()
        df_stroke.to_pickle(os.path.join(FLAGS.stroke, "stroke.pickle"))
    else:
        df_stroke = pd.read_pickle(os.path.join(FLAGS.pickle))

    submitname_dict = {cat: cat.replace(" ", "_") for cat in CATEGORY_ID_DICT.keys()}

    for col_target in ["num_stroke", "num_section", "len_stroke"]:
        os.makedirs(os.path.join(FLAGS.stroke, col_target), exist_ok=True)

        max_val = df_stroke[col_target].max()
        bins = np.linspace(-1e-8, max_val, BINS, dtype=float)

        path_out = os.path.join(FLAGS.stroke, col_target, "_all.png")
        save_long_stroke_image(df_stroke, col_target, path_out)

        path_out = os.path.join(FLAGS.stroke, col_target, "_all.csv")
        save_stroke_data(df_stroke, col_target, bins, path_out)

        for category in CATEGORY_ID_DICT.keys():
            df_part = df_stroke[df_stroke['word'] == category]

            path_out = os.path.join(FLAGS.stroke, col_target, "{}.png".format(submitname_dict[category]))
            save_long_stroke_image(df_part, col_target, path_out)

            path_out = os.path.join(FLAGS.stroke, col_target, "{}.csv".format(submitname_dict[category]))
            save_stroke_data(df_part, col_target, bins, path_out)


def save_long_stroke_image(df_stroke, column, path_out):
    re_line = re.compile(r'^(.*),(.*),"(.*)"')
    df_longest = df_stroke.nlargest(N_LARGEXT, column)
    fig = plt.figure(figsize=(32, 24))
    for i, (key_id, row) in enumerate(df_longest.iterrows()):
        path_csv = row['path_csv']
        with open(path_csv) as f:
            # skip header
            line = f.readline()
            for line in f:
                if line.startswith(str(key_id) + ','):
                    m = re_line.match(line)
                    drawing = m.group(3)
                    break

        strokes = util.parse_drawing(drawing)
        image = draw_image(strokes, shape=(128, 128, 3),
                           thickness=1, time_color=True, draw_first=False, draw_contour=True, draw_contour_version=3)
        ax = fig.add_subplot(N_ROW, N_COL, i+1)
        ax.set_title("{}\n top_n:{}, recognized:{}\n {}:{}".format(
            row['word'], row['top_n'], row['recognized'], column, row[column]))
        plt.imshow(image)

    plt.subplots_adjust(hspace=0.4, wspace=0.4)
    plt.savefig(path_out)
    plt.close(fig)


def get_stroke_data():
    dataset_manager = DatasetManager(FLAGS.input)
    _, valid_dataset_container = dataset_manager.gen_train_and_valid(
        idx_kfold=FLAGS.idx_kfold, kfold=FLAGS.kfold,
        # 以下Datasetクラスに渡す引数
        shape=(FLAGS.img_height, FLAGS.img_width, NUM_CHANNELS), mode='train')

    dict_stroke = {}
    for dataset in valid_dataset_container:
        df_src = dataset.dataframe
        path_csv = dataset.path_csv
        prefix = os.path.join(FLAGS.inference, os.path.splitext(os.path.basename(path_csv))[0])
        df_inf = util.read_multi_pickles(prefix)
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
            num_section = util.count_stroke_section(drawing)
            len_stroke = util.calc_stroke_length(drawing)

            if word in top_n_words:
                top_n = True
            else:
                top_n = False

            dict_stroke[key_id] = {
                "path_csv": path_csv,
                "word": word,
                "recognized": recognized,
                "top_n": top_n,
                "num_stroke": num_stroke,
                "num_section": num_section,
                "len_stroke": len_stroke,
            }

    df_stroke = pd.DataFrame.from_dict(dict_stroke, orient='index')
    return df_stroke


def save_stroke_data(df, column, bins, path_out):
    grouped = df.groupby(pd.cut(df[column], bins))
    df_count = grouped[['word']].count()
    df_count.rename(columns={'word': 'count'}, inplace=True)
    df_top_n = grouped[['top_n']].sum()
    df_recognized = grouped[['recognized']].sum()
    df_summary = pd.concat([df_count, df_top_n, df_recognized], axis='columns')
    df_summary['top_n_rate'] = df_summary['top_n'] / df_summary['count']
    df_summary['recognized_rate'] = df_summary['recognized'] / df_summary['count']
    df_summary.to_csv(path_out)


if __name__ == '__main__':
    import doctest
    doctest.testmod()
    app.run(main)
