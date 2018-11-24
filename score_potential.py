#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import re

from absl import app, flags
import pandas as pd
import glob
import numpy as np

from tqdm import tqdm

import util
from constant import *

FLAGS = flags.FLAGS

flags.DEFINE_string("input", "../chunk/train_simplified", "path to input directory", short_name="i")
flags.DEFINE_string('inference', '../output/inference', 'path to inference directory')
flags.DEFINE_string('potential', '../output/score_potential.csv', 'path to score-potential file')
flags.DEFINE_integer('top_n', 3, 'top N ranking')

OUT_OF_THE_RANK = 'out of the rank'


def main(argv=None):
    def _get_subset_idx(filename):
        return int(os.path.splitext(os.path.basename(filename))[0].replace('train_k', ''))

    path_pickles = sorted(glob.glob(os.path.join(FLAGS.inference, '*.pickle')), key=_get_subset_idx)
    prefixes = list(set([re.sub("_[0-9]+.pickle", "", p) for p in path_pickles]))

    cols = ['rank{}'.format(r) for r in range(1, FLAGS.top_n+1)] + [OUT_OF_THE_RANK]
    df_gt_rank = pd.DataFrame(0, index=_list_category(), columns=cols)

    for i, prefix in enumerate(prefixes):
        print("Analyzing {}/{} {}".format(i+1, len(prefixes), prefix))

        file_gt = os.path.join(FLAGS.input, os.path.basename(prefix) + '.csv')

        df_inf = load_inf(prefix)
        df_gt = load_gt(file_gt)

        df_inf_rank = df_inf.rank(axis='columns', method='min', ascending=False)

        for key_id, row in tqdm(df_inf_rank.iterrows(), total=len(df_inf_rank.index), ascii=True):
            category_gt = df_gt.loc[key_id]['word']
            rank = int(row[category_gt])
            if rank <= FLAGS.top_n:
                df_gt_rank.loc[category_gt]['rank{}'.format(rank)] += 1
            else:
                df_gt_rank.loc[category_gt][OUT_OF_THE_RANK] += 1

    df_score_potential = score_potential(df_gt_rank, FLAGS.top_n)
    df_out = pd.concat([df_gt_rank, df_score_potential], axis=1)
    df_out.to_csv(FLAGS.potential)


def load_gt(file_csv):
    df = pd.read_csv(file_csv)
    df = df.set_index('key_id')
    return df


def load_inf(prefix_pickle):
    df = util.read_multi_pickles(prefix_pickle)
    cols = ['key_id'] + _list_category()
    dict_rename = {k: v for k, v in zip(df.columns.values, cols)}
    df = df.rename(columns=dict_rename)
    df = df.set_index('key_id')
    return df


def _list_category():
    return [ID_CATEGORY_DICT[category_id] for category_id in range(NUM_CATEGORY)]


def score_potential(df, top_n):
    score_potential_base = {'rank{}'.format(i+1): 1.0-1.0/(i+1) for i in range(top_n)}
    score_potential_base.update({OUT_OF_THE_RANK: 1.0})
    df_score_potential = pd.DataFrame(index=_list_category())
    for col in list(df.columns.values):
        df_score_potential['score potential {}'.format(col)] = df.apply(
            lambda x: x[col]*score_potential_base[col]/np.sum(x), axis=1)

    df_score_potential['sum of score potential'] = df_score_potential.apply(lambda x: np.sum(x), axis=1)

    return df_score_potential


if __name__ == '__main__':
    app.run(main)
