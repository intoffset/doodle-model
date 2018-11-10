#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pandas as pd
import torch
import numpy as np
from absl import app, flags
from tqdm import tqdm

import config
from constant import *
from data import DatasetManager

flags.DEFINE_integer("step", None, help="num of train steps")
FLAGS = flags.FLAGS

BATCH_VALID = 100

class ValDebugger(object):

    def __init__(self):
        self.df_cc = None
        self.df_word = None
        self.df_stroke = None
        self.df_recog = None

    @classmethod
    def sample_to_df(self, sample):
        _sample = {}
        for k, v in sample.items():
            if k in ['image', 'y']:
                continue
            if isinstance(v, torch.Tensor):
                _sample[k] = sample[k].numpy()
            else:
                _sample[k] = sample[k]
        df = pd.DataFrame.from_dict(_sample).set_index('key_id')
        return df

    def save_distribution(self, df, dir_out, global_step):
        os.makedirs(dir_out, exist_ok=True)

        df_cc = df.groupby('countrycode').size().to_frame().transpose()
        df_cc['iter'] = [global_step]
        df_cc = df_cc.set_index('iter')
        if self.df_cc is None:
            self.df_cc = df_cc
        else:
            self.df_cc = pd.concat([self.df_cc, df_cc])
        path_out = os.path.join(dir_out, "countrycode.csv")
        self.df_cc.to_csv(path_out)

        df_word = df.groupby('word').size().to_frame().transpose()
        df_word['iter'] = [global_step]
        df_word = df_word.set_index('iter')
        if self.df_word is None:
            self.df_word = df_word
        else:
            self.df_word = pd.concat([self.df_word, df_word])
        path_out = os.path.join(dir_out, "word.csv")
        self.df_word.to_csv(path_out)

        df_recog = df.groupby('recognized').size().to_frame().transpose()
        df_recog['iter'] = [global_step]
        df_recog = df_recog.set_index('iter')
        if self.df_recog is None:
            self.df_recog = df_recog
        else:
            self.df_recog = pd.concat([self.df_recog, df_recog])
        path_out = os.path.join(dir_out, "recognized.csv")
        self.df_recog.to_csv(path_out)

        df_stroke = df['num_strokes'].describe().to_frame().transpose()
        df_stroke['iter'] = [global_step]
        df_stroke = df_stroke.set_index('iter')
        if self.df_stroke is None:
            self.df_stroke = df_stroke
        else:
            self.df_stroke = pd.concat([self.df_stroke, df_stroke])
        path_out = os.path.join(dir_out, "stroked.csv")
        self.df_stroke.to_csv(path_out)


VAL_DEBUGGER = ValDebugger()


def main(argv=None):
    os.makedirs(FLAGS.model, exist_ok=True)
    os.makedirs(FLAGS.log, exist_ok=True)

    dataset_manager = DatasetManager(FLAGS.input)
    train_container, valid_container = dataset_manager.gen_train_and_valid(
        idx_kfold=FLAGS.idx_kfold, kfold=FLAGS.kfold, shuffle_train=True, shuffle_valid=True, verbose=False,
        # Parameters for DatasetClass
        shape=(FLAGS.img_height, FLAGS.img_width, NUM_CHANNELS), mode='train',
        draw_first=FLAGS.draw_first, thickness=FLAGS.thickness, white_background=FLAGS.white_background,
        draw_contour=FLAGS.draw_contour, draw_contour_version=FLAGS.draw_contour_version, scale=FLAGS.scale,
        offset=FLAGS.offset, debug=True)

    if FLAGS.step is not None:
        total_step = FLAGS.step
    else:
        raise AssertionError("step must be specified.")

    valid_loader = valid_container.batch_loader(batch_size=FLAGS.batch_size, shuffle=True, num_workers=0)
    for global_step in range(total_step):
        validate(valid_loader, global_step)


def validate(valid_loader, global_step):
    pbar = tqdm(valid_loader, ascii=True, total=BATCH_VALID)

    df = []
    for batch_idx, sample in enumerate(pbar):
        if batch_idx == BATCH_VALID:
            break

        _df = VAL_DEBUGGER.sample_to_df(sample)
        df.append(_df)

    pbar.close()

    df = pd.concat(df)
    VAL_DEBUGGER.save_distribution(df, "../output/dist", global_step)


if __name__ == '__main__':
    app.run(main)
