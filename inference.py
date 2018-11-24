#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import torch
from absl import app, flags
from torch.utils.data import DataLoader
from tqdm import tqdm

from constant import *
import config
from data import DatasetManager, DatasetContainer
from model import create_model, DEVICE
from util import load_pth
from category import categories
import pandas as pd
import os

FLAGS = flags.FLAGS

flags.DEFINE_string('inference', '../output/inference', 'path to inference directory')

MAX_NUM_ROW = 100000


def main(argv=None):

    model = create_model(pretrained=False, architecture=FLAGS.archi, is_train=False)
    model = load_pth(model, FLAGS.model)

    if os.path.isdir(FLAGS.input):
        dataset_manager = DatasetManager(FLAGS.input)
        _, valid_dataset_container = dataset_manager.gen_train_and_valid(
            idx_kfold=FLAGS.idx_kfold, kfold=FLAGS.kfold,
            # 以下Datasetクラスに渡す引数
            shape=(FLAGS.img_height, FLAGS.img_width, NUM_CHANNELS), mode='test',
            draw_first=FLAGS.draw_first, thickness=FLAGS.thickness, white_background=FLAGS.white_background,
            draw_contour=FLAGS.draw_contour, draw_contour_version=FLAGS.draw_contour_version,
            scale=FLAGS.scale, offset=FLAGS.offset)
    elif os.path.isfile(FLAGS.input):
        valid_dataset_container = DatasetContainer(
            csv_files=[FLAGS.input], shuffle=False, apply_augment=False,
            # 以下Datasetクラスに渡す引数
            shape=(FLAGS.img_height, FLAGS.img_width, NUM_CHANNELS), mode='test',
            draw_first=FLAGS.draw_first, thickness=FLAGS.thickness, white_background=FLAGS.white_background,
            draw_contour=FLAGS.draw_contour, draw_contour_version=FLAGS.draw_contour_version,
            scale=FLAGS.scale, offset=FLAGS.offset)

    softmax = torch.nn.Softmax(dim=1)

    os.makedirs(FLAGS.inference, exist_ok=True)

    try:
        num_sample = 0
        for i, dataset in enumerate(valid_dataset_container):
            print("Inference {}/{} {}".format(i+1, len(valid_dataset_container.csv_files), dataset.path_csv))
            loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=False, num_workers=4)
            with torch.no_grad():
                inference_result_list = []
                cnt = 0
                path_csv = dataset.path_csv
                prefix = os.path.join(FLAGS.inference, os.path.splitext(os.path.basename(path_csv))[0])
                pbar = tqdm(loader, ascii=True)
                for batch_idx, sample in enumerate(pbar):
                    images, key_id = sample['image'].to(DEVICE), sample['key_id']
                    logits = model.forward(images)
                    softmax_logits = softmax(logits)
                    for cur_key_id, cur_softmax_logits in zip(key_id, softmax_logits):
                        key_id = cur_key_id.item()
                        inference_result_list.append([key_id] + cur_softmax_logits.cpu().data.numpy().tolist())

                        if len(inference_result_list) >= MAX_NUM_ROW:
                            save_pickle(inference_result_list, prefix, cnt)
                            del inference_result_list
                            inference_result_list = []
                            cnt += 1

                save_pickle(inference_result_list, prefix, cnt)
                del inference_result_list

    except StopIteration:
        pass

def save_pickle(inference_result_list, prefix, cnt):
    path_out = "{}_{}.pickle".format(prefix, cnt)
    infres_df = pd.DataFrame(inference_result_list)
    infres_df.to_pickle(path_out)

if __name__ == '__main__':
    app.run(main)

