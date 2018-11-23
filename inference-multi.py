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

del FLAGS.model
flags.DEFINE_multi_string("model", "../output/model", "path to model directory")
flags.DEFINE_string('inference', '../output/inference-multi', 'path to inference directory')


def main(argv=None):
    for path_model in FLAGS.model:
        path_inference = os.path.join(FLAGS.inference, os.path.basename(path_model))
        _main(path_model, path_inference)


def _main(path_model, path_inference):
    model = create_model(pretrained=False, architecture=FLAGS.archi, is_train=False)
    model = load_pth(model, path_model)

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

    os.makedirs(path_inference, exist_ok=True)

    try:
        num_sample = 0
        for i, dataset in enumerate(valid_dataset_container):
            inference_result_list = []
            print("Inference {}/{} {}".format(i+1, len(valid_dataset_container.csv_files), dataset.path_csv))
            loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=False, num_workers=4)
            with torch.no_grad():
                pbar = tqdm(loader, ascii=True)
                for batch_idx, sample in enumerate(pbar):
                    images, key_id = sample['image'].to(DEVICE), sample['key_id']
                    logits = model.forward(images)
                    softmax_logits = softmax(logits)
                    for cur_key_id, cur_softmax_logits in zip(key_id, softmax_logits):
                        key_id = cur_key_id.item()
                        inference_result_list.append([key_id] + cur_softmax_logits.cpu().data.numpy().tolist())

            path_csv = dataset.path_csv
            path_out = os.path.join(path_inference, os.path.splitext(os.path.basename(path_csv))[0] + '.pickle')
            infres_df = pd.DataFrame(inference_result_list)
            infres_df.to_pickle(path_out)

    except StopIteration:
        pass

if __name__ == '__main__':
    app.run(main)

