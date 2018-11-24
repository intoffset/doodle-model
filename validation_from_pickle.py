#!/usr/bin/env python
# -*- coding: utf-8 -*-
import glob

import numpy as np
import torch
from absl import app, flags
from torch.utils.data import DataLoader
from tqdm import tqdm

from constant import *
import config
from data import QuickDrawDataset, DatasetManager
from model import create_model, DEVICE
from util import load_pth, read_multi_pickles
from category import categories
from sklearn.metrics import confusion_matrix
import pandas as pd
import os

FLAGS = flags.FLAGS

flags.DEFINE_string('inference', '../output/inference', 'path to inference directory')
flags.DEFINE_bool('detail', True, "whether to make confusion matrix and some report")


def main(argv=None):

    dataset_manager = DatasetManager(FLAGS.input)
    _, valid_dataset_container = dataset_manager.gen_train_and_valid(
        idx_kfold=FLAGS.idx_kfold, kfold=FLAGS.kfold,
        # 以下Datasetクラスに渡す引数
        shape=(FLAGS.img_height, FLAGS.img_width, NUM_CHANNELS), mode='train',
        draw_first=FLAGS.draw_first, thickness=FLAGS.thickness, white_background=FLAGS.white_background,
        draw_contour=FLAGS.draw_contour, draw_contour_version=FLAGS.draw_contour_version,
        scale=FLAGS.scale, offset=FLAGS.offset)

    total_correct = 0
    num_sample = 0
    arr_score_base = np.asarray([1.0, 1.0 / 2.0, 1.0 / 3.0])

    y_true = []
    y_pred = []
    try:
        num_sample = 0
        for i, dataset in enumerate(valid_dataset_container):
            prefix = os.path.join(
                FLAGS.inference, os.path.splitext(os.path.basename(dataset.path_csv))[0])
            df = read_multi_pickles(prefix)
            df = df.set_index(0)

            print("Validating {}/{}".format(i+1, len(valid_dataset_container.csv_files)))
            train_loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=False, num_workers=4)
            with torch.no_grad():
                pbar = tqdm(train_loader, ascii=True)
                for batch_idx, sample in enumerate(pbar):
                    images, labels, key_id = sample['image'].to(DEVICE), sample['y'].to(DEVICE), sample['key_id']
                    key_id = key_id.numpy()
                    confidence = df.loc[key_id].values
                    confidence = torch.from_numpy(confidence).to(DEVICE)
                    val_conf_top_k, idx_conf_top_k = torch.topk(confidence, 3)
                    idx_conf_top_k = idx_conf_top_k.t()
                    correct = idx_conf_top_k.eq(labels.view(1, -1).expand_as(idx_conf_top_k))
                    cur_pred = torch.sum(correct, dim=1).cpu().data.numpy()
                    cur_score = np.sum(np.multiply(cur_pred, arr_score_base))
                    total_correct += cur_score

                    num_sample += len(labels)
                    pbar.set_description("Validation score in 1~{} is {}".format(i+1, total_correct / num_sample))

                    if FLAGS.detail:
                        cur_y_true = labels.cpu().data.numpy().tolist()
                        cur_y_pred = idx_conf_top_k[0].cpu().data.numpy().tolist()
                        y_true += cur_y_true
                        y_pred += cur_y_pred

    except StopIteration:
        pass

    val_score = total_correct / num_sample

    print("Validation score is {}".format(val_score))

    if FLAGS.detail:
        matrix = confusion_matrix(y_true=y_true, y_pred=y_pred, labels=[k for k in range(340)])
        columns = ["PRED_{}".format(categories[k]) for k in range(340)]
        indices = ["TRUE_{}".format(categories[k]) for k in range(340)]
        df = pd.DataFrame(matrix, columns=columns, index=indices)
        path_inf_dir = FLAGS.inference

        df.to_csv(os.path.join(path_inf_dir, "confusion_matrix.csv"))

        true_arr = np.asarray([matrix[t][t] for t in range(340)])
        argsort = np.argsort(true_arr)
        print("===================== SUMMARIZE =====================")
        for i in range(10):
            cur_target_idx = argsort[i]
            print("WORST{} = {}".format(i + 1, categories[cur_target_idx]))
            cur_miss_pred = np.argsort(matrix[cur_target_idx])
            cur_total = np.sum(matrix[cur_target_idx])
            for j in range(5):
                print("   {} ( {} % )".format(categories[cur_miss_pred[-(j + 1)]],
                                              round(100 * matrix[cur_target_idx][cur_miss_pred[-(j + 1)]] / cur_total, 2)))

if __name__ == '__main__':
    app.run(main)

