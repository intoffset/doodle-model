import glob
import os
import torch

from constant import *
from ast import literal_eval

import numpy as np
import pandas as pd



def get_submitname_dict():
    def _category_to_submitname(cat):
        return cat.replace(" ", "_")

    submitname_dict = {k: _category_to_submitname(v) for k, v in ID_CATEGORY_DICT.items()}
    return submitname_dict


def parse_drawing(str_drawing):
    _arrays = [np.array(x, dtype=np.uint8) for x in literal_eval(str_drawing)]
    arrays = np.zeros(shape=len(_arrays), dtype=object)
    for i, x in enumerate(arrays):
        arrays[i] = _arrays[i]
    return arrays


def reduce_sample(samples, max_element):
    """
    kfoldに分割

    :param samples:
    :param max_element:
    :return:
    """
    if len(samples) < max_element:
        print("Warning: len(samples)={} < max_element={}".format(len(samples), max_element))
        return samples
    indicies = np.linspace(0, (len(samples))-1, num=max_element, dtype=int)
    return samples[indicies]


def split_rotate(samples, kfold):
    """
    kfoldに分割

    :param samples:
    :param kfold:
    :return:
    """
    assert len(samples) > kfold
    num_sample = len(samples)
    list_samples = []
    for i in range(kfold):
        indicies = np.arange(i, num_sample, kfold)
        list_samples.append(samples[indicies])
    return list_samples


def split_kfold(samples, idx_kfold, kfold):
    """
    kfoldでtrain, sampleに分割する

    :param samples:
    :param idx_kfold:
    :param kfold:
    :return:
    """
    assert 0 <= idx_kfold < kfold
    assert len(samples) >= kfold
    num_sample = len(samples)
    indexes = np.arange(num_sample)
    splitted_indexes = np.array_split(indexes, kfold)
    valid_indexes = splitted_indexes.pop(kfold - idx_kfold -1)
    train_indexes = splitted_indexes
    if isinstance(train_indexes[0], np.ndarray):
        train_indexes = np.concatenate(train_indexes)
    samples_train = samples[train_indexes]
    samples_valid = samples[valid_indexes]
    return samples_train, samples_valid


def latest_pth(dirname):
    def _get_pth_step(filename):
        return int(os.path.splitext(os.path.basename(filename))[0])
    path_pth = sorted(glob.glob(os.path.join(dirname, '*.pth')), key=_get_pth_step)[-1]
    return path_pth


def load_pth(model, path):
    if os.path.isfile(path):
        path_pth = path
    elif os.path.isdir(path):
        path_pth = latest_pth(path)
    else:
        raise ValueError()
    print("Load from {}".format(path_pth))
    model.load_state_dict(torch.load(path_pth))
    return model


def read_multi_pickles(prefix):
    path_pickle = sorted(glob.glob(prefix + "_*.pickle"))
    list_df = []
    for p in path_pickle:
        list_df.append(pd.read_pickle(p))
    df = pd.concat(list_df, ignore_index=True)
    return df


def count_stroke_section(drawing):
    """

    :param drawing:
    :return:

    >>> drawing = [np.array([[ 0, 5, 10], [0, 0, 0]], dtype=np.uint8), np.array([[0, 4], [0, 4]], dtype=np.uint8)]
    >>> count_stroke_section(drawing)
    3
    """
    return sum([len(s[0, :])-1 for s in drawing])


def calc_stroke_length(drawing):
    """

    :param drawing:
    :return:

    >>> drawing = [np.array([[ 0, 5, 10], [0, 0, 0]], dtype=np.uint8), np.array([[0, 0], [0, 4]], dtype=np.uint8)]
    >>> calc_stroke_length(drawing)
    14.0
    """
    length = 0.
    for s in drawing:
        s = s.astype(int)
        xdiff = np.diff(s[0])
        ydiff = np.diff(s[1])
        length += sum([np.sqrt(x**2 + y**2) for x, y in zip(xdiff, ydiff)])

    return length


