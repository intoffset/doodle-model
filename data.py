from __future__ import generator_stop

import PIL
import os
import glob

import torch
import pandas as pd
import numpy as np
import cv2
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from torchvision import transforms
from tqdm import tqdm

from imgaug import augmenters as iaa

import util
from constant import *

import extension as ex


class DatasetContainer(object):
    def __init__(self, csv_files, shuffle=True, verbose=True, apply_augment=True, apply_filter=False, **kwargs):
        self.csv_files = csv_files
        self.shuffle = shuffle
        self.verbose = verbose
        if not apply_augment:
            kwargs.update({'augment': None})
        if not apply_filter:
            kwargs.update({'filter_fn': None})
        self.kwargs = kwargs

    def __iter__(self):
        return DatasetIterator(self.csv_files, self.shuffle, self.verbose, **self.kwargs)

    def num_csv(self):
        return len(self.csv_files)

    def num_sample(self):
        _num_sample = 0
        try:
            pbar = tqdm(self.csv_files, ascii=True)
            for path_csv in pbar:
                with open(path_csv) as f:
                    _num_sample += sum(1 for line in f) - 1
                pbar.set_description("num_sample:{}".format(_num_sample))
        except:
            pass

        return _num_sample

    def batch_loader(self, batch_size, shuffle=True, num_workers=4, epoch=None):
        def _collate_fn(batch):
            batch = list(filter(lambda x: x is not None, batch))
            return default_collate(batch)

        _epoch = 0
        while True:
            _epoch += 1
            for dataset in self:
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                    num_workers=num_workers, collate_fn=_collate_fn)
                for sample in loader:
                    yield sample
                del dataset

            if epoch is not None and _epoch == epoch:
                raise StopIteration


class DatasetIterator(object):
    """Datasetを生成するクラス"""
    def __init__(self, csv_files, shuffle=True, verbose=True, **kwargs):
        self.shuffle = shuffle
        if self.shuffle:
            csv_files = np.random.permutation(csv_files)
        else:
            csv_files = csv_files
        self.csv_files = csv_files
        self.verbose = verbose
        self.kwargs = kwargs
        self._cnt = 0

    def __len__(self):
        return len(self.csv_files)

    def __iter__(self):
        return self

    def __next__(self):
        if self._cnt == len(self):
            raise StopIteration
        path_csv = self.csv_files[self._cnt]
        dataset = QuickDrawDataset(path_csv, **self.kwargs)
        self._cnt += 1
        if self.verbose:
            print("Generate dataset from {} {}/{} len(dataset)={}".format(path_csv, self._cnt, len(self), len(dataset)))
        return dataset


class DatasetManager(object):
    """DatasetIteratorを生成するクラス"""

    def __init__(self, dir_input):
        self.dir_input = dir_input

    def gen_train_and_valid(self, idx_kfold, kfold, shuffle_train=True, shuffle_valid=False,
                            augment_train=True, augment_valid=False, filter_train=False, filter_valid=False,
                            verbose=False, **kwargs):

        def _get_subset_idx(filename):
            return int(os.path.splitext(os.path.basename(filename))[0].replace('train_k', ''))

        csv_files = sorted(glob.glob(os.path.join(self.dir_input, "*.csv")), key=_get_subset_idx)
        assert len(csv_files) > 0, "No csv file in {}".format(self.dir_input)

        csv_train, csv_valid = util.split_kfold(np.array(csv_files), idx_kfold, kfold)

        train_dataset_container = DatasetContainer(
            csv_train, shuffle=shuffle_train, verbose=verbose, apply_augment=augment_train, apply_filter=filter_train, **kwargs)
        valid_dataset_container = DatasetContainer(
            csv_valid, shuffle=shuffle_valid, verbose=verbose, apply_augment=augment_valid, apply_filter=filter_valid, **kwargs)

        return train_dataset_container, valid_dataset_container


class _ToTensor(object):
    def __call__(self, sample):
        image = sample['image']
        # HWC -> CHW
        image = image.transpose((2, 0, 1))
        sample['image'] = torch.from_numpy(image)
        return sample


class _Normalize(object):
    def __call__(self, sample):
        image = sample['image']
        # normalize to [0, 1]
        sample['image'] = image.float() / 255
        return sample


class _InverseNegPos(object):
    def __call__(self, sample):
        sample['image'] = 1. - sample['image']
        return sample


class _Resize(object):
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, sample):
        image = sample['image']
        image_pil = Image.fromarray(np.uint8(image))
        image_pil = transforms.functional.affine(
            image_pil, angle=0, translate=(0,0), scale=self.scale, shear=0, resample=PIL.Image.BILINEAR, fillcolor=0)
        sample['image'] = np.asarray(image_pil)
        return sample


class _BrightnessOffset(object):
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, sample):
        image = sample['image']
        image = image * (1.0 - self.offset) + self.offset
        sample['image'] = image
        return sample


class _Augmentation(object):
    def __init__(self, fliplr=False, scale=0.0, translate=0, rotate=0.0, shear=0.0, piecewise_affine=0.0):
        _augments = []
        if fliplr:
            _augments.append(iaa.Fliplr(0.5))
        if scale > 0.0 or translate > 0 or rotate > 0.0 or shear > 0.0:
            _augments.append(iaa.Affine(
                scale={"x": (1-scale, 1+scale), "y": (1-scale, 1+scale)},
                translate_px={"x": (-translate, +translate), "y": (-translate, +translate)},
                rotate=(-rotate, rotate),
                shear=(-shear, shear)
            ))
        if piecewise_affine != 0:
            _augments.append(iaa.PiecewiseAffine(scale=(-piecewise_affine, piecewise_affine)))

        if len(_augments) > 0:
            self.augments = iaa.Sequential(_augments)
        else:
            self.augments = iaa.Noop()

    def __call__(self, sample):
        image = sample['image']
        image = self.augments.augment_image(image).copy()
        sample['image'] = image
        return sample


class QuickDrawDataset(Dataset):

    def __init__(self, path_csv, shape=(256, 256, 3),
                 mode='train', thickness=6, draw_first=True,
                 white_background=False, draw_contour=False, draw_contour_version=0, scale=None, offset=None,
                 debug=False, augment=None, filter_fn=None):
        self.path_csv = path_csv
        self.dataframe = pd.read_csv(path_csv)
        self.shape = shape
        self.mode = mode
        self.thickness = thickness
        self.draw_first = draw_first
        self.draw_contour = draw_contour
        self.draw_contour_version = draw_contour_version
        self.debug = debug
        self.filter_fn = filter_fn

        _transforms = []

        if scale is not None:
            _transforms.append(_Resize(scale))

        if augment is not None:
            _transforms.append(_Augmentation(**augment))

        _transforms.append(_ToTensor())
        _transforms.append(_Normalize())

        if white_background:
            _transforms.append(_InverseNegPos())
        if offset is not None:
            _transforms.append(_BrightnessOffset(offset))

        self.transform = transforms.Compose(_transforms)

    def __len__(self):
        return len(self.dataframe.index)

    def __getitem__(self, idx):
        """
        train modeでは画像とカテゴリID、test modeでは画像とkey_idを返す
        :param idx:
        :return:
        """
        row = self.dataframe.iloc[idx]

        if self.filter_fn is not None:
            if self.filter_fn(row):
                pass
            else:
                return None

        strokes = util.parse_drawing(row['drawing'])
        image = draw_image(strokes, shape=self.shape, thickness=self.thickness, draw_first=self.draw_first, draw_contour=self.draw_contour, draw_contour_version=self.draw_contour_version)
        sample = {'image': image, 'key_id': row['key_id']}
        if self.mode == 'train':
            sample['y'] = CATEGORY_ID_DICT[row['word']]
        elif self.mode == 'test':
            pass

        if self.transform:
            sample = self.transform(sample)

        if self.debug:
            sample['key_id'] = row['key_id']
            sample['recognized'] = str(row['recognized'])
            sample['countrycode'] = row['countrycode']
            sample['word'] = row['word']
            sample['num_strokes'] = len(strokes)

        return sample


def draw_image(strokes, shape=(256, 256, 3), thickness=6, time_color=True, draw_first=True, draw_contour=False, draw_contour_version=0):
    if draw_contour:
        if draw_first:
            return _draw_image_resize_with_contour(strokes, shape, thickness, draw_contour_version)
        else:
            return _resize_draw_image_with_contour(strokes, shape, thickness, draw_contour_version)
    else:
        if draw_first:
            return _draw_image_resize(strokes, shape, thickness, time_color)
        else:
            return _resize_draw_image(strokes, shape, thickness, time_color)


def _time_color(n_ch, t, time_color):
    if n_ch == 3:
        color = np.array((255, 255, 255)) - min(t, 10) * 13 if time_color else (255, 255, 255)
        color = tuple((int(c) for c in color))
    elif n_ch == 1:
        color = 255 - min(t, 10) * 13 if time_color else 255
    return color


def _resize_draw_image(strokes, shape=(256, 256, 3), thickness=1, time_color=True):
    """縮小してから描画"""
    image = np.zeros(shape=shape, dtype=np.uint8)
    w_max = np.max([np.max(s[0]) for s in strokes])
    h_max = np.max([np.max(s[1]) for s in strokes])
    w_offset = (ORIG_WIDTH - w_max) / 2
    h_offset = (ORIG_HEIGHT - h_max) / 2
    for t, stroke in enumerate(strokes):
        color = _time_color(shape[2], t, time_color)
        stroke[0] = (stroke[0] + w_offset) * shape[0] / ORIG_WIDTH
        stroke[1] = (stroke[1] + h_offset) * shape[1] / ORIG_HEIGHT
        stroke = np.transpose(np.asarray(stroke))
        if stroke.shape[1] == 3:
            stroke = stroke[:, :2]
        stroke = np.int32([stroke])
        cv2.polylines(image, stroke, isClosed=False, color=color, thickness=thickness)
    return image


def _draw_image_resize(strokes, shape=(256, 256, 3), thickness=6, time_color=True):
    """描画してから縮小"""
    img = np.zeros(shape=(ORIG_HEIGHT, ORIG_WIDTH, shape[2]), dtype=np.uint8)
    for t, stroke in enumerate(strokes):
        for i in range(len(stroke[0]) - 1):
            color = _time_color(shape[2], t, time_color)
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
    if shape[0] != ORIG_HEIGHT or shape[1] != ORIG_WIDTH:
        return cv2.resize(img, shape[:2])
    else:
        return img

def _resize_draw_image_with_contour(strokes, shape=(256, 256, 3), thickness=1, version=0):
    """ストロークに応じて色を変える実装"""
    if version == 1:
        return _resize_draw_image_with_contour_ver1(strokes, shape, thickness)
    elif version == 2:
        return _resize_draw_image_with_contour_ver2(strokes, shape, thickness)
    elif version == 3:
        return _resize_draw_image_with_contour_ver3(strokes, shape, thickness)
    elif version == 4:
        return _resize_draw_image_with_contour_ver4(strokes, shape, thickness)
    elif version == 5:
        return _resize_draw_image_with_contour_ver5(strokes, shape, thickness)
    else:
        return _resize_draw_image_with_contour_ver6(strokes, shape, thickness)

def _draw_image_resize_with_contour(strokes, shape=(256, 256, 3), thickness=6, version=0):
    """ストロークに応じて色を変える実装"""
    if version == 1:
        return _draw_image_resize_with_contour_ver1(strokes, shape, thickness)
    elif version == 2:
        return _draw_image_resize_with_contour_ver2(strokes, shape, thickness)
    elif version == 3:
        return _draw_image_resize_with_contour_ver3(strokes, shape, thickness)
    elif version == 4:
        return _draw_image_resize_with_contour_ver4(strokes, shape, thickness)
    elif version == 5:
        return _draw_image_resize_with_contour_ver5(strokes, shape, thickness)
    else:
        return _draw_image_resize_with_contour_ver6(strokes, shape, thickness)

def _resize_draw_image_with_contour_ver1(strokes, shape=(256, 256, 3), thickness=1):
    """縮小してから描画"""
    image = np.zeros(shape=shape, dtype=np.uint8)
    w_max = np.max([np.max(s[0]) for s in strokes])
    h_max = np.max([np.max(s[1]) for s in strokes])
    w_offset = (ORIG_WIDTH - w_max) / 2
    h_offset = (ORIG_HEIGHT - h_max) / 2
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        stroke[0] = (stroke[0] + w_offset) * shape[0] / ORIG_WIDTH
        stroke[1] = (stroke[1] + h_offset) * shape[1] / ORIG_HEIGHT
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_1024(shape[2], total_cnt / total_len)
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    return image


def _draw_image_resize_with_contour_ver1(strokes, shape=(256, 256, 3), thickness=6):
    """描画してから縮小"""
    img = np.zeros(shape=(ORIG_HEIGHT, ORIG_WIDTH, shape[2]), dtype=np.uint8)
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_1024(shape[2], total_cnt / total_len)
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    if shape[0] != ORIG_HEIGHT or shape[1] != ORIG_WIDTH:
        return cv2.resize(img, shape[:2])
    else:
        return img


def _resize_draw_image_with_contour_ver2(strokes, shape=(256, 256, 3), thickness=1):
    """縮小してから描画"""
    image = np.zeros(shape=shape, dtype=np.uint8)
    w_max = np.max([np.max(s[0]) for s in strokes])
    h_max = np.max([np.max(s[1]) for s in strokes])
    w_offset = (ORIG_WIDTH - w_max) / 2
    h_offset = (ORIG_HEIGHT - h_max) / 2
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        stroke[0] = (stroke[0] + w_offset) * shape[0] / ORIG_WIDTH
        stroke[1] = (stroke[1] + h_offset) * shape[1] / ORIG_HEIGHT
        for i in range(len(stroke[0]) - 1):
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness + 2)
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_1024(shape[2], total_cnt / total_len)
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    return image


def _draw_image_resize_with_contour_ver2(strokes, shape=(256, 256, 3), thickness=6):
    """描画してから縮小"""
    img = np.zeros(shape=(ORIG_HEIGHT, ORIG_WIDTH, shape[2]), dtype=np.uint8)
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        for i in range(len(stroke[0]) - 1):
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness + 2)
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_1024(shape[2], total_cnt / total_len)
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    if shape[0] != ORIG_HEIGHT or shape[1] != ORIG_WIDTH:
        return cv2.resize(img, shape[:2])
    else:
        return img


def _resize_draw_image_with_contour_ver3(strokes, shape=(256, 256, 3), thickness=1):
    """縮小してから描画"""
    image = np.zeros(shape=shape, dtype=np.uint8)
    w_max = np.max([np.max(s[0]) for s in strokes])
    h_max = np.max([np.max(s[1]) for s in strokes])
    w_offset = (ORIG_WIDTH - w_max) / 2
    h_offset = (ORIG_HEIGHT - h_max) / 2
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        stroke[0] = (stroke[0] + w_offset) * shape[0] / ORIG_WIDTH
        stroke[1] = (stroke[1] + h_offset) * shape[1] / ORIG_HEIGHT
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    return image


def _draw_image_resize_with_contour_ver3(strokes, shape=(256, 256, 3), thickness=6):
    """描画してから縮小"""
    img = np.zeros(shape=(ORIG_HEIGHT, ORIG_WIDTH, shape[2]), dtype=np.uint8)
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    if shape[0] != ORIG_HEIGHT or shape[1] != ORIG_WIDTH:
        return cv2.resize(img, shape[:2])
    else:
        return img

def _resize_draw_image_with_contour_ver4(strokes, shape=(256, 256, 3), thickness=1):
    """縮小してから描画"""
    image = np.zeros(shape=shape, dtype=np.uint8)
    w_max = np.max([np.max(s[0]) for s in strokes])
    h_max = np.max([np.max(s[1]) for s in strokes])
    w_offset = (ORIG_WIDTH - w_max) / 2
    h_offset = (ORIG_HEIGHT - h_max) / 2
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        stroke[0] = (stroke[0] + w_offset) * shape[0] / ORIG_WIDTH
        stroke[1] = (stroke[1] + h_offset) * shape[1] / ORIG_HEIGHT
        for i in range(len(stroke[0]) - 1):
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness + 2)
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    return image


def _draw_image_resize_with_contour_ver4(strokes, shape=(256, 256, 3), thickness=6):
    """描画してから縮小"""
    img = np.zeros(shape=(ORIG_HEIGHT, ORIG_WIDTH, shape[2]), dtype=np.uint8)
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        for i in range(len(stroke[0]) - 1):
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness + 2)
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    if shape[0] != ORIG_HEIGHT or shape[1] != ORIG_WIDTH:
        return cv2.resize(img, shape[:2])
    else:
        return img

def _resize_draw_image_with_contour_ver5(strokes, shape=(256, 256, 3), thickness=1):
    """縮小してから描画"""
    image = np.zeros(shape=shape, dtype=np.uint8)
    w_max = np.max([np.max(s[0]) for s in strokes])
    h_max = np.max([np.max(s[1]) for s in strokes])
    w_offset = (ORIG_WIDTH - w_max) / 2
    h_offset = (ORIG_HEIGHT - h_max) / 2
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        stroke[0] = (stroke[0] + w_offset) * shape[0] / ORIG_WIDTH
        stroke[1] = (stroke[1] + h_offset) * shape[1] / ORIG_HEIGHT
        count = len(stroke[0]) - 1
        alpha = 1.0
        for i in range(len(stroke[0]) - 1):
            thickness_rate = 1.0 - alpha * np.maximum(0.0, np.minimum(i / count, 1.0))
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, int(3 + thickness_rate * (thickness)))
        for i in range(len(stroke[0]) - 1):
            thickness_rate = 1.0 - alpha * (i / count)
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, int(1 + thickness_rate * (thickness)))
            total_cnt = total_cnt + 1
    return image

def _draw_image_resize_with_contour_ver5(strokes, shape=(256, 256, 3), thickness=6):
    """描画してから縮小"""
    img = np.zeros(shape=(ORIG_HEIGHT, ORIG_WIDTH, shape[2]), dtype=np.uint8)
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        count = len(stroke[0]) - 1
        alpha = 1.0
        for i in range(len(stroke[0]) - 1):
            thickness_rate = 1.0 - alpha * np.maximum(0.0, np.minimum(i / count, 1.0))
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, int(3 + thickness_rate * (thickness)))
        for i in range(len(stroke[0]) - 1):
            thickness_rate = 1.0 - alpha * (i / count)
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, int(1 + thickness_rate * (thickness)))
            total_cnt = total_cnt + 1
    if shape[0] != ORIG_HEIGHT or shape[1] != ORIG_WIDTH:
        return cv2.resize(img, shape[:2])
    else:
        return img

def _resize_draw_image_with_contour_ver6(strokes, shape=(256, 256, 3), thickness=1):
    """縮小してから描画"""
    image = np.zeros(shape=shape, dtype=np.uint8)
    w_max = np.max([np.max(s[0]) for s in strokes])
    h_max = np.max([np.max(s[1]) for s in strokes])
    w_offset = (ORIG_WIDTH - w_max) / 2
    h_offset = (ORIG_HEIGHT - h_max) / 2
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        stroke[0] = (stroke[0] + w_offset) * shape[0] / ORIG_WIDTH
        stroke[1] = (stroke[1] + h_offset) * shape[1] / ORIG_HEIGHT
        # 強調
        color = (255, 255, 255) if shape[2] == 3 else 255
        _ = cv2.circle(image, (stroke[0][0], stroke[1][0]), thickness + 2, color, -1)
        # ver4
        for i in range(len(stroke[0]) - 1):
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness + 2)
        # 強調
        color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
        _ = cv2.circle(image, (stroke[0][0], stroke[1][0]), thickness, color, -1)
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(image, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    return image

def _draw_image_resize_with_contour_ver6(strokes, shape=(256, 256, 3), thickness=6):
    """描画してから縮小"""
    img = np.zeros(shape=(ORIG_HEIGHT, ORIG_WIDTH, shape[2]), dtype=np.uint8)
    total_len = sum(len(s[0]) - 1 for t, s in enumerate(strokes))
    total_cnt = 0
    for t, stroke in enumerate(strokes):
        # 強調
        color = (255, 255, 255) if shape[2] == 3 else 255
        _ = cv2.circle(img, (stroke[0][0], stroke[1][0]), thickness + 2, color, -1)
        # ver4
        for i in range(len(stroke[0]) - 1):
            color = (255, 255, 255) if shape[2] == 3 else 255
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness + 2)
        # 強調
        color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
        _ = cv2.circle(img, (stroke[0][0], stroke[1][0]), thickness, color, -1)
        for i in range(len(stroke[0]) - 1):
            color = ex.float_to_color_halftone(shape[2], total_cnt / total_len)
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, thickness)
            total_cnt = total_cnt + 1
    if shape[0] != ORIG_HEIGHT or shape[1] != ORIG_WIDTH:
        return cv2.resize(img, shape[:2])
    else:
        return img
