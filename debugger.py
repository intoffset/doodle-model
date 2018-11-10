import os
import pandas as pd
import torch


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
        df_cc['step'] = [global_step]
        df_cc = df_cc.set_index('step')
        if self.df_cc is None:
            self.df_cc = df_cc
        else:
            self.df_cc = pd.concat([self.df_cc, df_cc])
        path_out = os.path.join(dir_out, "countrycode.csv")
        self.df_cc.to_csv(path_out)

        df_word = df.groupby('word').size().to_frame().transpose()
        df_word['step'] = [global_step]
        df_word = df_word.set_index('step')
        if self.df_word is None:
            self.df_word = df_word
        else:
            self.df_word = pd.concat([self.df_word, df_word])
        path_out = os.path.join(dir_out, "word.csv")
        self.df_word.to_csv(path_out)

        df_recog = df.groupby('recognized').size().to_frame().transpose()
        df_recog['step'] = [global_step]
        df_recog = df_recog.set_index('step')
        if self.df_recog is None:
            self.df_recog = df_recog
        else:
            self.df_recog = pd.concat([self.df_recog, df_recog])
        path_out = os.path.join(dir_out, "recognized.csv")
        self.df_recog.to_csv(path_out)

        df_stroke = df['num_strokes'].describe().to_frame().transpose()
        df_stroke['step'] = [global_step]
        df_stroke = df_stroke.set_index('step')
        if self.df_stroke is None:
            self.df_stroke = df_stroke
        else:
            self.df_stroke = pd.concat([self.df_stroke, df_stroke])
        path_out = os.path.join(dir_out, "stroked.csv")
        self.df_stroke.to_csv(path_out)

