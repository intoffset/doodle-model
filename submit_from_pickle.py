import pandas as pd
from absl import app, flags
import glob
import numpy as np
from util import load_pth, get_submitname_dict

flags.DEFINE_string('submission', '', 'path to submission file')
flags.DEFINE_string('pickle_path', '', 'path to inference result')
FLAGS = flags.FLAGS
import os

def main(argv=None):
    inference_result = pd.read_pickle(FLAGS.pickle_path)
    # str型にしないとなんか上手く行かない
    inference_result = inference_result.astype({0: 'str'})
    assert (isinstance(inference_result, pd.DataFrame))

    categories_dict = get_submitname_dict()
    submit_list = []
    for i, (_, items) in enumerate(inference_result.iterrows()):
        print(items[0])
        arr_pred = np.asarray(items)[1:]
        arg_top3 = (-arr_pred).argsort()[:3]
        key_id = int(np.asarray(items)[0])

        submit_list.append({"key_id": key_id,
                            "word": "{} {} {}".format(categories_dict[arg_top3[0]],
                                                      categories_dict[arg_top3[1]],
                                                      categories_dict[arg_top3[2]])})
        if i % 10000 == 0:
            print("finished {} images".format(i))

    os.makedirs(os.path.dirname(FLAGS.submission), exist_ok=True)
    export_df = pd.DataFrame(submit_list)
    export_df.to_csv(FLAGS.submission, index=False)

if __name__ == '__main__':
    app.run(main)