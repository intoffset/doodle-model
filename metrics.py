import numpy as np
import torch
from torch.autograd import Variable

def softmax_cross_entropy_with_logits():
    def fn(logits, target):
        confidence = torch.nn.functional.log_softmax(logits, 1)
        return torch.nn.NLLLoss()(confidence, target)

    return fn


def sigmoid_cross_entropy_with_logits():
    def fn(logits, target):
        return torch.nn.BCEWithLogitsLoss()(logits, to_one_hot(target.cpu(), n_dims=logits.shape[1]).cuda())

    return fn


def map3():
    ARR_SCORE_BASE = torch.tensor(np.asarray([1.0, 1.0 / 2.0, 1.0 / 3.0]))
    def fn(logits, target):
        val_logits_top_k, idx_logits_top_k = torch.topk(logits, 3)
        idx_logits_top_k = idx_logits_top_k.t()
        correct = idx_logits_top_k.eq(target.view(1, -1).expand_as(idx_logits_top_k))
        pred = torch.sum(correct, dim=1).type(torch.DoubleTensor)
        score = torch.sum(torch.mul(pred, ARR_SCORE_BASE))
        return score

    return fn

def to_one_hot(y, n_dims=None):
    """ Take integer y (tensor or variable) with n dims and convert it to 1-hot representation with n+1 dims. """
    y_tensor = y.data if isinstance(y, Variable) else y
    y_tensor = y_tensor.type(torch.LongTensor).view(-1, 1)
    n_dims = n_dims if n_dims is not None else int(torch.max(y_tensor)) + 1
    y_one_hot = torch.zeros(y_tensor.size()[0], n_dims).scatter_(1, y_tensor, 1)
    y_one_hot = y_one_hot.view(*y.shape, -1)
    return Variable(y_one_hot) if isinstance(y, Variable) else y_one_hot


def apk(actual, predicted, k=10):
    """
    Computes the average precision at k.
    This function computes the average prescision at k between two lists of
    items.
    Parameters
    ----------
    actual : list
             A list of elements that are to be predicted (order doesn't matter)
    predicted : list
                A list of predicted elements (order does matter)
    k : int, optional
        The maximum number of predicted elements
    Returns
    -------
    score : double
            The average precision at k over the input lists
    """
    if len(predicted)>k:
        predicted = predicted[:k]

    score = 0.0
    num_hits = 0.0

    for i,p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i+1.0)

    if not actual:
        return 0.0

    return score / min(len(actual), k)

def mapk(actual, predicted, k=10):
    """
    Computes the mean average precision at k.
    This function computes the mean average prescision at k between two lists
    of lists of items.
    Parameters
    ----------
    actual : list
             A list of lists of elements that are to be predicted
             (order doesn't matter in the lists)
    predicted : list
                A list of lists of predicted elements
                (order matters in the lists)
    k : int, optional
        The maximum number of predicted elements
    Returns
    -------
    score : double
            The mean average precision at k over the input lists
    """
    return np.mean([apk(a,p,k) for a,p in zip(actual, predicted)])
