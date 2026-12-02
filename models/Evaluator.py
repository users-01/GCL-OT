import logging

import torchmetrics
from ogb.nodeproppred import Evaluator as OGBEvaluator
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import torch
import torch.nn.functional as F

class BaseEvaluator:
    def eval(self, y_true, y_pred, y_pred_prob, mask, num_classes):
        raise NotImplementedError

class OGBAEvaluator(BaseEvaluator):
    def __init__(self, dataset_name):
        self.evaluator = OGBEvaluator(name=dataset_name)


    @torch.no_grad()
    def eval(self, y_true, y_pred, y_pred_prob, mask, num_classes):
        y_true, y_pred = y_true[mask], y_pred[mask]
        input_dict = {'y_true': y_true.unsqueeze(-1), 'y_pred': y_pred.unsqueeze(-1)}
        result = self.evaluator.eval(input_dict)
        f1 = f1_score(input_dict['y_true'], input_dict['y_pred'], average='weighted')
        # return {'acc': result['acc'], 'rocauc': result.get('rocauc', None),'f1': f1}
        return result['acc'], result.get('rocauc', None), f1


# for cora , citeseer, pubmed ...
class CustomEvaluator(BaseEvaluator):
    def __init__(self, num_classes,device):
        self.ACC = torchmetrics.classification.Accuracy(task="multiclass", num_classes=num_classes).to(device)# torch compute
        self.AUROC = torchmetrics.classification.AUROC(task="multiclass", num_classes=num_classes).to(device)#
        self.F1Score = torchmetrics.classification.F1Score(task="multiclass", num_classes=num_classes).to(device)  #
    @torch.no_grad()
    def eval(self, y_true, y_pred, logits, mask, num_classes):
        y_true, y_pred = y_true[mask], y_pred[mask]
        # logging.info(f"y_true:{y_true}")
        # logging.info(f"y_pred:{y_pred}")

        acc = self.ACC(y_pred, y_true)
        # acc = (y_pred == y_true).float().mean()

        # rocauc
        # y_pred_prob = logits[mask]
        y_pred_prob = F.softmax(logits[mask], dim=-1)
        aucroc = None
        if len(y_true.unique()) > 2:
            aucroc = self.AUROC(y_pred_prob, y_true)
        # f1
        f1 = self.F1Score(y_pred, y_true)
        return acc, aucroc, f1

@torch.no_grad()
def get_evaluator(dataset_name, num_classes, device):
    """
    :param device:

    :type device: object
    :type num_classes: int
    :param num_classes:
    :type dataset_name: str

    """
    if dataset_name.startswith('ogbn'):
        return OGBAEvaluator(dataset_name)
    else:
        return CustomEvaluator(num_classes,device)
