import os

from torch import nn
from transformers import DebertaForSequenceClassification, DebertaTokenizer, AutoModel, \
    AutoModelForSequenceClassification
from transformers import DistilBertForSequenceClassification, RobertaForSequenceClassification, \
    BertForSequenceClassification, AutoTokenizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_pretrained_model_and_tokenizer(current_dir, model_name, num_labels):
    if 'distil' in model_name:
        model_path = os.path.join(current_dir, "distillbert")
        model = DistilBertForSequenceClassification.from_pretrained(model_path, num_labels=num_labels,
    ignore_mismatched_sizes=True )
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

        # model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=num_labels
        #
        #     )
        # tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=True)

    # elif model_name == 'bert':
    #     model_path = "../bert"
    #     model = BertForSequenceClassification.from_pretrained(model_path, num_labels=num_labels)
    #     tokenizer = AutoTokenizer.from_pretrained(model_path)
    elif 'scibert' in model_name:
        model_path = os.path.join(current_dir, "localscibert")
        model = BertForSequenceClassification.from_pretrained(model_path, num_labels=num_labels,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    elif 'roberta' in model_name:
        model_path = os.path.join(current_dir, "roberta_base")
        model = RobertaForSequenceClassification.from_pretrained(model_path, num_labels=num_labels,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    elif 'deberta' in model_name:
        model_path = os.path.join(current_dir, "deberta_base")
        model = DebertaForSequenceClassification.from_pretrained(model_path, num_labels=num_labels,
            )
        tokenizer = DebertaTokenizer.from_pretrained(model_path, use_fast=True)
    elif 'sentence_bert' in model_name.lower():
        model_path = os.path.join(current_dir, "sentence_bert")  # 你应提前下载并放在这个目录
        model = AutoModel.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    else:
        # model_path = os.path.join(current_dir, "./")
        raise ValueError(f"Unsupported model_name: {model_name}")  # exit(0)
    return model, tokenizer


def count_layers(model):
    # 获取模型的类名
    model_class_name = model.__class__.__name__
    if model_class_name == 'DistilBertForSequenceClassification':
        encoder_layers = model.distilbert.transformer.layer
    elif model_class_name == 'BertForSequenceClassification':
        encoder_layers = model.bert.encoder.layer
    elif model_class_name == 'RobertaForSequenceClassification':
        encoder_layers = model.roberta.encoder.layer
    elif model_class_name == 'DebertaForSequenceClassification':
        encoder_layers = model.deberta.encoder.layer
    else:
        raise ValueError(f"Unsupported model class: {model_class_name}")
    layer_count = len(encoder_layers)
    # print(f"{model_class_name} model has {layer_count} layers.")
    return layer_count


def freeze_model_layers(model, num_layers_to_freeze):
    if hasattr(model, "bert"):
        layers = model.bert.encoder.layer
    elif hasattr(model, "distilbert"):
        layers = model.distilbert.transformer.layer
    elif hasattr(model, "roberta"):
        layers = model.roberta.encoder.layer
    elif hasattr(model, "deberta"):
        layers = model.deberta.encoder.layer
    else:
        raise ValueError("Model architecture not supported for layer freezing.")

    # 冻结前 num_layers_to_freeze 层
    for layer in layers[:num_layers_to_freeze]:
        for param in layer.parameters():
            param.requires_grad = False

    # 冻结 embedding 层
    if hasattr(model, "bert"):
        for param in model.bert.embeddings.parameters():
            param.requires_grad = False
    elif hasattr(model, "distilbert"):
        for param in model.distilbert.embeddings.parameters():
            param.requires_grad = False
    elif hasattr(model, "roberta"):
        for param in model.roberta.embeddings.parameters():
            param.requires_grad = False
    elif hasattr(model, "deberta"):
        for param in model.deberta.embeddings.parameters():
            param.requires_grad = False

    return model


class BERT(nn.Module):
    def __init__(self, bert_version, num_labels):
        super(BERT, self).__init__()

        self.bert = BertForSequenceClassification.from_pretrained(bert_version, num_labels=num_labels)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        return outputs, outputs.logits


def load_pretrained_model_and_tokenizer_supervised0(current_dir, model_name, num_labels, finetuned_path=None):
    """
    Args:
        current_dir: 当前代码路径
        model_name: 模型名字（如 "distilbert"）
        num_labels: 分类类别数
        finetuned_path: 如果提供，优先加载这个已经训练过的模型路径
    """
    # 优先加载 finetuned 模型
    print(f"finetuned_path: {finetuned_path}")
    if finetuned_path and os.path.isdir(finetuned_path):
        model_path = finetuned_path
        # tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        # model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=num_labels)

    else:
        # 默认：加载原始模型或本地缓存
        local_model_path = os.path.join(current_dir, model_name)
        if not os.path.exists(local_model_path):
            print(f"not os.path.exists(local_model_path): {local_model_path}")

            if model_name == "distilbert":
                model_path = "distilbert-base-uncased"
            elif model_name == "bert":
                model_path = "bert-base-uncased"
            elif model_name == "scibert":
                model_path = "allenai/scibert_scivocab_uncased"
            elif model_name == "roberta":
                model_path = "roberta-base"
            elif model_name == "deberta":
                model_path = "microsoft/deberta-base"
            elif model_name == "sentence_bert":
                model_path = "sentence-transformers/all-MiniLM-L6-v2"
            else:
                raise ValueError(f"Unsupported model name: {model_name}")
        else:
            model_path = local_model_path
            from transformers import DistilBertModel, DistilBertTokenizer
            model = DistilBertModel.from_pretrained(model_path)  # tput_hidden_states=True
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, use_cache=True)
            return model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, use_cache=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=num_labels)

    return model, tokenizer


def load_pretrained_model_and_tokenizer_supervised(current_dir, model_name, num_labels, finetuned_path=None):
    # 优先加载提供的微调模型
    if finetuned_path and os.path.isdir(finetuned_path):
        model_path = finetuned_path
    else:
        # 尝试加载当前目录下的缓存模型
        local_model_path = os.path.join(current_dir, model_name)
        if os.path.exists(local_model_path):
            model_path = local_model_path
        else:
            # 根据模型名称选择远端权重
            if model_name == "distilbert":
                model_path = "distilbert-base-uncased"
            elif model_name == "bert":
                model_path = "bert-base-uncased"
            elif model_name == "scibert":
                model_path = "allenai/scibert_scivocab_uncased"
            elif model_name == "roberta":
                model_path = "roberta-base"
            elif model_name == "deberta":
                model_path = "microsoft/deberta-base"
            elif model_name == "sentence_bert":
                model_path = "sentence-transformers/all-MiniLM-L6-v2"
            else:
                raise ValueError(f"Unsupported model name: {model_name}")
    # 统一返回 AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=num_labels)
    return model, tokenizer


def load_pretrained_model_and_tokenizer_unspervised(current_dir, model_name):
    if 'distil' in model_name:
        model_path = os.path.join(current_dir, "distillbert")
        # model = DistilBertForSequenceClassification.from_pretrained(model_path)
        # tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        from transformers import DistilBertModel, DistilBertTokenizer
        model = DistilBertModel.from_pretrained("distilbert-base-uncased") # tput_hidden_states=True
        tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased", use_fast=True)
    else:
        # model_path = os.path.join(current_dir, "./")
        raise ValueError(f"Unsupported model_name: {model_name}")  # exit(0)
    return model, tokenizer
