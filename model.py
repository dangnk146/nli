import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig, AutoModel, AutoConfig
from transformers.modeling_outputs import SequenceClassifierOutput


DEFAULT_ENCODER = "microsoft/MiniLM-L12-H384-uncased"
MAX_LENGTH = 128
PAD_TOKEN_ID = 0


def tokenizes(examples, tokenizer):
    """Starter-kit signature: tokenizes(sample, tokenizer=tokenizer)."""
    parts = str(examples).split(" [CLS] ", 1)
    if len(parts) == 2:
        premise, hypothesis = parts
        return tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )

    return tokenizer(
        examples,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )


def collate_fn(batch):
    """Accept both starter-kit and HF dataset field names."""
    input_ids = torch.tensor([x["input_ids"] for x in batch], dtype=torch.long)
    lengths = torch.tensor([len(x["input_ids"]) for x in batch], dtype=torch.long)
    labels = torch.tensor(
        [int(x.get("labels", x.get("label", -1))) for x in batch], dtype=torch.long
    )
    attention_mask = (input_ids != PAD_TOKEN_ID).long()
    return {
        "input_ids": input_ids,
        "lengths": lengths,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class NLIConfig(PretrainedConfig):
    model_type = "NLI"

    def __init__(
        self,
        vocab_size=30522,
        hidden_size=384,
        nclass=3,
        pretrained_model_name=DEFAULT_ENCODER,
        encoder_config=None,
        dropout=0.1,
        classifier_hidden_size=384,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.nclass = nclass
        self.pretrained_model_name = pretrained_model_name
        self.encoder_config = encoder_config or {}
        self.dropout = dropout
        self.classifier_hidden_size = classifier_hidden_size
        self.pad_token_id = PAD_TOKEN_ID

        if self.encoder_config:
            self.vocab_size = self.encoder_config.get("vocab_size", self.vocab_size)
            self.hidden_size = self.encoder_config.get("hidden_size", self.hidden_size)
            self.pad_token_id = self.encoder_config.get("pad_token_id", PAD_TOKEN_ID) or PAD_TOKEN_ID


class NLI(PreTrainedModel):
    config_class = NLIConfig

    def __init__(self, config):
        super().__init__(config)
        self.config = config

        enc_cfg_dict = dict(config.encoder_config) if config.encoder_config else {}
        if enc_cfg_dict:
            model_type = enc_cfg_dict.pop("model_type", "bert")
            encoder_cfg = AutoConfig.for_model(model_type, **enc_cfg_dict)
        else:
            encoder_cfg = AutoConfig.from_pretrained(config.pretrained_model_name)
        self.encoder = AutoModel.from_config(encoder_cfg)

        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.classifier_hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.classifier_hidden_size, config.nclass),
        )
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
        self.post_init()

    @classmethod
    def from_encoder(
        cls,
        encoder_name=DEFAULT_ENCODER,
        nclass=3,
        dropout=0.1,
        classifier_hidden_size=384,
    ):
        encoder = AutoModel.from_pretrained(encoder_name, use_safetensors=True)
        cfg = NLIConfig(
            vocab_size=encoder.config.vocab_size,
            hidden_size=encoder.config.hidden_size,
            nclass=nclass,
            pretrained_model_name=encoder_name,
            encoder_config=encoder.config.to_dict(),
            dropout=dropout,
            classifier_hidden_size=classifier_hidden_size,
        )
        model = cls(cfg)
        model.encoder = encoder
        return model

    def load_pretrained_encoder(self):
        pretrained = AutoModel.from_pretrained(
            self.config.pretrained_model_name, use_safetensors=True
        )
        self.encoder.load_state_dict(pretrained.state_dict())
        del pretrained

    def forward(self, input_ids, lengths=None, attention_mask=None, labels=None, **kwargs):
        # lengths is kept for strict starter-kit compatibility.
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state

        cls_vec = last_hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.cat([cls_vec, mean_vec], dim=-1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits, labels.view(-1))

        return SequenceClassifierOutput(loss=loss, logits=logits)
import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel, AutoModel, AutoConfig
from transformers.modeling_outputs import SequenceClassifierOutput


DEFAULT_ENCODER = "microsoft/MiniLM-L12-H384-uncased"


def tokenizes(examples, tokenizer, max_length=128):
    # Keep starter-kit usage: tokenizes(sample, tokenizer=tokenizer)
    return tokenizer(
        examples,
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )


def collate_fn(batch):
    # Be tolerant to both "label" and "labels" keys.
    def _to_list(v):
        if isinstance(v, torch.Tensor):
            return v.tolist()
        return list(v)

    input_ids = torch.tensor([_to_list(x["input_ids"]) for x in batch], dtype=torch.long)
    labels_raw = [x.get("labels", x.get("label", -1)) for x in batch]
    labels = torch.tensor(
        [int(v.item()) if isinstance(v, torch.Tensor) else int(v) for v in labels_raw],
        dtype=torch.long,
    )
    attention_mask = (input_ids != 0).long()
    lengths = torch.tensor([len(x["input_ids"]) for x in batch], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "labels": labels,
    }


class NLIConfig(PretrainedConfig):
    model_type = "NLI"

    def __init__(
        self,
        pretrained_model_name=DEFAULT_ENCODER,
        hidden_size=384,
        nclass=3,
        classifier_dropout=0.1,
        vocab_size=30522,
        encoder_config=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pretrained_model_name = pretrained_model_name
        self.hidden_size = hidden_size
        self.nclass = nclass
        self.classifier_dropout = classifier_dropout
        self.vocab_size = vocab_size
        self.encoder_config = encoder_config or {}

        if self.encoder_config:
            self.hidden_size = self.encoder_config.get("hidden_size", self.hidden_size)
            self.vocab_size = self.encoder_config.get("vocab_size", self.vocab_size)


class NLI(PreTrainedModel):
    config_class = NLIConfig

    def __init__(self, config):
        super().__init__(config)

        # Rebuild encoder skeleton from saved config if available.
        if config.encoder_config:
            enc_cfg = dict(config.encoder_config)
            model_type = enc_cfg.pop("model_type", "bert")
            encoder_config = AutoConfig.for_model(model_type, **enc_cfg)
        else:
            encoder_config = AutoConfig.from_pretrained(config.pretrained_model_name)

        self.encoder = AutoModel.from_config(encoder_config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.nclass)
        self.loss_fn = nn.CrossEntropyLoss()
        self.post_init()

    @classmethod
    def from_encoder(cls, encoder_name=DEFAULT_ENCODER, nclass=3, classifier_dropout=0.1):
        # Keep compatibility with current train.py
        encoder = AutoModel.from_pretrained(encoder_name, use_safetensors=True)
        cfg = NLIConfig(
            pretrained_model_name=encoder_name,
            hidden_size=encoder.config.hidden_size,
            vocab_size=encoder.config.vocab_size,
            nclass=nclass,
            classifier_dropout=classifier_dropout,
            encoder_config=encoder.config.to_dict(),
        )
        model = cls(cfg)
        model.encoder = encoder
        return model

    def load_pretrained_encoder(self):
        # Keep compatibility with bestcore workflow if needed.
        pretrained = AutoModel.from_pretrained(
            self.config.pretrained_model_name, use_safetensors=True
        )
        self.encoder.load_state_dict(pretrained.state_dict())
        del pretrained

    def forward(self, input_ids, lengths=None, attention_mask=None, labels=None, **kwargs):
        # lengths is accepted for starter-kit compatibility.
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels.view(-1))

        return SequenceClassifierOutput(loss=loss, logits=logits)
import torch
import torch.nn as nn
from transformers import (
    PreTrainedModel,
    PretrainedConfig,
    AutoModel,
    AutoConfig,
)
from transformers.modeling_outputs import SequenceClassifierOutput


DEFAULT_ENCODER = "microsoft/MiniLM-L12-H384-uncased"
MAX_LENGTH = 128
PAD_TOKEN_ID = 0  # MiniLM/BERT uses 0 for [PAD]


def collate_fn(batch):
    # Keep exactly the expected contract from the starter template.
    input_ids = torch.tensor([x["input_ids"] for x in batch], dtype=torch.long)
    lengths = torch.tensor([len(x["input_ids"]) for x in batch], dtype=torch.long)
    labels = torch.tensor([int(x["labels"]) for x in batch], dtype=torch.long)
    return {"input_ids": input_ids, "lengths": lengths, "labels": labels}


def tokenizes(examples, tokenizer):
    """Tokenize one concatenated string `"premise [CLS] hypothesis"`.

    test.py joins the two sentences with the literal separator " [CLS] ".
    We split it back so the BERT-style tokenizer can build a proper pair:
        [CLS] premise_tokens [SEP] hypothesis_tokens [SEP]
    """
    parts = examples.split(" [CLS] ", 1)
    if len(parts) == 2:
        premise, hypothesis = parts
    else:
        premise, hypothesis = parts[0], ""

    return tokenizer(
        premise,
        hypothesis,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )


class NLIConfig(PretrainedConfig):
    model_type = "NLI"

    def __init__(
        self,
        vocab_size=30522,
        hidden_size=384,
        nclass=3,
        encoder_name=DEFAULT_ENCODER,
        encoder_config=None,
        dropout=0.1,
        classifier_hidden_size=384,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.encoder_config = encoder_config or {}
        self.nclass = nclass
        self.encoder_name = encoder_name
        self.dropout = dropout
        self.classifier_hidden_size = classifier_hidden_size
        if self.encoder_config:
            self.vocab_size = self.encoder_config.get("vocab_size", self.vocab_size)
            self.hidden_size = self.encoder_config.get("hidden_size", self.hidden_size)
            self.pad_token_id = self.encoder_config.get("pad_token_id", 0) or 0
        else:
            self.pad_token_id = 0


class NLI(PreTrainedModel):
    config_class = NLIConfig

    def __init__(self, config):
        super().__init__(config)
        self.config = config

        # Rebuild the encoder architecture purely from the saved config
        # (no network call). Weights will be filled either by
        # `from_encoder` (initial training) or by `from_pretrained`
        # (loading a checkpoint).
        enc_cfg_dict = dict(config.encoder_config) if config.encoder_config else {}
        if enc_cfg_dict:
            model_type = enc_cfg_dict.pop("model_type", "bert")
            encoder_cfg = AutoConfig.for_model(model_type, **enc_cfg_dict)
        else:
            encoder_cfg = AutoConfig.from_pretrained(config.encoder_name)
        self.encoder = AutoModel.from_config(encoder_cfg)

        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.classifier_hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.classifier_hidden_size, config.nclass),
        )
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
        self.post_init()

    @classmethod
    def from_encoder(
        cls,
        encoder_name=DEFAULT_ENCODER,
        nclass=3,
        dropout=0.1,
        classifier_hidden_size=384,
    ):
        """Build the NLI model with encoder weights downloaded from the Hub.

        Use this once at training time. After `save_pretrained("./MODEL")`,
        reload with `NLI.from_pretrained("./MODEL")` like test.py does.
        """
        # transformers==4.57.3 blocks torch.load(.bin) with torch<2.6 due to CVE.
        # Force safetensors so the code still works with torch==2.5.1.
        encoder = AutoModel.from_pretrained(encoder_name, use_safetensors=True)
        cfg = NLIConfig(
            vocab_size=encoder.config.vocab_size,
            hidden_size=encoder.config.hidden_size,
            encoder_config=encoder.config.to_dict(),
            nclass=nclass,
            encoder_name=encoder_name,
            dropout=dropout,
            classifier_hidden_size=classifier_hidden_size,
        )
        model = cls(cfg)
        model.encoder = encoder  # overwrite the random skeleton
        return model

    def forward(self, input_ids, lengths, labels=None, **kwargs):
        # The starter-kit interface provides lengths. We keep it in signature
        # for grading compatibility and derive mask from padding ids.
        attention_mask = (input_ids != self.config.pad_token_id).long()

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Robust pooling: concat([CLS], masked mean) is usually more stable
        # than using only CLS for NLI sentence-pair classification.
        last_hidden = outputs.last_hidden_state
        cls_vec = last_hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.cat([cls_vec, mean_vec], dim=-1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)
